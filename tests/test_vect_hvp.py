import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
import pytest
from jax import export

from stablehlo2onnx import convert

from .models import CNN, MLP
from .utils import from_jax_to_stablehlo, unroll_dictionary_to_list


def tree_dot(a, b):
    """
    Compute the inner product between two PyTrees.
    """
    return jax.tree_util.tree_reduce(
        lambda x, y: x + y,
        jax.tree.map(jnp.sum, jax.tree.map(jnp.multiply, a, b)),
        0.0,
    )


def hvp_outer(model):
    """
    Simple HVP without nested JIT compilations.
    """

    def grad_fn(p, x, labels):
        y = model.apply(p, x)
        # Constant tensor for power of the MSE loss
        loss = jnp.mean((y - labels) ** 2)  # MSE loss
        return loss

    @jax.jit
    def hvp_bw_over_bw(params, x, labels, vparams):

        def hvp_single(v):
            return jax.grad(
                lambda y: tree_dot(jax.grad(lambda z: grad_fn(z, x, labels))(y), v)
            )(params)

        return jax.vmap(hvp_single)(vparams)

    return hvp_bw_over_bw


@pytest.mark.parametrize("model", [MLP, CNN])
def test_vect_hvp(tmp_path, model):
    # tmp_path = pathlib.Path("local_test")
    model = model()
    input_shape = model.input_dim

    # Generate random input data
    x = np.random.randn(*input_shape).astype(np.float32)
    labels = np.ones(shape=(1, 1)).astype(np.float32) * 8
    # Generate random params
    params = model.init(jax.random.PRNGKey(0), x)
    # Random vparams, +1 or -1, with same shape as params
    vparams = jax.tree_util.tree_map(
        lambda p: np.random.choice([-1.0, 1.0], size=[4] + list(p.shape)).astype(
            p.dtype
        ),
        params,
    )

    hvp_fun = hvp_outer(model)
    # Export the forward function to ONNX
    stablehlo_str = from_jax_to_stablehlo(hvp_fun, (params, x, labels, vparams))

    # Store it in a temporary file
    tmp_path1 = tmp_path / "model.mlir"
    with open(tmp_path1, "w") as f:
        f.write(stablehlo_str)

    tmp_path2 = tmp_path / "model.onnx"
    convert(
        tmp_path1,
        onnx_name=tmp_path2,
        input_names=unroll_dictionary_to_list(params["params"], get_values=False)
        + ["x", "labels"]
        + unroll_dictionary_to_list(vparams["params"], get_values=False, prefix="v"),
        debug=True,
        enable_optimization_passes=True,
    )

    # Run inference with JAX
    golden_output = hvp_fun(params, x, labels, vparams)

    # Now with ONNX Runtime
    ort_session = ort.InferenceSession(str(tmp_path2))
    # Prepare the input dictionary
    ort_inputs = {"x": x, "labels": labels}
    params_inputs = unroll_dictionary_to_list(params["params"], get_values=True)
    ort_inputs.update(
        {
            name: np.array(value)
            for name, value in zip(
                unroll_dictionary_to_list(params["params"], get_values=False),
                params_inputs,
            )
        }
    )
    vparams_inputs = unroll_dictionary_to_list(vparams["params"], get_values=True)
    ort_inputs.update(
        {
            name: np.array(value)
            for name, value in zip(
                unroll_dictionary_to_list(
                    vparams["params"], get_values=False, prefix="v"
                ),
                vparams_inputs,
            )
        }
    )
    ort_outs = ort_session.run(None, ort_inputs)

    # Compare the outputs
    jax_results = jax.tree_util.tree_leaves(golden_output)
    idx = 0
    for go, oo in zip(jax_results, ort_outs):
        go = np.array(go)
        assert go.shape == oo.shape, idx
        assert np.allclose(go, oo, rtol=1e-5, atol=1e-5), idx
        idx += 1
