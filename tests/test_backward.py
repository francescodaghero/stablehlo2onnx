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


def backprop_outer(model):
    """
    Simple HVP without nested JIT compilations.
    """

    @jax.jit
    def backprop(params, x, labels):
        def grad_fn(p):
            y = model.apply(p, x)
            loss = jnp.mean((y - labels) ** 2)  # MSE loss
            return loss

        grads = jax.grad(grad_fn)(params)
        # grads = jax.tree_util.tree_leaves(grads)[0]
        return grads

    return backprop


@pytest.mark.parametrize("model", [MLP, CNN])
def test_backward(tmp_path, model):
    # tmp_path = pathlib.Path("local_test")
    model = model()
    input_shape = model.input_dim

    # Generate random input data
    x = np.random.randn(*input_shape).astype(np.float32)
    labels = np.random.randn(1, 1).astype(np.float32)
    # Generate random params
    params = model.init(jax.random.PRNGKey(0), x)

    bw_fun = backprop_outer(model)
    # Export the forward function to ONNX
    stablehlo_str = from_jax_to_stablehlo(bw_fun, (params, x, labels))

    # Store it in a temporary file
    tmp_path1 = tmp_path / "model.mlir"
    with open(tmp_path1, "w") as f:
        f.write(stablehlo_str)

    tmp_path2 = tmp_path / "model.onnx"
    convert(
        tmp_path1,
        onnx_name=tmp_path2,
        input_names=unroll_dictionary_to_list(params["params"], get_values=False)
        + ["x", "labels"],
        debug=True,
        enable_optimization_passes=False,
    )

    # Run inference with JAX
    golden_output = bw_fun(params, x, labels)

    # Now with ONNX Runtime
    ort_session = ort.InferenceSession(str(tmp_path2))
    # Prepare the input dictionary
    input_name = ort_session.get_inputs()[-2].name
    labels_name = ort_session.get_inputs()[-1].name
    ort_inputs = {input_name: x, labels_name: labels}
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
    ort_outs = ort_session.run(None, ort_inputs)

    # Compare the outputs
    jax_results = jax.tree_util.tree_leaves(golden_output)
    idx = 0
    for go, oo in zip(jax_results, ort_outs):
        go = np.array(go)
        assert go.shape == oo.shape, idx
        assert np.allclose(go, oo, rtol=1e-5, atol=1e-5), idx
        idx += 1
