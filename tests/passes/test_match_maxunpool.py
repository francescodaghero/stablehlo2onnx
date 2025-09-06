import pathlib
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from flax import linen as nn
from jax import export

from stablehlo2onnx import convert
from stablehlo2onnx.passes import match_maxunpool

from ..utils import from_jax_to_stablehlo, unroll_dictionary_to_list


class CNN(nn.Module):
    input_dim: Sequence[int] = (1, 8, 8, 3)

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(features=4, kernel_size=(3, 3), use_bias=True, padding=1)(x)
        x = nn.relu(x)
        x = nn.Conv(features=8, kernel_size=(3, 3), use_bias=True, strides=1)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2), padding="SAME")
        x = x.reshape((x.shape[0], -1))  # Flatten
        x = nn.Dense(features=4)(x)
        x = nn.relu(x)
        x = nn.Dense(features=1)(x)
        return x


def backprop_outer(model):
    """
    Simple HVP without nested JIT compilations.
    """

    @jax.jit
    def backprop(params, x, labels):
        def grad_fn(p):
            y = model.apply(p, x)
            # Constant tensor for power of the MSE loss
            loss = jnp.mean((y - labels) ** 2)  # MSE loss
            return loss

        grads = jax.grad(grad_fn)(params)
        grads = jax.tree_util.tree_leaves(grads)[3]
        return grads

    return backprop


def test_match_maxunpool(tmp_path):
    # tmp_path = pathlib.Path("local_test")
    model = CNN()
    input_shape = model.input_dim

    # Generate random input data
    x = np.random.randn(*input_shape).astype(np.float32)
    labels = np.random.randn(1, 1).astype(np.float32)
    # Generate random params
    params = model.init(jax.random.PRNGKey(0), x)

    fun = backprop_outer(model)
    # Export the forward function to ONNX
    stablehlo_str = from_jax_to_stablehlo(fun, (params, x, labels))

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
        enable_optimization_passes=False,
        debug=True,
    )
    # Nodes before the match
    onnx_premodel = onnx.load(tmp_path2)
    match_maxunpool(
        tmp_path2,
        tmp_path2,
        verify=True,
        verbose=True,
    )
    onnx_postmodel = onnx.load(tmp_path2)
    assert len(onnx_postmodel.graph.node) < len(onnx_premodel.graph.node)

    # Run inference with JAX
    golden_output = fun(params, x, labels)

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
    np.testing.assert_allclose(golden_output, ort_outs[0], rtol=1e-5, atol=1e-5)
