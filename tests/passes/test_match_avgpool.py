import pathlib
from typing import Sequence

import jax
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from flax import linen as nn
from jax import export

from stablehlo2onnx import convert
from stablehlo2onnx.passes import match_avgpool

from ..utils import from_jax_to_stablehlo, unroll_dictionary_to_list


class CNN(nn.Module):
    input_dim: Sequence[int] = (1, 16, 16, 3)

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(features=4, kernel_size=(3, 3), use_bias=False, padding=1)(x)
        x = nn.relu(x)
        x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2), padding="SAME")
        x = nn.Conv(features=8, kernel_size=(3, 3), use_bias=True, strides=2)(x)
        x = nn.relu(x)
        x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2), padding="SAME")
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(features=4)(x)
        x = nn.relu(x)
        x = nn.Dense(features=1)(x)
        return x


def forward_outer(model):
    @jax.jit
    def forward(params, x):
        y = model.apply(params, x)
        return y

    return forward


def test_match_avgpool(tmp_path):
    # tmp_path = pathlib.Path("local_test")
    model = CNN()
    input_shape = model.input_dim

    # Generate random input data
    x = np.random.randn(*input_shape).astype(np.float32)
    # Generate random params
    params = model.init(jax.random.PRNGKey(0), x)

    fw_fun = forward_outer(model)
    # Export the forward function to ONNX
    stablehlo_str = from_jax_to_stablehlo(fw_fun, (params, x))

    # Store it in a temporary file
    tmp_path1 = tmp_path / "model.mlir"
    with open(tmp_path1, "w") as f:
        f.write(stablehlo_str)

    tmp_path2 = tmp_path / "model.onnx"
    convert(
        tmp_path1,
        onnx_name=tmp_path2,
        input_names=unroll_dictionary_to_list(params["params"], get_values=False)
        + ["x"],
        enable_optimization_passes=False,
        debug=True,
    )
    # Nodes before the match
    onnx_premodel = onnx.load(tmp_path2)
    match_avgpool(
        tmp_path2,
        tmp_path2,
        verify=True,
        verbose=True,
    )
    onnx_postmodel = onnx.load(tmp_path2)
    assert len(onnx_postmodel.graph.node) < len(onnx_premodel.graph.node)

    # Run inference with JAX
    golden_output = model.apply(params, x)

    # Now with ONNX Runtime
    ort_session = ort.InferenceSession(str(tmp_path2))
    # Prepare the input dictionary
    input_name = ort_session.get_inputs()[-1].name
    ort_inputs = {input_name: x}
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
