import pathlib

import jax
import numpy as np
import onnxruntime as ort
import pytest
from jax import export

from stablehlo2onnx import convert

from .models import CNN, MLP
from .utils import from_jax_to_stablehlo, unroll_dictionary_to_list


def forward_outer(model):
    @jax.jit
    def forward(params, x):
        y = model.apply(params, x)
        return y

    return forward


@pytest.mark.parametrize("model", [MLP, CNN])
def test_forward(tmp_path, model):
    # tmp_path = pathlib.Path("local_test")
    model = model()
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
        enable_optimization_passes=True,
        debug=True,
    )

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
