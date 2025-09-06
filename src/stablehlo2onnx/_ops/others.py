# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

from typing import List, Sequence

import numpy as np
import onnx_graphsurgeon as gs
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo

from stablehlo2onnx._graph_context import GraphContext
from stablehlo2onnx._translator import register_op

from .layout import _add_single_transpose_node
from .utils import _attr2value, _convert_data_type, get_shape


@register_op("stablehlo.convert")
def translate_convert(op_inst: ir.Operation, ctx: GraphContext):
    input_var = ctx.get(op_inst.operands[0])
    output_name = ctx.get_unique_name("convert_out")
    output_var = gs.Variable(name=output_name)

    # Map the output type to the int
    output_type = _convert_data_type(op_inst.results[0].type)
    map_to_int = {
        "float32": 1,
        "int32": 6,
    }
    if output_type not in map_to_int:
        raise NotImplementedError("Error")

    cast_node = gs.Node(
        op="Cast",
        inputs=[input_var],
        outputs=[output_var],
        attrs={"to": map_to_int[output_type]},  # to=1 means float
    )
    ctx.nodes.append(cast_node)
    ctx.set(op_inst.results[0], output_var)
