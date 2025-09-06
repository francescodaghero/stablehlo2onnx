# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs
from jaxlib.mlir import ir

from stablehlo2onnx._graph_context import GraphContext
from stablehlo2onnx._translator import register_op

from .utils import _convert_data_type, get_shape


@register_op("stablehlo.select")
def translate_select(op_inst: ir.Operation, ctx: GraphContext):
    cond, x, y = op_inst.operands
    shaped_type = ir.ShapedType(op_inst.result.type)
    out_dtype = _convert_data_type(shaped_type.element_type)
    input_var = ctx.get(cond)
    x_var = ctx.get(x)
    y_var = ctx.get(y)

    output_name = ctx.get_unique_name("select_out")
    output_shape = get_shape(op_inst.result.type)
    output_var = gs.Variable(name=output_name)

    select_node = gs.Node(
        op="Where",
        inputs=[input_var, x_var, y_var],
        outputs=[output_var],
        name=f"Select_{len(ctx.nodes)}",
        attrs={},
    )
    ctx.nodes.append(select_node)
    ctx.set(op_inst.result, output_var)


@register_op("stablehlo.compare")
def translate_compare(op_inst: ir.Operation, ctx: GraphContext):
    x, y = op_inst.operands
    shaped_type = ir.ShapedType(op_inst.result.type)
    out_dtype = _convert_data_type(shaped_type.element_type)
    x_var = ctx.get(x)
    y_var = ctx.get(y)

    output_name = ctx.get_unique_name("compare_out")
    output_shape = get_shape(op_inst.result.type)
    output_var = gs.Variable(name=output_name)

    compare_direction = (
        str(op_inst.comparison_direction)
        .replace("#stablehlo<comparison_direction ", "")
        .replace(">", "")
    )
    compare_map = {
        "EQ": "Equal",
        "NE": "NotEqual",
        "GE": "GreaterOrEqual",
        "GT": "Greater",
        "LE": "LessOrEqual",
        "LT": "Less",
    }
    assert (
        compare_direction in compare_map
    ), f"Comparison direction {compare_direction} not supported"
    onnx_op = compare_map[compare_direction]

    compare_node = gs.Node(
        op=onnx_op,
        inputs=[x_var, y_var],
        outputs=[output_var],
        name=f"Compare_{len(ctx.nodes)}",
    )
    ctx.nodes.append(compare_node)
    ctx.set(op_inst.result, output_var)
