# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs
from jaxlib.mlir import ir

from stablehlo2onnx._graph_context import GraphContext
from stablehlo2onnx._translator import register_op

from .utils import _convert_data_type, get_shape


@register_op("func.func")
def translate_func(op_inst: ir.Operation, ctx: GraphContext):
    # This adds the function inputs as graph inputs
    for arg in op_inst.arguments:
        input_var = gs.Variable(
            name=ctx.get_unique_name("input"),
            shape=get_shape(arg.type),
            dtype=_convert_data_type(arg.type),
        )
        ctx.inputs.append(input_var)
        ctx.set(arg, input_var)


@register_op("func.return")
def translate_return(op_inst: ir.Operation, ctx: GraphContext):
    for arg in op_inst.operands:
        output_var = ctx.get(arg)
        output_var.dtype = _convert_data_type(arg.type)
        output_var.shape = get_shape(arg.type)
        ctx.outputs.append(output_var)


@register_op("func.call")
def translate_call(op_inst: ir.Operation, ctx: GraphContext):
    # Limited support for now, ideally this is inlined in the main
    # For now we support ReLU functions
    assert "relu" in str(op_inst.callee), "Only relu functions are supported for now"

    # TODO 2nd check, ONNX relu supports only max(0, x), threshold is 0
    input_var = ctx.get(op_inst.operands[0])
    output_name = ctx.get_unique_name("relu_result")
    output_shape = get_shape(op_inst.results[0].type)
    output_var = gs.Variable(name=output_name)
    relu_node = gs.Node(
        op="Relu", inputs=[input_var], outputs=[output_var], name=output_name
    )
    ctx.nodes.append(relu_node)
    ctx.set(op_inst.results[0], output_var)
