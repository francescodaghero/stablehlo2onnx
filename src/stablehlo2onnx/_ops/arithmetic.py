# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

import onnx_graphsurgeon as gs
from jaxlib.mlir import ir

from stablehlo2onnx._graph_context import GraphContext
from stablehlo2onnx._translator import register_op


@register_op("stablehlo.add")
def translate_add(op_inst: ir.Operation, ctx: GraphContext):
    input_vars = [ctx.get(operand) for operand in op_inst.operands]
    output_name = ctx.get_unique_name("add_result")
    output_var = gs.Variable(name=output_name)

    node = gs.Node(
        op="Add", inputs=input_vars, outputs=[output_var], name=f"Add_{len(ctx.nodes)}"
    )
    node.doc_string = op_inst.__str__()
    ctx.nodes.append(node)
    ctx.set(op_inst.results[0], output_var)


@register_op("stablehlo.multiply")
def translate_multiply(op_inst: ir.Operation, ctx: GraphContext):
    """Translate StableHLO multiply to ONNX Mul node."""
    input_vars = [ctx.get(operand) for operand in op_inst.operands]
    output_name = ctx.get_unique_name("mul_result")
    output_var = gs.Variable(name=output_name)

    node = gs.Node(
        op="Mul", inputs=input_vars, outputs=[output_var], name=f"Mul_{len(ctx.nodes)}"
    )
    node.doc_string = op_inst.__str__()
    ctx.nodes.append(node)
    ctx.set(op_inst.results[0], output_var)


@register_op("stablehlo.divide")
def translate_divide(op_inst: ir.Operation, ctx: GraphContext):
    input_vars = [ctx.get(operand) for operand in op_inst.operands]
    output_name = ctx.get_unique_name("div_result")
    output_var = gs.Variable(name=output_name)

    # Create GraphSurgeon Div node
    div_node = gs.Node(
        op="Div", inputs=input_vars, outputs=[output_var], name=f"Div_{len(ctx.nodes)}"
    )
    ctx.nodes.append(div_node)
    ctx.set(op_inst.results[0], output_var)


@register_op("stablehlo.subtract")
def translate_subtract(op_inst: ir.Operation, ctx: GraphContext):
    input_vars = [ctx.get(operand) for operand in op_inst.operands]
    output_name = ctx.get_unique_name("sub_result")
    output_var = gs.Variable(name=output_name)

    # Create GraphSurgeon Sub node
    sub_node = gs.Node(
        op="Sub", inputs=input_vars, outputs=[output_var], name=f"Sub_{len(ctx.nodes)}"
    )
    ctx.nodes.append(sub_node)
    ctx.set(op_inst.results[0], output_var)
