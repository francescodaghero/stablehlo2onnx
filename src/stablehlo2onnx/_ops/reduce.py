# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

from typing import List

import numpy as np
import onnx_graphsurgeon as gs
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo

from stablehlo2onnx._graph_context import GraphContext
from stablehlo2onnx._translator import register_op

from .utils import _attr2value, get_shape


def _convert_reduce_on_axis(
    input_var: gs.Variable,
    onnx_op_name: str,
    axes: List[int],
    keepdims: int,
    ctx: GraphContext,
    doc_string: str = "",
):
    output_name = ctx.get_unique_name("reduce_out")
    output_var = gs.Variable(name=output_name)
    axes_const = gs.Constant(
        name=ctx.get_unique_name("const"), values=np.array(axes, dtype=np.int64)
    )

    reduce_node = gs.Node(
        op=onnx_op_name,
        inputs=[input_var, axes_const],
        outputs=[output_var],
        name=f"{onnx_op_name}_{len(ctx.nodes)}",
        attrs={"keepdims": 0},
    )
    ctx.nodes.append(reduce_node)
    return output_var


@register_op("stablehlo.reduce")
def translate_reduce(op_inst: ir.Operation, ctx: GraphContext):
    # TODO: Init val is currently ignored
    # Map to the corresponding reduction op
    reduction_op = op_inst.body.blocks[0].operations[0]

    if isinstance(reduction_op, stablehlo.AddOp):
        onnx_op = "ReduceSum"
    else:
        raise NotImplementedError(f"Reduction op {reduction_op} not supported yet")

    input_var = ctx.get(op_inst.operands[0])
    init_value = op_inst.operands[1]

    input_shape = get_shape(op_inst.operands[0].type)
    output_shape = get_shape(op_inst.results[0].type)
    keepdims = len(input_shape) == len(output_shape)
    dimensions = _attr2value(op_inst.dimensions)

    if ctx.unroll_reduce:
        for idx, axis in enumerate(sorted(dimensions)):
            axis -= idx
            input_var = _convert_reduce_on_axis(
                input_var,
                onnx_op,
                [axis],
                keepdims,
                ctx,
                doc_string=f"Unrolled reduction on axis {axis}",
            )
    else:
        input_var = _convert_reduce_on_axis(
            input_var,
            onnx_op,
            dimensions,
            keepdims,
            ctx,
            doc_string="Reduction",
        )
    ctx.set(op_inst.results[0], input_var)
