# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

from typing import List, Optional

import numpy as np
import onnx_graphsurgeon as gs
from jaxlib.mlir import ir

from stablehlo2onnx._graph_context import GraphContext
from stablehlo2onnx._translator import register_op

from .utils import _attr2value, get_shape


@register_op("stablehlo.slice")
def translate_slice(op_inst: ir.Operation, ctx: GraphContext):
    input_var = ctx.get(op_inst.operands[0])
    output_name = ctx.get_unique_name("slice_out")
    output_shape = get_shape(op_inst.result.type)
    output_var = gs.Variable(name=output_name)

    starts = _attr2value(op_inst.start_indices)
    ends = _attr2value(op_inst.limit_indices)
    strides = _attr2value(op_inst.strides, [1 for _ in range(len(starts))])
    dimensions = list(range(len(starts)))

    # Check that it is not a full slice (which would be a no-op)
    # TODO: Is it enough to check input_shape vs output_shape? What about negative indices?
    if (
        all(s == 0 for s in starts)
        and all(e == es for e, es in zip(ends, output_shape))
        and all(st == 1 for st in strides)
    ):
        ctx.set(op_inst.result, input_var)
        return

    starts_const = gs.Constant(
        name=ctx.get_unique_name("const_starts"),
        values=np.array(starts, dtype=np.int64),
    )
    ends_const = gs.Constant(
        name=ctx.get_unique_name("const_ends"),
        values=np.array(ends, dtype=np.int64),
    )
    axes_const = gs.Constant(
        name=ctx.get_unique_name("const_axes"),
        values=np.array(dimensions, dtype=np.int64),
    )
    steps_const = gs.Constant(
        name=ctx.get_unique_name("const_steps"),
        values=np.array(strides, dtype=np.int64),
    )

    slice_node = gs.Node(
        op="Slice",
        inputs=[input_var, starts_const, ends_const, axes_const, steps_const],
        outputs=[output_var],
        name=f"Slice_{len(ctx.nodes)}",
    )
    ctx.nodes.append(slice_node)
    ctx.set(op_inst.result, output_var)


@register_op("stablehlo.transpose")
def translate_transpose(op_inst: ir.Operation, ctx: GraphContext):
    input_var = ctx.get(op_inst.operands[0])
    output_name = ctx.get_unique_name("transpose_out")
    output_shape = get_shape(op_inst.result.type)
    output_var = gs.Variable(name=output_name)

    perm = _attr2value(op_inst.attributes["permutation"])
    transpose_node = gs.Node(
        op="Transpose",
        inputs=[input_var],
        outputs=[output_var],
        name=f"Transpose_{len(ctx.nodes)}",
        attrs={"perm": perm},
    )
    ctx.nodes.append(transpose_node)
    ctx.set(op_inst.result, output_var)


@register_op("stablehlo.reshape")
def translate_reshape(op_inst: ir.Operation, ctx: GraphContext):
    input_var = ctx.get(op_inst.operands[0])
    output_name = ctx.get_unique_name("reshape_out")
    output_shape = get_shape(op_inst.result.type)
    output_var = gs.Variable(name=output_name)

    shape_constant = gs.Constant(
        name=ctx.get_unique_name("const"),
        values=np.array(output_shape, dtype=np.int64),
    )

    reshape_node = gs.Node(
        op="Reshape",
        inputs=[input_var, shape_constant],
        outputs=[output_var],
        name=f"Reshape_{len(ctx.nodes)}",
        attrs={},
    )
    ctx.nodes.append(reshape_node)
    ctx.set(op_inst.result, output_var)


@register_op("stablehlo.broadcast_in_dim")
def translate_broadcast_in_dim(op_inst: ir.Operation, ctx: GraphContext):
    input_var = ctx.get(op_inst.operands[0])
    output_name = ctx.get_unique_name("broadcast_out")
    output_shape = get_shape(op_inst.result.type)
    output_var = gs.Variable(name=output_name)

    new_shape = get_shape(op_inst.results[0].type)
    shape_name = ctx.get_unique_name("shape")
    shape_const = gs.Constant(
        name=shape_name, values=np.array(new_shape, dtype=np.int64)
    )

    broadcast_node = gs.Node(
        op="Expand",
        inputs=[input_var, shape_const],
        outputs=[output_var],
        name=f"Broadcast_{len(ctx.nodes)}",
    )
    ctx.nodes.append(broadcast_node)
    ctx.set(op_inst.result, output_var)


@register_op("stablehlo.reverse")
def translate_reverse(op_inst: ir.Operation, ctx: GraphContext):
    input_var = ctx.get(op_inst.operands[0])
    output_name = ctx.get_unique_name("reverse_out")
    output_shape = get_shape(op_inst.result.type)
    output_var = gs.Variable(name=output_name)

    dimensions = _attr2value(op_inst.attributes["dimensions"])

    starts = [-1 for _ in dimensions]
    ends = [(np.iinfo(np.int64).min + 1) for _ in dimensions]
    steps = [-1 for _ in dimensions]  # Reverse means step -1

    starts_const = gs.Constant(
        name=ctx.get_unique_name("const_starts"),
        values=np.array(starts, dtype=np.int64),
    )
    ends_const = gs.Constant(
        name=ctx.get_unique_name("const_ends"),
        values=np.array(ends, dtype=np.int64),
    )
    axes_const = gs.Constant(
        name=ctx.get_unique_name("const_axes"),
        values=np.array(dimensions, dtype=np.int64),
    )
    steps_const = gs.Constant(
        name=ctx.get_unique_name("const_steps"),
        values=np.array(steps, dtype=np.int64),
    )

    reverse_node = gs.Node(
        op="Slice",
        inputs=[input_var, starts_const, ends_const, axes_const, steps_const],
        outputs=[output_var],
        name=f"Reverse_{len(ctx.nodes)}",
    )
    ctx.nodes.append(reverse_node)
    ctx.set(op_inst.result, output_var)


def _remap_layout(layout_in: List[str], layout_out: List[str]) -> List[int]:
    """Given two layouts, return the permutation to convert from layout_in to layout_out."""
    perm = []
    for dim in layout_out:
        perm.append(layout_in.index(dim))
    return perm


def _add_single_transpose_node(
    *,
    input_var: gs.Variable,
    ctx: GraphContext,
    perm_from: Optional[List[str]] = None,
    perm_to: Optional[List[str]] = None,
    direct_permute: Optional[List[int]] = None,
    doc_info: str = "",
) -> gs.Variable:
    """Helper function to add a Transpose node."""
    perm = direct_permute
    if perm is None:
        if perm_from == perm_to:
            return input_var
        perm = _remap_layout(perm_from, perm_to)

    transpose_name = ctx.get_unique_name("transpose")
    transpose_var = gs.Variable(name=transpose_name)
    transpose_node = gs.Node(
        op="Transpose",
        inputs=[input_var],
        outputs=[transpose_var],
        name=f"Transpose_{len(ctx.nodes)}",
        attrs={"perm": perm},
    )
    ctx.nodes.append(transpose_node)
    transpose_node.doc_info = doc_info
    return transpose_var
