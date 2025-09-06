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


def make_scatternd_indices(input_shape, low, high, interior):
    """
    Generate ScatterND indices for stablehlo.pad equivalent.

    Args:
        input_shape (tuple[int]): shape of input tensor, e.g. (1,2,2,8)
        low (list[int]): low padding per dimension
        high (list[int]): high padding per dimension
        interior (list[int]): interior padding per dimension

    Returns:
        np.ndarray of shape (num_elements, rank) with int64 dtype
    """
    rank = len(input_shape)
    # Generate all input indices
    grids = np.meshgrid(*[np.arange(s) for s in input_shape], indexing="ij")
    in_indices = np.stack([g.reshape(-1) for g in grids], axis=-1)

    # Map each input index to output index
    out_indices = []
    for idx in in_indices:
        out_idx = []
        for d, i in enumerate(idx):
            out_d = low[d] + i * (interior[d] + 1)
            out_idx.append(out_d)
        out_indices.append(out_idx)

    return np.array(out_indices, dtype=np.int64)


def _translate_pad_scatternd(
    *,
    op_inst: ir.Operation,
    ctx: GraphContext,
    low_pad: List[int],
    high_pad: List[int],
    interior_pad: List[int],
):
    input_var = ctx.get(op_inst.operands[0])
    pad_value = ctx.get(op_inst.operands[1])
    output_name = ctx.get_unique_name("pad_out")
    output_var = gs.Variable(name=output_name)

    input_shape = get_shape(op_inst.operands[0].type)
    output_shape = get_shape(op_inst.results[0].type)

    # Create a constant tensor for the output, filled with the padding value
    assert isinstance(pad_value, gs.Constant), "Padding value must be a constant"
    pad_value = pad_value.values.item()
    if pad_value is None:
        pad_value = 0.0  # Default padding value
    const_name = ctx.get_unique_name("pad_const")
    const_var = gs.Variable(name=const_name)
    const_node = gs.Node(
        op="Constant",
        inputs=[],
        outputs=[const_var],
        attrs={"value": np.full(output_shape, pad_value, dtype=np.float32)},
    )
    ctx.nodes.append(const_node)

    # Generate ScatterND indices
    scatternd_indices = make_scatternd_indices(
        input_shape, low_pad, high_pad, interior_pad
    )
    indices_name = ctx.get_unique_name("scatternd_indices")
    indices_var = gs.Variable(
        name=indices_name, dtype=np.int64, shape=scatternd_indices.shape
    )
    indices_node = gs.Node(
        op="Constant",
        inputs=[],
        outputs=[indices_var],
        attrs={"value": scatternd_indices},
    )
    ctx.nodes.append(indices_node)

    # Flatten input_var
    input_flat_node = gs.Node(
        op="Reshape",
        inputs=[
            input_var,
            gs.Constant(
                name=ctx.get_unique_name("shape_const"),
                values=np.array([-1], dtype=np.int64),
            ),
        ],
        outputs=[gs.Variable(name=ctx.get_unique_name("input_flat"))],
        name=ctx.get_unique_name("reshape_input_flat"),
        attrs={},
    )
    ctx.nodes.append(input_flat_node)
    input_var = input_flat_node.outputs[0]

    # Now we can add the ScatterND node
    scatternd_node = gs.Node(
        op="ScatterND",
        inputs=[const_var, indices_var, input_var],
        outputs=[output_var],
        name=f"Pad_ScatterND_{len(ctx.nodes)}",
        attrs={},
    )
    ctx.nodes.append(scatternd_node)
    ctx.set(op_inst.results[0], output_var)


def _translate_pad_constant(
    *,
    op_inst: ir.Operation,
    ctx: GraphContext,
    low_pad: List[int],
    high_pad: List[int],
):
    input_var = ctx.get(op_inst.operands[0])
    pad_value = ctx.get(op_inst.operands[1])
    output_name = ctx.get_unique_name("pad_out")
    output_var = gs.Variable(name=output_name)

    input_shape = get_shape(op_inst.operands[0].type)
    output_shape = get_shape(op_inst.results[0].type)

    # Create a constant tensor for the padding value
    assert isinstance(pad_value, gs.Constant), "Padding value must be a constant"
    pad_value = pad_value.values.item()
    if pad_value is None:
        pad_value = 0.0  # Default padding value

    # ONNX Pad node requires pads in the format [x1_begin, x2_begin,...,x1_end,x2_end,...]
    pads = low_pad + high_pad
    pads_name = ctx.get_unique_name("pads")
    pads_var = gs.Variable(name=pads_name, dtype=np.int64, shape=(len(pads),))
    pads_node = gs.Node(
        op="Constant",
        inputs=[],
        outputs=[pads_var],
        attrs={"value": np.array(pads, dtype=np.int64)},
    )
    ctx.nodes.append(pads_node)

    # Create a constant tensor for the padding value
    value_name = ctx.get_unique_name("pad_value")
    value_var = gs.Variable(
        name=value_name, dtype=_convert_data_type(op_inst.operands[0].type)
    )
    value_node = gs.Node(
        op="Constant",
        inputs=[],
        outputs=[value_var],
        attrs={"value": np.array(pad_value, dtype=np.float32)},
    )
    ctx.nodes.append(value_node)

    pad_node = gs.Node(
        op="Pad",
        inputs=[input_var, pads_var, value_var],
        outputs=[output_var],
        name=f"Pad_Constant_{len(ctx.nodes)}",
        attrs={"mode": "constant"},
    )
    ctx.nodes.append(pad_node)
    ctx.set(op_inst.results[0], output_var)


@register_op("stablehlo.pad")
def translate_pad(op_inst: ir.Operation, ctx: GraphContext):
    input_var = ctx.get(op_inst.operands[0])
    output_name = ctx.get_unique_name("pad_out")
    output_var = gs.Variable(name=output_name)
    input_shape = get_shape(op_inst.operands[0].type)

    # Get the padding values
    low_pad = _attr2value(op_inst.edge_padding_low, [0] * len(input_shape))
    high_pad = _attr2value(op_inst.edge_padding_high, [0] * len(input_shape))
    interior_pad = _attr2value(op_inst.interior_padding, [0] * len(input_shape))

    # If all are zeros, just a no-op
    if (
        all(p == 0 for p in low_pad)
        and all(p == 0 for p in high_pad)
        and all(p == 0 for p in interior_pad)
    ):
        ctx.set(op_inst.results[0], input_var)
        return

    # If we have interior padding, we use a custom ScatterND approach
    if interior_pad is not None and any(p > 0 for p in interior_pad):
        _translate_pad_scatternd(
            op_inst=op_inst,
            ctx=ctx,
            low_pad=low_pad,
            high_pad=high_pad,
            interior_pad=interior_pad,
        )
    else:
        _translate_pad_constant(
            op_inst=op_inst,
            ctx=ctx,
            low_pad=low_pad,
            high_pad=high_pad,
        )
