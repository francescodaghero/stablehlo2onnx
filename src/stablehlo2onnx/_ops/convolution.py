# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

from typing import List

import onnx_graphsurgeon as gs
from jaxlib.mlir import ir

from stablehlo2onnx._graph_context import GraphContext
from stablehlo2onnx._ops.utils import _attr2value, _convert_data_type, get_shape
from stablehlo2onnx._translator import register_op

from .layout import _add_single_transpose_node

_INPUT_CHANNEL_LAST = ["b", "0", "1", "f"]
_INPUT_CHANNEL_FIRST = ["b", "f", "0", "1"]
_WEIGHT_CHANNEL_FIRST = ["o", "i", "0", "1"]
_WEIGHT_CHANNEL_LAST = ["0", "1", "i", "o"]


def _padding_to_onnx(padding: List[List[int]]) -> List[int]:
    """Convert StableHLO padding to ONNX format."""
    # [[top, bottom], [left, right]] -> [top, left, bottom, right]
    return [padding[0][0], padding[1][0], padding[0][1], padding[1][1]]


def _add_unrolled_transpose_node(
    input_var: gs.Variable,
    perm_from: List[str],
    perm_mid: List[str],
    perm_to: List[str],
    ctx: GraphContext,
    doc_info: str = "",
):
    """
    Perm_from -> Perm_mid -> Perm_to, common for NCHW <-> NHWC
    """
    input_var = _add_single_transpose_node(
        input_var=input_var,
        perm_from=perm_from,
        perm_to=perm_mid,
        ctx=ctx,
        doc_info=doc_info + " (part 1)",
    )
    input_var = _add_single_transpose_node(
        input_var=input_var,
        perm_from=perm_mid,
        perm_to=perm_to,
        ctx=ctx,
        doc_info=doc_info + " (part 2)",
    )
    return input_var


def _parse_conv_dimension_numbers(dim_numbers_attr):
    # TODO
    # Is there a cast that makes this easier?
    data_layout = (
        str(dim_numbers_attr)
        .replace("#stablehlo.conv<", "")
        .replace(">", "")
        .replace("dim_numbers = ", "")
    )
    extract_layout = lambda layout: [
        str(f) for f in layout.replace("[", "").replace("]", "").split(", ")
    ]
    # Select only the characted needed []x[]->[]
    output_layout = data_layout.split("-")[1]
    input_layout = data_layout.split("-")[0]
    weights_layout = input_layout.split("x")[1]
    input_layout = input_layout.split("x")[0]
    # Convert to list of strings
    input_layout = extract_layout(input_layout)
    weights_layout = extract_layout(weights_layout)
    output_layout = extract_layout(output_layout)
    return input_layout, weights_layout, output_layout


def _transposed_conv2d_nchw(op_inst: ir.Operation, ctx: GraphContext):
    """Translate StableHLO transposed convolution to ONNX ConvTranspose node."""
    # Extract metadata
    x, weight = op_inst.operands
    shaped_type = ir.ShapedType(op_inst.result.type)
    out_dtype = _convert_data_type(shaped_type.element_type)
    # strides = _attr2value(op_inst.attributes["window_strides"])
    padding = _attr2value(op_inst.padding, [[0, 0], [0, 0]])
    strides = _attr2value(op_inst.lhs_dilation, [1, 1])
    # lhs_dilation = _attr2value(op_inst.attributes["lhs_dilation"])
    rhs_dilation = _attr2value(op_inst.rhs_dilation, [1, 1])
    groups = _attr2value(op_inst.batch_group_count)

    input_layout, weight_layout, output_layout = _parse_conv_dimension_numbers(
        op_inst.dimension_numbers
    )
    # Remap weights, i and o are swapped
    i_index, o_index = weight_layout.index("i"), weight_layout.index("o")
    weight_layout[i_index], weight_layout[o_index] = (
        weight_layout[o_index],
        weight_layout[i_index],
    )

    # Additional fields
    output_shape = get_shape(op_inst.result.type)

    # Extract input/weights from the context
    input_var = ctx.get(x)
    weight_var = ctx.get(weight)

    # Remove the slice operator
    assert weight_var.inputs[0].op == "Slice"
    in_op = weight_var.inputs[0]
    weight_var = in_op.inputs[0]
    in_op.inputs.clear()
    in_op.outputs.clear()

    # Add some transpose nodes if needed
    if ctx.unroll_transpose:
        weight_var = _add_unrolled_transpose_node(
            weight_var,
            weight_layout,
            _WEIGHT_CHANNEL_LAST,
            _WEIGHT_CHANNEL_FIRST,
            ctx,
            doc_info="Reorder weights to OIHW",
        )
        input_var = _add_unrolled_transpose_node(
            input_var,
            input_layout,
            _INPUT_CHANNEL_LAST,
            _INPUT_CHANNEL_FIRST,
            ctx,
            doc_info="Reorder input to NCHW",
        )
    else:
        weight_var = _add_single_transpose_node(
            input_var=weight_var,
            perm_from=weight_layout,
            perm_to=_WEIGHT_CHANNEL_FIRST,
            ctx=ctx,
            doc_info="Reorder weights to OIHW",
        )

        input_var = _add_single_transpose_node(
            input_var=input_var,
            perm_from=input_layout,
            perm_to=_INPUT_CHANNEL_FIRST,
            ctx=ctx,
            doc_info="Reorder input to NCHW",
        )

    # Now we can create the ConvTranspose node
    output_shape = [
        output_shape[output_layout.index("0")],
        output_shape[output_layout.index("1")],
    ]
    attrs = {
        "strides": strides,
        "pads": _padding_to_onnx(padding),
        "dilations": rhs_dilation,
        "group": groups,
        "output_shape": output_shape,
    }

    conv_name = ctx.get_unique_name("ConvTranspose")
    conv_out = gs.Variable(name=conv_name, dtype=out_dtype)
    conv_node = gs.Node(
        op="ConvTranspose",
        inputs=[input_var, weight_var],
        outputs=[conv_out],
        name=conv_name,
        attrs=attrs,
    )
    ctx.nodes.append(conv_node)
    conv_node.doc_info = "ConvTranspose generated from StableHLO convolution"
    # Add the final transpose if needed
    if not ctx.unroll_transpose:
        tr_out = _add_single_transpose_node(
            input_var=conv_out,
            perm_from=_INPUT_CHANNEL_FIRST,
            perm_to=output_layout,
            ctx=ctx,
            doc_info="Reorder output to match expected layout",
        )
    else:
        tr_out = _add_single_transpose_node(
            input_var=conv_out,
            perm_from=_INPUT_CHANNEL_FIRST,
            perm_to=_INPUT_CHANNEL_LAST,
            ctx=ctx,
            doc_info="reorder output to match expected layout",
        )
        tr_out = _add_single_transpose_node(
            input_var=tr_out,
            perm_from=_INPUT_CHANNEL_LAST,
            perm_to=output_layout,
            ctx=ctx,
            doc_info="reorder output to match expected layout",
        )

    ctx.set(op_inst.results[0], tr_out)


def _conv2d_nchw(op_inst: ir.Operation, ctx: GraphContext):
    """Translate StableHLO Conv2D NCHW to ONNX Conv node."""
    # Extract metadata
    x, weight = op_inst.operands
    shaped_type = ir.ShapedType(op_inst.result.type)
    out_dtype = _convert_data_type(shaped_type.element_type)
    strides = _attr2value(op_inst.window_strides, [1, 1])
    padding = _attr2value(op_inst.padding, [[0, 0], [0, 0]])
    lhs_dilation = _attr2value(op_inst.lhs_dilation, [1, 1])
    rhs_dilation = _attr2value(op_inst.rhs_dilation, [1, 1])
    groups = _attr2value(op_inst.batch_group_count)
    # Add some transpose nodes if needed
    input_layout, weight_layout, output_layout = _parse_conv_dimension_numbers(
        op_inst.dimension_numbers
    )
    input_var = ctx.get(x)
    weight_var = ctx.get(weight)

    if ctx.unroll_transpose:
        weight_var = _add_unrolled_transpose_node(
            weight_var,
            weight_layout,
            _WEIGHT_CHANNEL_LAST,
            _WEIGHT_CHANNEL_FIRST,
            ctx,
            doc_info="Reorder weights to OIHW",
        )
        input_var = _add_unrolled_transpose_node(
            input_var,
            input_layout,
            _INPUT_CHANNEL_LAST,
            _INPUT_CHANNEL_FIRST,
            ctx,
            doc_info="Reorder input to NCHW",
        )
    else:
        weight_var = _add_single_transpose_node(
            input_var=weight_var,
            perm_from=weight_layout,
            perm_to=_WEIGHT_CHANNEL_FIRST,
            ctx=ctx,
            doc_info="Reorder weights to OIHW",
        )

        input_var = _add_single_transpose_node(
            input_var=input_var,
            perm_from=input_layout,
            perm_to=_INPUT_CHANNEL_FIRST,
            ctx=ctx,
            doc_info="Reorder input to NCHW",
        )

    # Now we can create the ConvTranspose node
    output_shape = get_shape(op_inst.result.type)
    output_shape = [
        output_shape[output_layout.index("0")],
        output_shape[output_layout.index("1")],
    ]
    attrs = {
        "strides": strides,
        "pads": _padding_to_onnx(padding),
        "dilations": rhs_dilation,
        "group": groups,
    }
    conv_name = ctx.get_unique_name("Conv")
    conv_out = gs.Variable(name=conv_name, dtype=out_dtype)
    conv_node = gs.Node(
        op="Conv",
        inputs=[input_var, weight_var],
        outputs=[conv_out],
        name=conv_name,
        attrs=attrs,
    )
    ctx.nodes.append(conv_node)
    conv_node.doc_info = "Conv generated from StableHLO convolution"

    # Add the final transpose if needed
    if not ctx.unroll_transpose:
        tr_out = _add_single_transpose_node(
            input_var=conv_out,
            perm_from=_INPUT_CHANNEL_FIRST,
            perm_to=output_layout,
            ctx=ctx,
            doc_info="Reorder output to match expected layout",
        )
    else:
        tr_out = _add_single_transpose_node(
            input_var=conv_out,
            perm_from=_INPUT_CHANNEL_FIRST,
            perm_to=_INPUT_CHANNEL_LAST,
            ctx=ctx,
            doc_info="Reorder output to match expected layout",
        )
        tr_out = _add_single_transpose_node(
            input_var=tr_out,
            perm_from=_INPUT_CHANNEL_LAST,
            perm_to=output_layout,
            ctx=ctx,
            doc_info="Reorder output to match expected layout",
        )
    ctx.set(op_inst.results[0], tr_out)


@register_op("stablehlo.convolution")
def translate_convolution(op_inst: ir.Operation, ctx: GraphContext):
    """Translate StableHLO convolution to ONNX Conv node."""

    # First we understand if it is a transposed convolution
    if "lhs_dilation" in op_inst.attributes:
        # This is a transposed convolution
        _transposed_conv2d_nchw(op_inst, ctx)
    else:
        _conv2d_nchw(op_inst, ctx)
