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
from .utils import _attr2value, _convert_data_type, cast_to_onnx_int, get_shape


def _permutes_to_axes_at_end(shape: List[int]) -> Sequence[List[int]]:
    """
    Given a shape, returns the permutation that moves all non-1 dimensions to the end
    and the permute that reverts it.
    """
    # Name each dimension, either with a number (if not 1) or with its index (if 1), as a string
    # Each with a unique name
    # Example: [1, 3, 1, 5] -> ['0', '1', '2', '3'] -> ['0', '1', '2', '3']

    # Now we want to move all dimensions!=1 to the end, preserving order
    non_one_dims = np.array(shape) != 1

    # Move non-one dims to the end, preserving order
    permute_fw = (
        np.arange(len(shape))[~non_one_dims].tolist()
        + np.arange(len(shape))[non_one_dims].tolist()
    )
    # Inverse permutation
    permute_bw = [0] * len(shape)
    for i, p in enumerate(permute_fw):
        permute_bw[p] = i

    return permute_fw, permute_bw


def _translate_maxpool(
    *,
    op_inst: ir.Operation,
    ctx: GraphContext,
    kernel_shape: List[int],
    strides: List[int],
    padding: List[int],
    permute_fw: List[int],
    permute_bw: List[int],
):
    input_var = ctx.get(op_inst.operands[0])

    input_var = _add_single_transpose_node(
        input_var=input_var,
        direct_permute=permute_fw,
        ctx=ctx,
        doc_info="Permute to move windowed dimensions to the end for MaxPool",
    )
    # Now we can add the MaxPool
    output_name = ctx.get_unique_name("maxpool_out")
    output_var = gs.Variable(name=output_name)
    node = gs.Node(
        op="MaxPool",
        inputs=[input_var],
        outputs=[output_var],
        name=output_name,
        attrs={
            "kernel_shape": kernel_shape,
            "strides": strides,
            "pads": padding,
            "ceil_mode": 0,
        },
    )
    ctx.nodes.append(node)

    # Finally, permute back to the original layout
    output_var = _add_single_transpose_node(
        input_var=output_var,
        direct_permute=permute_bw,
        ctx=ctx,
        doc_info="Permute back to original layout after MaxPool",
    )

    ctx.set(op_inst.results[0], output_var)


def _translate_argpool(
    *,
    op_inst: ir.Operation,
    ctx: GraphContext,
    kernel_shape: List[int],
    strides: List[int],
    padding: List[int],
    permute_fw: List[int],
    permute_bw: List[int],
):

    input_var = ctx.get(op_inst.operands[0])

    input_var = _add_single_transpose_node(
        input_var=input_var,
        direct_permute=permute_fw,
        ctx=ctx,
        doc_info="Permute to move windowed dimensions to the end for MaxPool",
    )

    # First Maxpool to get the indices
    output_name = ctx.get_unique_name("maxpool_out")
    poolvar = gs.Variable(name=output_name)
    argmax_var = gs.Variable(name=ctx.get_unique_name("maxpool_indices"))
    node = gs.Node(
        op="MaxPool",
        inputs=[input_var],
        outputs=[poolvar, argmax_var],
        name=output_name,
        attrs={
            "kernel_shape": kernel_shape,
            "strides": strides,
            "pads": padding,
            "ceil_mode": 0,
        },
    )
    ctx.nodes.append(node)

    # UnPool ones constant then use it with a mul to select the values from grad
    permuted_output_shape = np.array(get_shape(op_inst.results[1].type))[permute_fw]
    permuted_input_shape = np.array(get_shape(op_inst.operands[1].type))[permute_fw]
    mask_constant = gs.Constant(
        name=ctx.get_unique_name("argpool_mask_const"),
        values=np.ones(permuted_output_shape).astype(np.float32),
    )
    intermediate_output_shape_nchw = gs.Constant(
        name=ctx.get_unique_name("argpool_intermediate_shape"),
        values=permuted_input_shape.astype(np.int64),
    )

    unpool_mask = gs.Variable(name=ctx.get_unique_name("maxunpool_out"))
    unpool_node = gs.Node(
        op="MaxUnpool",
        inputs=[mask_constant, argmax_var, intermediate_output_shape_nchw],
        outputs=[unpool_mask],
        name=ctx.get_unique_name("maxunpool_out"),
        attrs={
            "kernel_shape": kernel_shape,
            "strides": strides,
            "pads": padding,
        },
    )
    ctx.nodes.append(unpool_node)

    # The output of the Unpool is a float mask, we just element-wise multiply
    operand2 = ctx.get(op_inst.operands[1])
    operand_transpose = _add_single_transpose_node(
        input_var=operand2,
        direct_permute=permute_fw,
        ctx=ctx,
        doc_info="Permute to move windowed dimensions to the end for ArgPool mul",
    )
    mul_var = gs.Variable(name=ctx.get_unique_name("argpool_mul_out"))
    mul_node = gs.Node(
        op="Mul",
        inputs=[operand_transpose, unpool_mask],
        outputs=[mul_var],
        name=ctx.get_unique_name("argpool_mul"),
    )
    ctx.nodes.append(mul_node)

    # Then we apply again a MaxPool to remove the zeros
    out_var = gs.Variable(name=ctx.get_unique_name("argpool_maxpool_out"))
    maxpool_node = gs.Node(
        op="MaxPool",
        inputs=[mul_var],
        outputs=[out_var],
        name=ctx.get_unique_name("argpool_maxpool"),
        attrs={
            "kernel_shape": kernel_shape,
            "strides": strides,
            "pads": padding,
            "ceil_mode": 0,
        },
    )
    ctx.nodes.append(maxpool_node)

    # Then we transpose back to the original layout
    out_var = _add_single_transpose_node(
        input_var=out_var,
        direct_permute=permute_bw,
        ctx=ctx,
        doc_info="Permute back to original layout after ArgPool",
    )
    ctx.set(op_inst.results[1], out_var)


def _translate_argpool_experimental(
    *,
    op_inst: ir.Operation,
    ctx: GraphContext,
    kernel_shape: List[int],
    strides: List[int],
    padding: List[int],
    permute_fw: List[int],
    permute_bw: List[int],
):
    """
    Converts a StableHLO two-output reduce_window (max + argmax partner) to ONNX nodes.

    This implementation:
      1. Computes MaxPool to get the max values and absolute indices.
      2. Uses ScatterElements to propagate the corresponding values from the second tensor.
      3. Uses ReduceMax to collapse zeros, giving the carried tensor.
      4. Returns both outputs.
    """

    # --- Permute input to standard layout for pooling ---
    x_var = ctx.get(op_inst.operands[0])
    argmax_var = ctx.get(op_inst.operands[1])

    # Double transpose
    x_var = _add_single_transpose_node(
        input_var=x_var,
        direct_permute=permute_fw,
        ctx=ctx,
        doc_info="Permute input to NCHW or equivalent layout for pooling",
    )
    argmax_var = _add_single_transpose_node(
        input_var=argmax_var,
        direct_permute=permute_fw,
        ctx=ctx,
        doc_info="Permute input to NCHW or equivalent layout for pooling",
    )

    # Then first maxpool
    maxpool_vals_out_var = gs.Variable(name=ctx.get_unique_name("maxpool_vals_out"))
    maxpool_indices_var = gs.Variable(name=ctx.get_unique_name("maxpool_indices"))

    maxpool_node = gs.Node(
        op="MaxPool",
        inputs=[x_var],
        outputs=[maxpool_vals_out_var, maxpool_indices_var],
        name=ctx.get_unique_name("maxpool"),
        attrs={
            "kernel_shape": kernel_shape,
            "strides": strides,
            "pads": padding,
            "ceil_mode": 0,
        },
    )
    ctx.nodes.append(maxpool_node)

    # Flatten the indices to 1D for ScatterElements
    flattened_indices_var = gs.Variable(name=ctx.get_unique_name("flattened_indices"))
    flatten_indices_node = gs.Node(
        op="Flatten",
        inputs=[maxpool_indices_var],
        outputs=[flattened_indices_var],
        name=ctx.get_unique_name("flatten_indices"),
        attrs={"axis": 1},
    )
    ctx.nodes.append(flatten_indices_node)

    # Flatten the argmax_var to 1D for ScatterElements
    flattened_argmax_var = gs.Variable(name=ctx.get_unique_name("flattened_argmax"))
    flatten_argmax_node = gs.Node(
        op="Flatten",
        inputs=[argmax_var],
        outputs=[flattened_argmax_var],
        name=ctx.get_unique_name("flatten_argmax"),
        attrs={"axis": 1},
    )
    ctx.nodes.append(flatten_argmax_node)

    # Gather elements to scatter the argmax values according to the indices
    gathered_outs_var = gs.Variable(name=ctx.get_unique_name("gathered_outs"))
    gather_node = gs.Node(
        op="GatherElements",
        inputs=[flattened_argmax_var, flattened_indices_var],
        outputs=[gathered_outs_var],
        name=ctx.get_unique_name("gather_elements"),
        attrs={"axis": 1},
    )
    ctx.nodes.append(gather_node)

    # Reshape back to the pooled shape
    pooled_shape = np.array(get_shape(op_inst.results[0].type))[permute_fw]
    reshaped_gathered_var = gs.Variable(name=ctx.get_unique_name("reshaped_gathered"))
    shape_const = gs.Constant(
        name=ctx.get_unique_name("pooled_shape_const"),
        values=pooled_shape.astype(np.int64),
    )
    reshape_node = gs.Node(
        op="Reshape",
        inputs=[gathered_outs_var, shape_const],
        outputs=[reshaped_gathered_var],
        name=ctx.get_unique_name("reshape_gathered"),
    )
    ctx.nodes.append(reshape_node)

    # Transpose back to original layout
    maxpool_vals_out_var = _add_single_transpose_node(
        input_var=maxpool_vals_out_var,
        direct_permute=permute_bw,
        ctx=ctx,
        doc_info="Permute maxpool output back to original layout",
    )
    reshaped_gathered_var = _add_single_transpose_node(
        input_var=reshaped_gathered_var,
        direct_permute=permute_bw,
        ctx=ctx,
        doc_info="Permute gathered carried tensor back to original layout",
    )

    # --- Set both results properly ---
    ctx.set(op_inst.results[0], maxpool_vals_out_var)  # max values
    ctx.set(
        op_inst.results[1], reshaped_gathered_var
    )  # corresponding argmax-partner values


def _translate_sumpool_as_avgpool(
    *,
    op_inst: ir.Operation,
    ctx: GraphContext,
    kernel_shape: List[int],
    strides: List[int],
    padding: List[int],
    permute_fw: List[int],
    permute_bw: List[int],
):
    input_var = ctx.get(op_inst.operands[0])

    input_var = _add_single_transpose_node(
        input_var=input_var,
        direct_permute=permute_fw,
        ctx=ctx,
        doc_info="Permute to move windowed dimensions to the end for SumPool",
    )

    output_name = ctx.get_unique_name("sumpool_out")
    output_var = gs.Variable(name=output_name)

    # Create the weights
    mul_constant_shape = [1, 1] + kernel_shape
    constant_name = ctx.get_unique_name("sumpool_mul_constant")

    # Windows size
    wsize = np.prod(kernel_shape).item()

    output_shape = get_shape(op_inst.results[0].type)

    # First the AvgPool
    node = gs.Node(
        op="AveragePool",
        inputs=[input_var],
        outputs=[output_var],
        name=output_name,
        attrs={
            "kernel_shape": kernel_shape,
            "strides": strides,
            "pads": padding,
            "count_include_pad": 0,
        },
    )
    ctx.nodes.append(node)

    # Permute back to the original layout
    output_var = _add_single_transpose_node(
        input_var=output_var,
        direct_permute=permute_bw,
        ctx=ctx,
        doc_info="Permute back to original layout after SumPool",
    )
    # Add a mul by the window size
    mult_constant_np = np.ones(output_shape, dtype=np.float32) * wsize
    mul_constant_var = gs.Constant(name=constant_name, values=mult_constant_np)
    output_var_final = gs.Variable(name=ctx.get_unique_name("sumpool_out_final"))
    mul_node = gs.Node(
        op="Mul",
        inputs=[output_var, mul_constant_var],
        outputs=[output_var_final],
        name=ctx.get_unique_name("sumpool_mul"),
    )
    ctx.nodes.append(mul_node)
    ctx.set(op_inst.results[0], output_var_final)


# Currently unused
def _translate_sumpool_as_conv(
    *,
    op_inst: ir.Operation,
    ctx: GraphContext,
    kernel_shape: List[int],
    strides: List[int],
    padding: List[int],
    permute_fw: List[int],
    permute_bw: List[int],
):
    input_var = ctx.get(op_inst.operands[0])

    input_var = _add_single_transpose_node(
        input_var=input_var,
        direct_permute=permute_fw,
        ctx=ctx,
        doc_info="Permute to move windowed dimensions to the end for SumPool",
    )

    # Now we can add the SumPool as a Conv with all-1 weights
    output_name = ctx.get_unique_name("sumpool_out")
    output_var = gs.Variable(name=output_name)

    # Create the weights
    in_channels = get_shape(op_inst.operands[0].type)[-1]
    weight_shape = [in_channels, 1] + kernel_shape
    weights_name = ctx.get_unique_name("sumpool_weights")
    weights_var = gs.Variable(name=weights_name, shape=weight_shape, dtype=np.float32)
    weights_node = gs.Node(
        op="Constant",
        inputs=[],
        outputs=[weights_var],
        name=weights_name,
        attrs={"value": np.ones(weight_shape, dtype=np.float32)},
    )
    ctx.nodes.append(weights_node)

    node = gs.Node(
        op="Conv",
        inputs=[input_var, weights_var],
        outputs=[output_var],
        name=output_name,
        attrs={
            "kernel_shape": kernel_shape,
            "strides": strides,
            "pads": padding,
            "group": in_channels,
        },
    )
    ctx.nodes.append(node)

    # Finally, permute back to the original layout
    output_var = _add_single_transpose_node(
        input_var=output_var,
        direct_permute=permute_bw,
        ctx=ctx,
        doc_info="Permute back to original layout after SumPool",
    )
    ctx.set(op_inst.results[0], output_var)


@register_op("stablehlo.reduce_window")
def translate_reduce_window(op_inst: ir.Operation, ctx: GraphContext):

    # 1st read the common fields
    input_shape = get_shape(op_inst.operands[0].type)
    full_window_dimensions = _attr2value(
        op_inst.window_dimensions, [1] * len(input_shape)
    )
    padding = _attr2value(op_inst.padding, [[0, 0]] * len(input_shape))
    strides = _attr2value(op_inst.window_strides, [1] * len(input_shape))

    # Get the permute to do it NCHW
    permute_fw, permute_bw = _permutes_to_axes_at_end(full_window_dimensions)

    # 3rd Remove the 1s from window_dimensions, padding, strides
    window_dimensions = [
        full_window_dimensions[i]
        for i in range(len(full_window_dimensions))
        if full_window_dimensions[i] > 1
    ]
    padding = [padding[i] for i in range(len(padding)) if full_window_dimensions[i] > 1]
    strides = [strides[i] for i in range(len(strides)) if full_window_dimensions[i] > 1]

    # 4th Convert the padding to the ONNX format
    # ONNX expects [x1_begin, x2_begin..., x1_end, x
    padding = [p[0] for p in padding] + [p[1] for p in padding]

    if len(input_shape) > 4:
        raise NotImplementedError("Only 2D pooling is supported for now")
    # TODO: Check that any padding value < kernel size

    # Check the reduction op
    reduction_op = op_inst.body.blocks[0].operations[0]
    if isinstance(reduction_op, stablehlo.MaxOp):
        _translate_maxpool(
            op_inst=op_inst,
            ctx=ctx,
            kernel_shape=window_dimensions,
            strides=strides,
            padding=padding,
            permute_fw=permute_fw,
            permute_bw=permute_bw,
        )
    elif isinstance(reduction_op, stablehlo.AddOp):
        _translate_sumpool_as_avgpool(
            op_inst=op_inst,
            ctx=ctx,
            kernel_shape=window_dimensions,
            strides=strides,
            padding=padding,
            permute_fw=permute_fw,
            permute_bw=permute_bw,
        )
    elif isinstance(reduction_op, stablehlo.CompareOp) and len(op_inst.results) > 1:
        print(
            f"Reduce window of op {reduction_op} is not supported yet, \
                trying to swap it with a MaxPool with indices, but it may not work."
        )
        _translate_argpool_experimental(
            op_inst=op_inst,
            ctx=ctx,
            kernel_shape=window_dimensions,
            strides=strides,
            padding=padding,
            permute_fw=permute_fw,
            permute_bw=permute_bw,
        )
    else:
        raise NotImplementedError(f"Reduction op {reduction_op} not supported yet")


# TODO: Move this to a separate file
@register_op("stablehlo.select_and_scatter")
def translate_select_and_scatter(op_inst: ir.Operation, ctx: GraphContext):
    # For now we support it only if it is the opposite of a MaxPool
    input_var = ctx.get(op_inst.operands[0])

    # 1st block must have a greater op
    select_op = op_inst.select.blocks[0].operations[0]
    # TODO Check it is also GE
    if not isinstance(select_op, stablehlo.CompareOp):
        raise NotImplementedError(
            f"Select op {select_op} not supported yet in SelectAndScatter"
        )
    # 2nd block must have an Add op
    scatter_op = op_inst.scatter.blocks[0].operations[0]
    if not isinstance(scatter_op, stablehlo.AddOp):
        raise NotImplementedError(
            f"Scatter op {scatter_op} not supported yet in SelectAndScatter"
        )

    # Extract the common fields
    input_shape = get_shape(op_inst.operands[0].type)
    full_window_dimensions = _attr2value(
        op_inst.window_dimensions, [1] * len(input_shape)
    )
    padding = _attr2value(op_inst.padding, [[0, 0]] * len(input_shape))
    strides = _attr2value(op_inst.window_strides, [1] * len(input_shape))

    # Get the permute to do it NCHW
    permute_fw, permute_bw = _permutes_to_axes_at_end(full_window_dimensions)

    # 3rd Remove the 1s from window_dimensions, padding, strides
    window_dimensions = [
        full_window_dimensions[i]
        for i in range(len(full_window_dimensions))
        if full_window_dimensions[i] > 1
    ]
    padding = [padding[i] for i in range(len(padding)) if full_window_dimensions[i] > 1]
    strides = [strides[i] for i in range(len(strides)) if full_window_dimensions[i] > 1]

    # 4th Convert the padding to the ONNX format
    # ONNX expects [x1_begin, x2_begin..., x1_end, x
    padding = [p[0] for p in padding] + [p[1] for p in padding]

    if len(input_shape) > 4:
        raise NotImplementedError("Only 2D pooling is supported for now")

    # First we add a MaxPool to find the indices
    input_var = ctx.get(op_inst.operands[0])

    input_var = _add_single_transpose_node(
        input_var=input_var,
        direct_permute=permute_fw,
        ctx=ctx,
        doc_info="Permute to move windowed dimensions to the end for MaxPool",
    )

    # Now we can add the MaxPool
    output_name = ctx.get_unique_name("maxpool_out")
    output_var = gs.Variable(name=output_name)
    indices_var = gs.Variable(name=ctx.get_unique_name("maxpool_indices"))
    node = gs.Node(
        op="MaxPool",
        inputs=[input_var],
        outputs=[output_var, indices_var],
        name=output_name,
        attrs={
            "kernel_shape": window_dimensions,
            "strides": strides,
            "pads": padding,
            "ceil_mode": 0,
        },
    )
    ctx.nodes.append(node)

    # Now we can unpool
    input_scatter = ctx.get(op_inst.operands[1])

    # Transpose the input scatter too
    input_scatter = _add_single_transpose_node(
        input_var=input_scatter,
        direct_permute=permute_fw,
        ctx=ctx,
        doc_info="Permute to move windowed dimensions to the end for MaxUnpool",
    )

    output_name = ctx.get_unique_name("unpool_out")
    output_shape = np.array(get_shape(op_inst.results[0].type))[permute_fw]
    output_shape_var = gs.Constant(
        name=ctx.get_unique_name("unpool_output_shape"),
        values=output_shape.astype(np.int64),
    )
    output_var = gs.Variable(name=output_name)
    unpool_node = gs.Node(
        op="MaxUnpool",
        inputs=[input_scatter, indices_var, output_shape_var],
        outputs=[output_var],
        name=output_name,
        attrs={"kernel_shape": window_dimensions, "strides": strides, "pads": padding},
    )
    unpool_node.doc_string = "MaxUnpool to implement SelectAndScatter"
    ctx.nodes.append(unpool_node)

    # Transpose back to the original layout
    output_var = _add_single_transpose_node(
        input_var=output_var,
        direct_permute=permute_bw,
        ctx=ctx,
        doc_info="Permute back to original layout after MaxPool",
    )
    ctx.set(op_inst.results[0], output_var)
