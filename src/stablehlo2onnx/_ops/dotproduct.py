# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs
from jaxlib.mlir import ir

from stablehlo2onnx._graph_context import GraphContext
from stablehlo2onnx._translator import register_op

from .layout import _add_single_transpose_node
from .utils import _convert_data_type, get_shape
import logging


def _parse_dot_dimension_numbers(attr):
    if attr is None:
        return [1], [0]
    fields = str(attr).replace("#stablehlo.dot<", "").replace(">", "").split(", ")
    for field in fields:
        if field.startswith("lhs_contracting_dimensions = ["):
            # Extract the contracting dimensions
            lhs_contracting_dims = [
                int(dim)
                for dim in field.split("lhs_contracting_dimensions = [")[1]
                .split("]")[0]
                .split(", ")
            ]
        elif field.startswith("rhs_contracting_dimensions = ["):
            rhs_contracting_dims = [
                int(dim)
                for dim in field.split("rhs_contracting_dimensions = [")[1]
                .split("]")[0]
                .split(", ")
            ]
        else:
            raise NotImplementedError(
                f"Field {field} not supported in dot_dimension_numbers"
            )
    return lhs_contracting_dims, rhs_contracting_dims


def translate_dot_general_as_matmul(op_inst: ir.Operation, ctx: GraphContext):
    lhs, rhs = op_inst.operands
    shaped_type = ir.ShapedType(op_inst.result.type)
    # Helper values
    last_dim = len(get_shape(op_inst.result.type)) - 1
    last_dim_str = str(last_dim)
    out_dtype = _convert_data_type(shaped_type.element_type)
    lhs_var = ctx.get(lhs)
    rhs_var = ctx.get(rhs)

    output_name = ctx.get_unique_name("dot_out")
    output_shape = get_shape(op_inst.result.type)
    output_var = gs.Variable(name=output_name, shape=output_shape, dtype=out_dtype)

    lhs_contracting_dims, rhs_contracting_dims = _parse_dot_dimension_numbers(
        op_inst.dot_dimension_numbers
    )
    # 1, 0 or 0, 1
    lhs_layout = ["0", "1"] if lhs_contracting_dims == [1] else ["1", "0"]
    rhs_layout = ["0", "1"] if rhs_contracting_dims == [0] else ["1", "0"]

    lhs_var = _add_single_transpose_node(
        input_var=lhs_var,
        perm_from=lhs_layout,
        perm_to=["0", "1"],
        ctx=ctx,
        doc_info="(lhs transpose for dot_general)",
    )

    rhs_var = _add_single_transpose_node(
        input_var=rhs_var,
        perm_from=rhs_layout,
        perm_to=["0", "1"],
        ctx=ctx,
        doc_info="(rhs transpose for dot_general)",
    )

    dot_node = gs.Node(
        op="MatMul",
        inputs=[lhs_var, rhs_var],
        outputs=[output_var],
        name=f"DotGeneral_{len(ctx.nodes)}",
        attrs={},
    )
    ctx.nodes.append(dot_node)
    ctx.set(op_inst.result, output_var)


def translate_dot_general_as_einsum(op_inst: ir.Operation, ctx: GraphContext):
    lhs, rhs = op_inst.operands
    shaped_type = ir.ShapedType(op_inst.result.type)
    out_dtype = _convert_data_type(shaped_type.element_type)
    lhs_var = ctx.get(lhs)
    rhs_var = ctx.get(rhs)

    output_name = ctx.get_unique_name("dot_out")
    output_shape = get_shape(op_inst.result.type)
    output_var = gs.Variable(name=output_name, shape=output_shape, dtype=out_dtype)

    lhs_contracting_dims, rhs_contracting_dims = _parse_dot_dimension_numbers(
        op_inst.dot_dimension_numbers
    )

    lhs_shape = get_shape(lhs.type)
    rhs_shape = get_shape(rhs.type)

    # Create character mappings
    char_counter = ord("a")
    lhs_chars = []
    rhs_chars = []

    # Assign characters to LHS dimensions
    for i in range(len(lhs_shape)):
        if i in lhs_contracting_dims:
            # Contracting dimensions will be assigned later to match RHS
            lhs_chars.append(None)
        else:
            lhs_chars.append(chr(char_counter))
            char_counter += 1

    # Assign characters to RHS dimensions
    for i in range(len(rhs_shape)):
        if i in rhs_contracting_dims:
            # Use the same character as the corresponding LHS contracting dimension
            contract_idx = rhs_contracting_dims.index(i)
            lhs_contract_dim = lhs_contracting_dims[contract_idx]
            contract_char = chr(char_counter)
            rhs_chars.append(contract_char)
            lhs_chars[lhs_contract_dim] = contract_char
            char_counter += 1
        else:
            rhs_chars.append(chr(char_counter))
            char_counter += 1

    # Build einsum strings
    einsum_str_lhs = "".join(lhs_chars)
    einsum_str_rhs = "".join(rhs_chars)

    # Output contains all non-contracting dimensions
    einsum_str_out = ""
    for i, char in enumerate(lhs_chars):
        if i not in lhs_contracting_dims:
            einsum_str_out += char
    for i, char in enumerate(rhs_chars):
        if i not in rhs_contracting_dims:
            einsum_str_out += char

    einsum_str = f"{einsum_str_lhs},{einsum_str_rhs}->{einsum_str_out}"

    einsum_node = gs.Node(
        op="Einsum",
        inputs=[lhs_var, rhs_var],
        outputs=[output_var],
        name=f"DotGeneral_Einsum_{len(ctx.nodes)}",
        attrs={"equation": einsum_str},
    )
    ctx.nodes.append(einsum_node)
    ctx.set(op_inst.result, output_var)


@register_op("stablehlo.dot_general")
def translate_dot_general(op_inst: ir.Operation, ctx: GraphContext):
    lhs, rhs = op_inst.operands
    lhs_shape = get_shape(lhs.type)
    rhs_shape = get_shape(rhs.type)

    if len(lhs_shape) == 2 and len(rhs_shape) == 2:
        translate_dot_general_as_matmul(op_inst, ctx)
    else:
        logging.warning(
            "DotGeneral with non-matrix inputs detected, using Einsum translation."
        )
        translate_dot_general_as_einsum(op_inst, ctx)
