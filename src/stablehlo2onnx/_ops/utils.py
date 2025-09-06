# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, List, Union

import numpy as np
from jaxlib.mlir import ir

# Code adapted from TVM's StableHLO translator:
# https://github.com/apache/tvm/blob/main/python/tvm/relax/frontend/stablehlo/stablehlo_translator.py#L75


def get_shape(inpt_type) -> List[Any]:
    """Get the shape from Type like tensor<1x2xf32>"""

    shape_type = inpt_type
    if isinstance(shape_type, ir.Type):
        shape_type = ir.ShapedType(shape_type)
    ret = []
    for i in range(shape_type.rank):
        # get_dim_size
        if shape_type.is_dynamic_dim(i):
            raise NotImplementedError(
                "Dynamic dimensions are not supported yet. "
                "Please use a static shape."
            )
        else:
            ret.append(shape_type.get_dim_size(i))

    return ret


def _convert_data_type(input_type):
    """converts the data type from mlir to tvm."""

    if ir.ShapedType.isinstance(input_type):
        input_type = ir.ShapedType(input_type).element_type

    input_type = str(input_type)
    if input_type == "f16":
        return "float16"
    elif input_type in ["f32", "F32Type"]:
        return "float32"
    elif input_type in ["f64", "F64Type"]:
        return "float64"
    elif input_type == "i1":
        return "bool"
    elif input_type == "i8":
        return "int8"
    elif input_type == "i16":
        return "int16"
    elif input_type == "i32":
        return "int32"
    elif input_type == "i64":
        return "int64"
    elif input_type == "ui8":
        return "uint8"
    elif input_type == "ui16":
        return "uint16"
    elif input_type == "ui32":
        return "uint32"
    elif input_type == "ui64":
        return "uint64"
    else:
        raise NotImplementedError(f"input_type {input_type} is not handled yet")


def _attr2value(node, default_val=None) -> Union[Any, List[Any]]:
    if node is None:
        return default_val
    if ir.IntegerAttr.isinstance(node):
        int_attr = ir.IntegerAttr(node)
        return int_attr.value
    if ir.FloatAttr.isinstance(node):
        float_attr = ir.FloatAttr(node)
        return float_attr.value
    if ir.DenseIntElementsAttr.isinstance(node):
        dense_attr = ir.DenseIntElementsAttr(node)
    elif ir.DenseFPElementsAttr.isinstance(node):
        dense_attr = ir.DenseFPElementsAttr(node)
    elif ir.DenseI64ArrayAttr.isinstance(node):
        dense_attr = ir.DenseI64ArrayAttr(node)
        return list(dense_attr)
    else:
        raise ValueError("Unsupported Attribute type: " + str(type(node)))
    ret = []
    for val in dense_attr:
        ret.append(val)
    shape = get_shape(node.type)
    dtype = _convert_data_type(node.type)
    return np.asarray(ret, dtype).reshape(shape).tolist()


def cast_to_onnx_int(type_str) -> int:
    # TODO: Fix this
    if type_str in ["i16", "ui16"]:
        return 2
    elif type_str in ["i32", "ui32"]:
        return 3
    elif type_str in ["i64", "ui64"]:
        return 4
    elif type_str == "bool":
        return 9
    elif type_str == "float32":
        return 1
    else:
        raise NotImplementedError(
            f"Data type {type_str} not supported for ONNX Cast to int"
        )
