# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx_graphsurgeon as gs
from jaxlib.mlir import ir

from stablehlo2onnx._graph_context import GraphContext
from stablehlo2onnx._translator import register_op

from .utils import _attr2value, _convert_data_type, get_shape


@register_op("stablehlo.constant")
def translate_constant(op_inst: ir.Operation, ctx: GraphContext):
    value_attr = _attr2value(op_inst.attributes["value"])
    if np.isscalar(value_attr) and isinstance(value_attr, float):
        dtype = np.float32
    elif np.isscalar(value_attr) and isinstance(value_attr, int):
        dtype = np.int64
    else:
        raise NotImplementedError(
            "Only scalar float or int constants are supported for now"
        )
    # value_attr = np.array(value_attr, dtype=np.float32).reshape((1, 1))
    value_np = np.array(value_attr, dtype=dtype)
    const_node = gs.Constant(name=ctx.get_unique_name("const"), values=value_np)
    ctx.set(op_inst.results[0], const_node)
