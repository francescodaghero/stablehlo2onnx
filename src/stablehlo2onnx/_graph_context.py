# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

from typing import Dict, List

import onnx_graphsurgeon as gs
from jaxlib.mlir import ir


class GraphContext:
    """
    Context class to hold the state of the graph during the conversion.
    Ideally, this is called internally in the convert function and not by an user.
    """

    def __init__(self, unroll_reduce: bool = True, unroll_transpose: bool = True):
        self.env: Dict[ir.Value, gs.Variable] = {}
        self.graph = gs.Graph()
        self.nodes: List[gs.Node] = list()
        self.outputs: List[gs.Variable] = list()
        self.inputs = []
        self.unroll_reduce = unroll_reduce
        self.unroll_transpose = unroll_transpose

        self.value_counter = 0

    def get(self, value: ir.Value) -> gs.Variable:
        return self.env[value]

    def set(self, value: ir.Value, var: gs.Variable):
        self.env[value] = var

    def get_unique_name(self, base_name: str) -> str:
        name = f"{base_name}_{self.value_counter}"
        self.value_counter += 1
        return name
