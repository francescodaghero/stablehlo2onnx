# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx
import onnx_graphsurgeon as gs


def match_avgpool(
    fpath_onnx: str, fpath_out_onnx: str = "", verify: bool = True, verbose: bool = True
) -> None:
    """
    StableHLO -> SumPool + Div(Window)
    ONNX -> AveragePool + Mul(Window) + Div(Window)
    This pass looks for the Mul-Div pattern and removes both nodes, leaving only the AveragePool
    For safety, for now it works only if AveragePool is present in the graph.
    """

    if fpath_out_onnx == "":
        fpath_out_onnx = fpath_onnx

    to_remove = []
    counter = 0
    graph = gs.import_onnx(onnx.load(fpath_onnx))
    n_avgpool = 0
    for node in graph.nodes:
        if node.op == "AveragePool":
            n_avgpool += 1
    if n_avgpool == 0:
        return

    for node in graph.nodes:
        # Find match for Div(Mul(X, Constant value), Constant value)
        # If Constant value of Mul and Div are the same, then we can remove both

        if node.op == "Div" and len(node.inputs) == 2:
            first_input_op = node.inputs[0].inputs[0]
            second_input_op = node.inputs[1]

            if (
                isinstance(second_input_op, gs.Constant)
                and first_input_op.op == "Mul"
                and isinstance(first_input_op.inputs[1], gs.Constant)
                and np.array_equal(
                    first_input_op.inputs[1].values, second_input_op.values
                )
            ):
                mul_op = first_input_op
                const_value = second_input_op.values

                # Support only a single unique constant value
                if len(np.unique(const_value)) != 1:
                    continue

                # Chain the input of the Mul to the output of the Div
                mul_op.inputs[0].inputs[0].outputs[0] = node.outputs[0]

                to_remove.append(mul_op)
                to_remove.append(node)

                counter += 1

    for node in to_remove:
        node.inputs.clear()
        node.outputs.clear()

    graph.toposort().fold_constants().cleanup()
    onnx_model = gs.export_onnx(graph)

    if verify:
        onnx.checker.check_model(onnx_model, full_check=True)
    onnx.save(onnx_model, fpath_out_onnx)

    if verbose:
        print(f"Merged {counter} Mul-Div from AvgPool nodes")
