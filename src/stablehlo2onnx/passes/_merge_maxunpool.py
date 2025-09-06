# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import onnx
import onnx_graphsurgeon as gs


def match_maxunpool(
    fpath_onnx: str, fpath_out_onnx: str = "", verify: bool = True, verbose: bool = True
) -> None:
    """
    StableHLO -> MaxUnpool forces a duplicate MaxPool that outputs indices before it
    We can merge with the MaxPool used to compute only the values and remove the duplicate
    """

    if fpath_out_onnx == "":
        fpath_out_onnx = fpath_onnx

    to_remove = []
    counter = 0
    graph = gs.import_onnx(onnx.load(fpath_onnx))
    n_unpool = 0
    for node in graph.nodes:
        if node.op == "MaxUnpool":
            n_unpool += 1
    if n_unpool == 0:
        return

    for node in graph.nodes:
        # Find the unpool, go back Unpool-> MaxPool -> (Optional Transpose) -> INode
        # Check if INode has another output (Optional Transpose) -> MaxPool2
        # Remove Maxpool1 and enhance MaxPool2 to output indices too, then connect the indices to the Unpool
        if node.op == "MaxUnpool":
            unpool_node = node
            maxpool1_node = node.inputs[1].inputs[0]
            if maxpool1_node.op != "MaxPool":
                continue
            inode = maxpool1_node.inputs[0].inputs[0]
            unpool_path = maxpool1_node
            while inode.op == "Transpose":
                unpool_path = inode
                inode = inode.inputs[0].inputs[0]

            # Inode: The node itself, if we want to check if the outputs are doubled, we use .outputs
            # Now check if the other output of inode is another MaxPool
            inode_outputs = inode.outputs[0]
            if len(inode_outputs.outputs) < 2:
                continue
            for output_var in inode.outputs:
                output_node = output_var.outputs[0]
                if output_node == unpool_path:
                    continue
                while output_node.op == "Transpose":
                    output_node = output_node.outputs[0].outputs[0]
                if output_node.op != "MaxPool":
                    continue
                maxpool2_node = output_node

                # Check that attrs are the same
                attrs_to_check = ["kernel_shape", "pads", "strides", "dilations"]
                if all(
                    maxpool1_node.attrs.get(attr) == maxpool2_node.attrs.get(attr)
                    for attr in attrs_to_check
                ):
                    # We have a match!
                    counter += 1
                    # Enhance maxpool2 to output indices too
                    output_indices = gs.Variable(
                        name=maxpool2_node.outputs[0].name + "_indices", dtype=np.int64
                    )
                    maxpool2_node.outputs.append(output_indices)
                    # Connect the indices output to the unpool

                    unpool_node.inputs[1] = maxpool2_node.outputs[1]
                    # Remove maxpool1 and its possible transpose
                    to_remove.append(maxpool1_node)
                    break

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
