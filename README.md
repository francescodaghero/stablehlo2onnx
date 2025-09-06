# StableHLO2ONNX

A python-based, easily extensible converter from stablehlo to ONNX.

## Package Overview
### Installation
Currently this package is not available on PyPi, install it as follows:
```bash
pip install git+https://github.com/francescodaghero/stablehlo2onnx
```

### Usage
Import the convert function and run it on the MLIR file. If all stablehlo operators used are supported, the convertion should run immediately.
```python
from stablehlo2onnx import convert
convert(
    mlir_file_path,
    onnx_out_file_path,
    enable_optimization_passes = True
)

```
See the tests/ folder for more examples.

## Implementing an operator
Import the decorator from the package and decorate your function. See under stablehlo2onnx/_ops/ for some examples.

```python
from stablehlo2onnx import register_op
@register_op("mlir_operation.name")
def custom_function(op_inst, ctx):
    """
    op_inst: the mlir Operation (see MLIR python bindings for details)
    ctx: the GraphContext class, under stablehlo2onnx._graph_context.GraphContext
    """
    
    # Parse your op
    ...

    # Get the inputs
    onnx_operand0 = ctx.get(op_inst.operands[0])

    # Generate the node/s with onnx-graphsurgeon
    ...

    # Update the graph
    ctx.nodes.append(your_nodes)
    ctx.set(op_inst.results[0], node_output_variable)

```
