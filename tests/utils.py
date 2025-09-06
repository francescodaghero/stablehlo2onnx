from jax import export
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir, passmanager


def unroll_dictionary_to_list(params_dict, get_values=False, prefix=""):
    """
    Unrolls the params of a jax model into a list
    If get_values is True, returns the values, otherwise the names
    """
    params_list = []
    for layer_name, layer_params in params_dict.items():
        # Sort the internal keys by name
        for param_name, param_value in sorted(layer_params.items()):
            if get_values:
                params_list.append(param_value)
            else:
                params_list.append(prefix + layer_name + "_" + param_name)
    return params_list


def get_optimized_stablehlo_asm(module_str):
    """Apply built-in MLIR optimization passes."""
    with jax_mlir.make_ir_context() as context:
        stablehlo_module = ir.Module.parse(module_str, context=context)

        # Create pass manager for the module
        pm = passmanager.PassManager("builtin.module", context=context)

        # Add canonicalization and CSE passes to function level
        pm.add("func.func(canonicalize,cse)")

        # Add symbol dead code elimination at module level
        pm.add("symbol-dce")

        # Add final canonicalization
        pm.add("canonicalize")

        # Run the passes
        pm.run(stablehlo_module.operation)

        return stablehlo_module.operation.get_asm(large_elements_limit=20)


def from_jax_to_stablehlo(
    func,
    args,
) -> str:
    exported = export.export(func)(*args)
    mlir_str = exported.mlir_module()
    return get_optimized_stablehlo_asm(mlir_str)
