# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

from typing import Callable, Dict, List, Union


class TranslatorRegistry:
    def __init__(self):
        """
        Singleton class to manage the registry of translation functions.
        """
        self._registry: Dict[str, Callable] = {}

    def __new__(cls, *args, **kwargs):
        """Ensure that only one instance of the registry exists."""
        if not hasattr(cls, "instance"):
            cls.instance = super(TranslatorRegistry, cls).__new__(cls)
        return cls.instance

    def register_function(self, op_name: str):
        """Decorator to register a function as a translator for a specific operation."""

        def decorator(func: Callable):
            self._registry[op_name] = func
            return func

        return decorator

    def get_function(self, op_name: str) -> Union[Callable, None]:
        """Retrieve a registered function by operation name."""
        if op_name not in self._registry:
            raise ValueError(f"Operation '{op_name}' is not registered.")
        return self._registry[op_name]

    def list_operations(self) -> List[str]:
        """List all registered operation names."""
        return list(self._registry.keys())


def register_op(op_name: str):
    """Decorator to register a function as a translator for a specific operation."""

    def decorator(func: Callable):
        OpRegistryInstance.register_function(op_name)(func)
        return func

    return decorator


# Initialize the singleton instance of the registry
OpRegistryInstance = TranslatorRegistry()
