# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

"""
StableHLO to ONNX conversion library.

A simple stablehlo2onnx.convert call is all you need to convert a StableHLO file to ONNX.
See the README.md for more information.
"""

try:
    from importlib.metadata import version

    __version__ = version("stablehlo2onnx")
except Exception:
    __version__ = "0.0.0"

from . import _ops
from ._translator import register_op
from .convert import convert
