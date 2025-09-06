# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

"""
Operations module, containts all the registered operations.

To add a new operation, create a new file in this directory and use the
@register_op decorator to register the operation.
Or decorate a custom function you provide, with signature

    def your_name(op_inst: ir.Operation, ctx: GraphContext) -> None
"""

from .arithmetic import *
from .constant import *
from .convolution import *
from .dotproduct import *
from .function import *
from .layout import *
from .logical import *
from .others import *
from .pad import *
from .reduce import *
from .windowing import *
