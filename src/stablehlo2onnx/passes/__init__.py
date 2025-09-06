# SPDX-FileCopyrightText: 2025 Francesco Daghero
#
# SPDX-License-Identifier: Apache-2.0

"""
Passes module, contains various graph transformation passes.
The idea is that it may be simpler to manipulate the ONNX graph after conversion 1:1 from StableHLO,
rather than trying to do everything in one pass.
"""

from ._match_avgpool import match_avgpool
from ._merge_maxunpool import match_maxunpool
