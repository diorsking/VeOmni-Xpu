# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused XPU DeepSeek-V4.1 mHC multi-stream weighted collapse."""

from __future__ import annotations

import torch
from torch import Tensor

from ..xpu_backend import fused_mhc_backend
from . import eager as _eager


def wrapper(hidden_streams: Tensor, pre: Tensor) -> Tensor:
    """Collapse the streams with the okeanos fused aggregate kernel."""
    backend = fused_mhc_backend()
    supported = (
        backend is not None
        and hidden_streams.ndim == 4
        and hidden_streams.shape[-2] == 4
        and hidden_streams.is_cuda
        and hidden_streams.dtype in (torch.float16, torch.bfloat16)
        and pre.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and pre.shape == hidden_streams.shape[:2] + (4,)
        and pre.is_cuda
    )
    if not supported:
        return _eager.wrapper(hidden_streams, pre)
    # Keep the collapse product and sum in FP32 like the eager row, then cast
    # once to the activation dtype; this matches eager bitwise at this shape.
    return backend.fused_h_aggregate(hidden_streams.float(), pre).to(hidden_streams.dtype)

