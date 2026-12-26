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

"""Fused XPU DeepSeek-V4 mHC residual post-mix."""

from __future__ import annotations

import torch
from torch import Tensor

from ..xpu_backend import fused_mhc_backend
from . import eager as _eager


def wrapper(
    output: Tensor,
    residual: Tensor,
    post: Tensor,
    comb: Tensor,
) -> Tensor:
    """Mix the sublayer output back into the streams with the okeanos fused post kernel."""
    backend = fused_mhc_backend()
    dtype = residual.dtype
    supported = (
        backend is not None
        and residual.ndim == 4
        and residual.shape[-2] == 4
        and residual.is_cuda
        and dtype in (torch.float16, torch.bfloat16)
        and output.is_cuda
        and output.dtype == dtype
        and output.shape == residual.shape[:2] + residual.shape[3:]
        and post.is_cuda
        and post.shape == residual.shape[:3]
        and comb.is_cuda
        and comb.shape == residual.shape[:3] + (4,)
    )
    if not supported:
        return _eager.wrapper(output, residual, post, comb)
    return backend.fused_h_post_bda(
        comb.to(dtype),
        residual,
        post.to(dtype),
        output,
        None,
    )

