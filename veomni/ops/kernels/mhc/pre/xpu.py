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

"""Fused XPU DeepSeek-V4/V4.1 mHC pre transform (okeanos_dl native kernels)."""

from __future__ import annotations

import torch
from torch import Tensor

from ..xpu_backend import fused_mhc_backend
from . import eager as _eager


def wrapper(
    hidden_streams: Tensor,
    fn: Tensor,
    scale: Tensor,
    base: Tensor,
    norm_eps: float,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    *,
    collapse: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run mHC pre/Sinkhorn with okeanos fused projection, Sinkhorn and aggregate kernels."""
    backend = fused_mhc_backend()
    supported = (
        backend is not None
        and hc_mult == 4
        and hidden_streams.ndim == 4
        and hidden_streams.shape[-2] == 4
        and hidden_streams.is_cuda
        and hidden_streams.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 1 <= sinkhorn_iters <= 32
        and fn.is_cuda
        and scale.is_cuda
        and base.is_cuda
        and fn.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and scale.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and base.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and fn.shape == ((2 + hc_mult) * hc_mult, hc_mult * hidden_streams.shape[-1])
        and base.shape[-1] == fn.shape[0]
        and scale.numel() == 3
    )
    if not supported:
        return _eager.wrapper(
            hidden_streams,
            fn,
            scale,
            base,
            norm_eps,
            hc_mult,
            sinkhorn_iters,
            hc_eps,
            collapse=collapse,
        )

    batch, seq_len, n, dim = hidden_streams.shape
    flat = hidden_streams.flatten(2).reshape(batch * seq_len, n * dim).float()
    pre, post, comb_logits, _rms = backend.fused_proj_rms_compute_h(
        flat,
        fn.float().contiguous(),
        scale[0:1].float().contiguous(),
        scale[1:2].float().contiguous(),
        scale[2:3].float().contiguous(),
        base.float().contiguous(),
        hc_mult,
        eps=norm_eps,
        compute_h_eps=hc_eps,
        eps_inside_sqrt=True,
    )
    pre = pre.view(batch, seq_len, n)
    post = post.view(batch, seq_len, n)
    comb = backend.fused_sinkhorn(comb_logits.view(batch, seq_len, n, n), sinkhorn_iters, hc_eps)
    if not collapse:
        return pre, post, comb
    collapsed = backend.fused_h_aggregate(hidden_streams.float(), pre).to(hidden_streams.dtype)
    return post, comb, collapsed

