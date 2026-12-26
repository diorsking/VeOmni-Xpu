# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4 RMSNorm on TransformerEngine XPU kernels (fp32 affine scale)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ....registry import SavedState
from ..group import apply_group_size_fallback_weighted
from ..xte_backend import te_rmsnorm_kernels
from . import eager as _eager


@dataclass(frozen=True)
class _Meta:
    """Whether the eager path ran, plus eps for that fallback."""

    empty: bool
    eps: float
    use_eager: bool = False


def _eager_fallback(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, SavedState]:
    output, saved = _eager.forward(x, weight, eps=eps)
    eager_meta = saved.metadata
    assert isinstance(eager_meta, _eager._Meta)
    return output, SavedState(saved.tensors, _Meta(eager_meta.empty, eps, use_eager=True))


def forward(x: Tensor, weight: Tensor, *, eps: float) -> tuple[Tensor, SavedState]:
    """Fused TE RMSNorm, flattening leading dims to 2D and saving ``(x, weight, rstd)``."""
    if x.numel() == 0:
        return _eager_fallback(x, weight, eps)
    kernels = te_rmsnorm_kernels()
    supported = (
        kernels is not None
        and x.is_cuda
        and weight.is_cuda
        and x.dtype == weight.dtype
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.ndim >= 1
        and weight.ndim == 1
        and weight.shape[0] == x.shape[-1]
    )
    if not supported:
        return _eager_fallback(x, weight, eps)

    rmsnorm_fwd, _ = kernels
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    weight_cont = weight.contiguous()
    output, rstd = rmsnorm_fwd(x2, weight_cont, eps, 0, False)
    return output.reshape(orig_shape), SavedState((x2, weight_cont, rstd), _Meta(False, eps))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor, Tensor]:
    """Return ``(grad_x, grad_weight)`` from the TE RMSNorm backward kernel."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    x, weight, *optional_rstd = saved.tensors
    if meta.use_eager:
        return _eager.backward(grad_output, SavedState(saved.tensors, _eager._Meta(meta.empty, meta.eps)))
    kernels = te_rmsnorm_kernels()
    assert kernels is not None
    _, rmsnorm_bwd = kernels
    (rstd,) = optional_rstd
    dy = grad_output.reshape(x.shape).contiguous()
    grad_x, grad_weight = rmsnorm_bwd(dy, x, rstd.contiguous(), weight.contiguous(), 0, False)
    return grad_x.reshape(grad_output.shape), grad_weight.reshape(weight.shape)


forward, backward = apply_group_size_fallback_weighted(forward, backward, _eager.forward, _eager.backward)

