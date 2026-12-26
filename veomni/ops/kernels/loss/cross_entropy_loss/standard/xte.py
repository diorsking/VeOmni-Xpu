# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""TransformerEngine XPU fused-linear cross-entropy pair."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .....registry import SavedState
from ......xpu.te_loss import te_parallel_cross_entropy
from . import eager as _eager
from .eager import _needs_input_grad, flatten_tokens


@dataclass(frozen=True)
class _Meta:
    """Whether the eager path ran and which precomputed grads are stored."""

    use_eager: bool = False
    hidden_needs_grad: bool = True
    weight_needs_grad: bool = True
    eager_meta: Any = None


def _eager_fallback(
    hidden: Tensor,
    labels: Tensor,
    weight: Tensor,
    logits_bias: Tensor | None,
    logits_bias_weight: Tensor | None,
    *,
    ignore_index: int,
    num_items_in_batch: int | Tensor | None,
    grad_enabled: bool | None,
) -> tuple[Tensor, SavedState]:
    loss, saved = _eager.forward(
        hidden,
        labels,
        weight,
        logits_bias,
        logits_bias_weight,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        grad_enabled=grad_enabled,
    )
    return loss, SavedState(saved.tensors, _Meta(use_eager=True, eager_meta=saved.metadata))


def forward(
    hidden: Tensor,
    labels: Tensor,
    weight: Tensor,
    logits_bias: Tensor | None = None,
    logits_bias_weight: Tensor | None = None,
    *,
    ignore_index: int = -100,
    num_items_in_batch: int | Tensor | None = None,
    grad_enabled: bool | None = None,
) -> tuple[Tensor, SavedState]:
    """Fused linear + TE online-softmax CE; precomputes hidden/weight grads."""
    parallel_ce = te_parallel_cross_entropy()
    supported = (
        parallel_ce is not None
        and logits_bias is None
        and logits_bias_weight is None
        and weight.numel() > 0
        and hidden.is_cuda
        and weight.is_cuda
        and labels.is_cuda
        and hidden.ndim == 2
        and weight.ndim == 2
        and labels.ndim == 1
        and hidden.shape[0] == labels.numel()
        and hidden.shape[1] == weight.shape[1]
        and hidden.dtype == weight.dtype
        and hidden.dtype in (torch.bfloat16, torch.float16)
        and hidden.numel() > 0
    )
    if not supported:
        return _eager_fallback(
            hidden,
            labels,
            weight,
            logits_bias,
            logits_bias_weight,
            ignore_index=ignore_index,
            num_items_in_batch=num_items_in_batch,
            grad_enabled=grad_enabled,
        )

    compute_grads = torch.is_grad_enabled() if grad_enabled is None else grad_enabled
    hidden_needs_grad = _needs_input_grad(hidden, compute_grads)
    weight_needs_grad = _needs_input_grad(weight, compute_grads)
    hidden_flat, labels_flat = flatten_tokens(hidden, labels)
    weight_flat = weight.contiguous()
    labels_long = labels_flat.to(torch.long)

    with torch.enable_grad():
        hidden_in = hidden_flat.detach().requires_grad_(hidden_needs_grad)
        weight_in = weight_flat.detach().requires_grad_(weight_needs_grad)
        logits = F.linear(hidden_in, weight_in)
        token_loss = parallel_ce(
            logits.unsqueeze(0),
            labels_long.unsqueeze(0),
            label_smoothing=0.0,
            reduce_loss=False,
            ignore_idx=ignore_index,
        ).reshape(-1)
        valid = labels_long != ignore_index
        loss_sum = (token_loss * valid).sum()
        if num_items_in_batch is not None:
            if isinstance(num_items_in_batch, Tensor):
                denominator = num_items_in_batch.to(dtype=loss_sum.dtype, device=loss_sum.device)
                denominator = torch.where(denominator == 0, torch.ones_like(denominator), denominator)
            else:
                denominator = 1 if num_items_in_batch == 0 else num_items_in_batch
            loss = loss_sum / denominator
        else:
            loss = loss_sum / valid.sum().clamp(min=1)
        grad_inputs = []
        if hidden_needs_grad:
            grad_inputs.append(hidden_in)
        if weight_needs_grad:
            grad_inputs.append(weight_in)
        grads = torch.autograd.grad(loss, grad_inputs) if grad_inputs else ()
    grad_iter = iter(grads)
    grad_hidden = next(grad_iter).reshape(hidden.shape) if hidden_needs_grad else hidden.new_empty(0)
    grad_weight = next(grad_iter).reshape(weight.shape) if weight_needs_grad else weight.new_empty(0)
    return loss.detach(), SavedState(
        (grad_hidden, grad_weight),
        _Meta(False, hidden_needs_grad, weight_needs_grad),
    )


def backward(
    grad_output: Tensor, saved: SavedState
) -> tuple[Tensor | None, None, Tensor | None, None, None]:
    """Scale the precomputed hidden/weight grads by the incoming loss gradient."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    if meta.use_eager:
        return _eager.backward(grad_output, SavedState(saved.tensors, meta.eager_meta))
    grad_hidden, grad_weight = saved.tensors
    scale = grad_output.to(grad_hidden.dtype)
    return (
        grad_hidden * scale if meta.hidden_needs_grad else None,
        None,
        grad_weight * scale if meta.weight_needs_grad else None,
        None,
        None,
    )

