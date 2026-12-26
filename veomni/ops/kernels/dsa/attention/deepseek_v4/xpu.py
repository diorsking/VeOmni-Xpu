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

"""DeepSeek-V4 sparse MQA on Kunlun P800 XPU via FlashMLA/XFA sparse kernels.

The XPU stack ships a port of FlashMLA's sparse prefill kernel
(``flash_mla.flash_mla_sparse_fwd`` -> ``torch.ops.xflashmla.sparse_forward``)
and the matching backward (``torch.ops.xcudnn.hybrid_attention_backward``
through ``cudnn.deepseek_sparse_attention.xpu.api``). Both operate on the
candidate list the model already builds: ``q [S, H, D]``, a single shared
KV head ``kv [T, 1, D]`` and ``topk_idxs [S, 1, K]`` with ``-1`` sentinels.
They avoid materialising the gathered ``fp32 [S, K, D]`` table that the eager
row builds, which is both faster and an order of magnitude smaller in memory.

Calls that do not follow the DSA candidate-list contract (no ``topk_idxs``,
explicit ``cmp_kv``, dropout, attention weights, unsupported dtype/head dim)
fall back to the eager row.
"""

from __future__ import annotations

import math
import os

import torch
from torch import Tensor

from ......utils import logging
from ...sparse_indices import CompressedCandidates
from . import eager


logger = logging.get_logger(__name__)

_KERNELS = None


def _kernels():
    global _KERNELS
    if _KERNELS is None:
        try:
            import flash_mla
            from cudnn.deepseek_sparse_attention.xpu import api as dsa_xpu_api
        except ImportError as exc:
            raise RuntimeError(
                "dsa_attention 'xpu' requires the XPU FlashMLA and cudnn packages "
                "(flash_mla with BACKEND='xpu' and cudnn.deepseek_sparse_attention)"
            ) from exc
        if getattr(flash_mla, "BACKEND", None) != "xpu":
            raise RuntimeError(
                f"dsa_attention 'xpu' requires the XPU FlashMLA build, got BACKEND={getattr(flash_mla, 'BACKEND', None)!r}"
            )
        _KERNELS = (flash_mla.flash_mla_sparse_fwd, dsa_xpu_api)
    return _KERNELS


_BACKWARD_GEMM_MODES = ("auto", "float", "tfloat32", "xbfloat16")


def _backward_gemm_mode() -> str:
    """Translate the shared XFA GEMM mode into one the DSA wrapper accepts.

    The XPU runtime profile exports ``XFA_GEMM_TYPE=float16`` for its fast
    kernels, while the sparse-attention backward wrapper only accepts
    ``auto/float/tfloat32/xbfloat16`` and raises on ``float16``. Map bf16 aliases
    to ``xbfloat16`` and fall back to ``auto`` for unknown values.
    """
    mode = os.environ.get("XFA_BWD_GEMM_TYPE", os.environ.get("XFA_GEMM_TYPE", "auto"))
    if mode in _BACKWARD_GEMM_MODES:
        return mode
    if mode in ("float16", "fp16", "bfloat16", "bf16"):
        return "xbfloat16"
    return "auto"


class _XPUSparseAttention(torch.autograd.Function):
    """FlashMLA sparse forward + XFA hybrid backward for one batch entry."""

    @staticmethod
    def forward(ctx, q: Tensor, kv: Tensor, attn_sink: Tensor, topk_idxs: Tensor, sm_scale: float):
        """Run the XPU FlashMLA sparse forward and cache tensors for backward."""
        flash_mla_sparse_fwd, _ = _kernels()
        out, _max_logits, lse = flash_mla_sparse_fwd(
            q,
            kv,
            topk_idxs,
            float(sm_scale),
            d_v=q.shape[-1],
            attn_sink=attn_sink,
        )
        ctx.save_for_backward(q, kv, attn_sink, topk_idxs, out, lse)
        ctx.sm_scale = float(sm_scale)
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, grad_out: Tensor, _grad_lse):
        """Return dq/dkv/d_sink from the XFA hybrid sparse attention backward."""
        _, dsa_xpu_api = _kernels()
        q, kv, attn_sink, topk_idxs, out, lse = ctx.saved_tensors
        if grad_out is None:
            dq = torch.zeros_like(q) if ctx.needs_input_grad[0] else None
            dkv = torch.zeros_like(kv) if ctx.needs_input_grad[1] else None
            dsink = torch.zeros_like(attn_sink) if ctx.needs_input_grad[2] else None
            return dq, dkv, dsink, None, None
        previous_mode = os.environ.get("XFA_BWD_GEMM_TYPE")
        os.environ["XFA_BWD_GEMM_TYPE"] = _backward_gemm_mode()
        try:
            result = dsa_xpu_api.sparse_attention_backward_wrapper(
                q=q,
                kv=kv,
                out=out,
                dout=grad_out.contiguous(),
                lse=lse,
                attn_sink=attn_sink,
                topk_idxs=topk_idxs,
                softmax_scale=ctx.sm_scale,
            )
        finally:
            if previous_mode is None:
                os.environ.pop("XFA_BWD_GEMM_TYPE", None)
            else:
                os.environ["XFA_BWD_GEMM_TYPE"] = previous_mode
        return result["dq"], result["dkv"], result["d_sink"], None, None


def _sparse_attention_single(
    q: Tensor,
    kv: Tensor,
    attn_sink: Tensor,
    topk_idxs: Tensor,
    sm_scale: float,
    return_lse: bool,
) -> tuple[Tensor, Tensor | None]:
    """Run one batch entry: q ``[S, H, D]``, kv ``[T, D]``, indices ``[S, K]``."""
    seq_len, n_heads, _ = q.shape
    q_flat = q.contiguous()
    kv_flat = kv.reshape(-1, 1, kv.shape[-1]).contiguous()
    idx_flat = topk_idxs.reshape(seq_len, 1, topk_idxs.shape[-1]).to(torch.int32).contiguous()
    out, lse_raw = _XPUSparseAttention.apply(q_flat, kv_flat, attn_sink, idx_flat, sm_scale)
    if not return_lse:
        return out, None

    # FlashMLA returns the natural-log LSE without the sink; the eager row (and
    # ``dense_sparse_mqa_target``) expects log2(sum exp logits + exp sink).
    # An empty candidate row reports lse=+inf; the eager row leaves only the sink
    # contribution there, so mirror that instead of propagating inf.
    sink = attn_sink.float().view(1, n_heads).expand_as(lse_raw)
    lse_f = lse_raw.float()
    lse_full = torch.where(torch.isfinite(lse_f), torch.logaddexp(lse_f, sink), sink)
    lse = (lse_full * math.log2(math.e)).detach()
    return out, lse


def wrapper(
    q: Tensor,
    ori_kv: Tensor,
    cmp_kv: Tensor | None,
    attn_sink: Tensor,
    position_ids: Tensor,
    *,
    sliding_window: int,
    compress_ratio: int,
    candidates: CompressedCandidates | None = None,
    packed_sequence_slices: tuple[tuple[int, int], ...] | None = None,
    query_offset: int = 0,
    attention_mask: Tensor | None = None,
    sm_scale: float | None = None,
    return_lse: bool = False,
    dropout: float = 0.0,
    return_attn_weights: bool = False,
    topk_idxs: Tensor | None = None,
) -> Tensor | tuple[Tensor, ...]:
    """Run DeepSeek-V4 sparse attention through the XPU FlashMLA kernels.

    The model supplies the candidate list directly (``topk_idxs``) with the
    window rows and compressed rows already concatenated in ``ori_kv``.
    Calls without a candidate list, with a separate compressed table, dropout,
    attention-weight outputs or an unsupported layout run the eager row.
    """
    if topk_idxs is None:
        logger.warning_once(
            "xpu DeepSeek-V4 sparse attention requires explicit topk_idxs; running the eager row."
        )
    supported = (
        topk_idxs is not None
        and cmp_kv is None
        and dropout == 0.0
        and not return_attn_weights
        and q.is_cuda
        and q.dtype == torch.bfloat16
        and ori_kv.dtype == torch.bfloat16
        and q.shape[-1] == 512
        and ori_kv.shape[-1] == q.shape[-1]
        and ori_kv.ndim == 3
        and topk_idxs.ndim == 3
        and topk_idxs.shape[0] == q.shape[0]
        and topk_idxs.shape[1] == q.shape[1]
    )
    if not supported:
        return eager.wrapper(
            q,
            ori_kv,
            cmp_kv,
            attn_sink,
            position_ids,
            sliding_window=sliding_window,
            compress_ratio=compress_ratio,
            candidates=candidates,
            packed_sequence_slices=packed_sequence_slices,
            query_offset=query_offset,
            attention_mask=attention_mask,
            sm_scale=sm_scale,
            return_lse=return_lse,
            dropout=dropout,
            return_attn_weights=return_attn_weights,
            topk_idxs=topk_idxs,
        )

    _kernels()
    scale = q.shape[-1] ** -0.5 if sm_scale is None else float(sm_scale)
    sink = attn_sink.float().contiguous()
    batch, seq_len, n_heads, head_dim = q.shape
    kv_len = ori_kv.shape[1]

    if seq_len == 0:
        out = q.new_zeros((batch, 0, n_heads, head_dim))
        lse = q.new_zeros((batch, 0, n_heads), dtype=torch.float32) if return_lse else None
        return (out, lse) if return_lse else out

    if batch == 1:
        out, lse = _sparse_attention_single(q[0], ori_kv[0], sink, topk_idxs[0], scale, return_lse)
        out = out.unsqueeze(0)
        if lse is not None:
            lse = lse.unsqueeze(0)
    else:
        outputs, lses = [], []
        for b in range(batch):
            o, l = _sparse_attention_single(
                q[b], ori_kv[b], sink, topk_idxs[b], scale, return_lse
            )
            outputs.append(o)
            if return_lse:
                lses.append(l)
        out = torch.stack(outputs, dim=0)
        lse = torch.stack(lses, dim=0) if return_lse else None

    del kv_len
    if return_lse:
        return out, lse.detach()
    return out

