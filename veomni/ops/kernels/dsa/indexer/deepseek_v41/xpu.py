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

"""DeepSeek-V4.1 sparse-attention indexer on Kunlun P800 XPU.

The XPU stack provides ``cudnn.deepseek_sparse_attention.xpu.indexer.indexer_scores``
(``torch.ops.xcudnn.indexer_scores``), a fused kernel for
``sum_h w_h * relu(q_h . k^T)`` with XBF16 MAC and FP32 accumulation. This row
uses it to compute the full ``[S, T]`` score matrix (instead of the eager
chunked ``bf16 [chunk, H, T]`` einsum + ``relu/weight`` reductions) and keeps
the existing visibility mask, candidate-block filtering and top-k selection
unchanged, so the candidate layout is identical to the eager row.

Calls with unsupported dtype/device/layout fall back to eager.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ......utils import logging
from . import eager as _eager
from .helper import select_topk_from_scores


logger = logging.get_logger(__name__)

_INDEXER_QUERY_CHUNK = 256
_NATIVE_SCORES = None
_CSA2_OPS = None


def _csa2_ops():
    """Load the XPU CSA2 block-max and top-k compaction kernels once."""
    global _CSA2_OPS
    if _CSA2_OPS is None:
        try:
            from flash_mla.xpu import _ensure_loaded
        except ImportError as exc:
            raise RuntimeError("dsa_indexer 'xpu' candidate filtering requires the XPU flash_mla package") from exc
        _ensure_loaded()
        _CSA2_OPS = (torch.ops.xflashmla.csa2_block_max, torch.ops.xflashmla.csa2_compact_positions)
    return _CSA2_OPS


def _native_indexer_scores():
    global _NATIVE_SCORES
    if _NATIVE_SCORES is None:
        try:
            from cudnn._xpu_native import native
            from cudnn.deepseek_sparse_attention.xpu.indexer import indexer_scores
        except ImportError as exc:
            raise RuntimeError(
                "dsa_indexer 'xpu' requires the XPU cudnn deepseek_sparse_attention package"
            ) from exc
        # The xcudnn ops are registered when the native library is loaded.
        native()
        _NATIVE_SCORES = indexer_scores
    return _NATIVE_SCORES


def _concat_chunks(chunks: list[Tensor]) -> Tensor:
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)


def _native_topk(
    scores: Tensor,
    range_ends: Tensor,
    topk: int,
    *,
    candidate_block_size: int = 0,
    candidate_topk_blocks: int = 0,
    is_candidate_source: bool = False,
    candidates: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Select candidates with the XPU CSA2 compact-topk kernels.

    ``csa2_compact_positions`` returns the top finite columns of every row
    interval in ascending order, with ``-1`` padding, and skips ``-inf`` entries;
    this is the same candidate set the torch helper selects after its
    ``-inf`` masking. Candidate-source block selection uses
    ``csa2_block_max`` + the same compaction over block maxima.
    """
    csa2_block_max, csa2_compact_positions = _csa2_ops()
    batch, seq_len, compressed_len = scores.shape
    ends = range_ends.reshape(-1).to(torch.int32).contiguous()
    selected_batches: list[Tensor] = []
    reachable_batches: list[Tensor] = []
    idx_batches: list[Tensor] = []
    emitted_batches: list[Tensor] = []

    for b in range(batch):
        scores_b = scores[b]
        if is_candidate_source:
            num_blocks = compressed_len // candidate_block_size
            block_max, num_valid_blocks = csa2_block_max(
                scores_b.contiguous(), ends, candidate_block_size
            )
            k_blocks = min(candidate_topk_blocks, num_blocks)
            block_ids, _ = csa2_compact_positions(
                block_max.contiguous(), num_valid_blocks.contiguous(), k_blocks
            )
            keep_ext = torch.zeros((seq_len, num_blocks + 1), dtype=torch.bool, device=scores.device)
            safe_blocks = block_ids.long()
            safe_blocks.masked_fill_(safe_blocks < 0, num_blocks)
            keep_ext.scatter_(1, safe_blocks, torch.ones_like(block_ids, dtype=torch.bool))
            emitted_batches.append(keep_ext[:, :num_blocks])
        elif candidates is not None:
            num_blocks = compressed_len // candidate_block_size
            cand_b = candidates[b]
            scores_b.view(seq_len, num_blocks, candidate_block_size).masked_fill_(
                ~cand_b.unsqueeze(-1), -torch.inf
            )

        ids, _ = csa2_compact_positions(scores_b.contiguous(), ends, topk)
        selected_b = ids.long()
        selected_b.masked_fill_(selected_b < 0, 0)
        selected_batches.append(selected_b)
        reachable_batches.append(ids >= 0)
        idx_batches.append(ids.to(torch.int32))

    selected = torch.stack(selected_batches, dim=0)
    reachable = torch.stack(reachable_batches, dim=0)
    topk_idxs = torch.stack(idx_batches, dim=0)
    emitted = torch.stack(emitted_batches, dim=0) if is_candidate_source else None
    return selected, reachable, topk_idxs, emitted


def wrapper(
    query: Tensor,
    index_k: Tensor,
    weights: Tensor,
    range_starts: Tensor,
    range_ends: Tensor,
    topk: int,
    *,
    return_scores: bool = False,
    candidate_block_size: int = 0,
    candidate_topk_blocks: int = 0,
    is_candidate_source: bool = False,
    candidates: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Run the DeepSeek-V4.1 two-stage sparse indexer with XPU native scores.

    Falls back to the eager row when the inputs are not CUDA-layout BF16
    ``index_head_dim == 128``, or when the compressed table is empty.
    """
    batch, seq_len, n_heads, head_dim = query.shape
    compressed_len = index_k.shape[1]
    topk = min(topk, compressed_len)

    supported = (
        compressed_len > 0
        and topk > 0
        and query.is_cuda
        and query.dtype == torch.bfloat16
        and index_k.dtype == torch.bfloat16
        and index_k.ndim == 3
        and index_k.shape[0] == batch
        and index_k.shape[-1] == head_dim
        and head_dim == 128
        and weights.shape == (batch, seq_len, n_heads)
        and range_starts.ndim == 1
        and range_ends.ndim == 1
        and range_starts.shape[0] == seq_len
        and range_ends.shape[0] == seq_len
    )
    if not supported:
        return _eager.wrapper(
            query,
            index_k,
            weights,
            range_starts,
            range_ends,
            topk,
            return_scores=return_scores,
            candidate_block_size=candidate_block_size,
            candidate_topk_blocks=candidate_topk_blocks,
            is_candidate_source=is_candidate_source,
            candidates=candidates,
        )

    indexer_scores = _native_indexer_scores()
    device = query.device
    with torch.no_grad():
        scores = torch.empty((batch, seq_len, compressed_len), device=device, dtype=torch.float32)
        q_det = query.detach()
        k_det = index_k.detach()
        w_fp32 = weights.detach().float()
        cols = torch.arange(compressed_len, device=device)
        starts = range_starts.reshape(-1)
        ends = range_ends.reshape(-1)
        visible = (cols.unsqueeze(0) >= starts.unsqueeze(1)) & (cols.unsqueeze(0) < ends.unsqueeze(1))
        for b in range(batch):
            native_scores = indexer_scores(
                q_det[b].contiguous(),
                k_det[b].contiguous(),
                w_fp32[b].contiguous(),
            )
            scores[b].copy_(native_scores)
            scores[b].masked_fill_(~visible, -torch.inf)
        del native_scores

        can_native_topk = not (is_candidate_source and candidates is not None)
        if is_candidate_source:
            can_native_topk = (
                can_native_topk
                and candidate_block_size > 0
                and candidate_topk_blocks > 0
                and compressed_len % candidate_block_size == 0
            )
        elif candidates is not None:
            can_native_topk = (
                can_native_topk
                and candidate_block_size > 0
                and compressed_len % candidate_block_size == 0
                and candidates.shape == (batch, seq_len, compressed_len // candidate_block_size)
            )
        if can_native_topk:
            selected, reachable, topk_idxs, emitted_candidates = _native_topk(
                scores,
                range_ends,
                topk,
                candidate_block_size=candidate_block_size,
                candidate_topk_blocks=candidate_topk_blocks,
                is_candidate_source=is_candidate_source,
                candidates=candidates,
            )
        else:
            selected, reachable, topk_idxs, emitted_candidates = select_topk_from_scores(
                scores,
                range_starts,
                range_ends,
                topk,
                candidate_block_size=candidate_block_size,
                candidate_topk_blocks=candidate_topk_blocks,
                is_candidate_source=is_candidate_source,
                candidates=candidates,
                inplace_mask=True,
            )
        del scores

    if not return_scores:
        return topk_idxs, None, emitted_candidates

    # Differentiable student scores over the selected candidates; identical to
    # the eager row so the indexer KL objective keeps the same gradient path.
    student_chunks = []
    for begin in range(0, seq_len, _INDEXER_QUERY_CHUNK):
        end = min(begin + _INDEXER_QUERY_CHUNK, seq_len)
        sel_chunk = selected[:, begin:end]
        k_sel = index_k.gather(
            1, sel_chunk.reshape(batch, -1, 1).expand(-1, -1, index_k.size(-1))
        ).unflatten(1, (end - begin, topk))
        q_chunk = query[:, begin:end]
        w_chunk = weights[:, begin:end].float().unsqueeze(-1)
        s_chunk = (torch.einsum("bshd,bskd->bshk", q_chunk, k_sel).float().relu() * w_chunk).sum(dim=2)
        student_chunks.append(s_chunk)
    student = _concat_chunks(student_chunks).masked_fill(~reachable, -torch.inf)
    return topk_idxs, student, emitted_candidates

