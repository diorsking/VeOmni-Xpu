# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Vectorized routed-expert MLP for XPU (torch_xmlir).

DeepSeek-V4.1 routing is heavily skewed on P800 runs (a single expert can take
10x its fair share), so padding every expert to the global max is both wasteful
and memory-unsafe. The eager row instead walks 128 experts in Python and
accumulates through index_add_, which is CPU-dispatch-bound on this stack.

This row implements a chunked grouped-GEMM with an explicit autograd Function:

* active experts are sorted by token count and packed into chunks of similar
  size bounded by a padded-row budget and a slot cap;
* forward runs one padded bmm pair per chunk with the chunk's weight slice;
* backward re-runs each chunk's small local autograd graph under enable_grad
  and accumulates weight gradients into a single full-size buffer, so no
  slice/index_select backward ever materialises full-size zero gradients;
* routing weights (fp32) and the optional DeepSeek-V4 SwiGLU clamp match the
  eager loop semantics;
* any EP>1 or non-positive width raises / is rejected by the caller.
"""

from __future__ import annotations

import os

import torch
from torch import Tensor

from ....activation import resolve
from ..shared.act_fn_experts import merged_experts_act_fn_forward

#: Padded rows per chunk (slots * max_count) for the chunked grouped GEMM.
_ROW_BUDGET = 32768
#: Max experts per chunk (bounds the transient copied weight slice / grad).
_MAX_SLOTS = 32


def _build_chunks(counts: list[int], row_budget: int, max_slots: int) -> list[list[int]]:
    active = [e for e, c in enumerate(counts) if c > 0]
    active.sort(key=lambda e: (-counts[e], e))
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for e in active:
        c = counts[e]
        if cur:
            new_max = c if c > cur_max else cur_max
            if (len(cur) + 1) * new_max > row_budget or len(cur) >= max_slots or c * 2 < cur_max:
                chunks.append(cur)
                cur = []
                cur_max = 0
        cur.append(e)
        if c > cur_max:
            cur_max = c
    if cur:
        chunks.append(cur)
    return chunks


def _pack_chunks(
    index: Tensor,
    num_tokens: int,
    num_experts: int,
    device,
    row_budget: int,
    max_slots: int,
):
    flat_experts = index.reshape(-1).to(torch.long)
    num_pairs = flat_experts.numel()
    top_k = index.shape[1]
    counts = torch.bincount(flat_experts, minlength=num_experts)
    order = torch.argsort(flat_experts, stable=True)
    pair_tokens = torch.arange(num_tokens, device=device).unsqueeze(1).expand(num_tokens, top_k).reshape(-1)
    starts = torch.zeros(num_experts, dtype=torch.long, device=device)
    if num_experts > 1:
        starts[1:] = counts.cumsum(0)[:-1]

    chunks = []
    for experts in _build_chunks(counts.tolist(), row_budget, max_slots):
        exps = torch.tensor(experts, dtype=torch.long, device=device)
        cnt = counts.index_select(0, exps)
        max_count = int(cnt.max().item())
        total = int(cnt.sum().item())
        slot_ids = torch.repeat_interleave(torch.arange(len(experts), device=device), cnt)
        local_starts = cnt.cumsum(0) - cnt
        within = torch.arange(total, device=device) - local_starts.index_select(0, slot_ids)
        flat_rows = slot_ids * max_count + within
        global_pos = starts.index_select(0, exps).index_select(0, slot_ids) + within
        pair_idx = order.index_select(0, global_pos)
        tokens = pair_tokens.index_select(0, pair_idx)
        padded_tokens = torch.zeros(len(experts) * max_count, dtype=torch.long, device=device)
        padded_tokens[flat_rows] = tokens
        chunks.append((exps, padded_tokens, flat_rows, pair_idx, len(experts), max_count))
    return chunks, num_pairs


class _ChunkedExpertsFn(torch.autograd.Function):
    """Chunked padded-bmm routed SwiGLU experts with chunk-replay backward."""

    @staticmethod
    def forward(ctx, hidden, index, weights, gate_up, down, activation, swiglu_limit, row_budget, max_slots):
        """Run the routed experts chunk by chunk and keep chunk metadata for replay."""
        num_tokens, hidden_dim = hidden.shape
        device = hidden.device
        chunks, num_pairs = _pack_chunks(index, num_tokens, gate_up.shape[0], device, row_budget, max_slots)
        act_fn = resolve(activation)
        weights_flat = weights.reshape(-1)
        out_flat = torch.zeros(num_pairs, hidden_dim, dtype=hidden.dtype, device=device)
        for exps, padded_tokens, flat_rows, pair_idx, num_slots, max_count in chunks:
            x = hidden.index_select(0, padded_tokens).view(num_slots, max_count, hidden_dim)
            gu_w = gate_up.index_select(0, exps)
            gate_up_out = torch.bmm(x, gu_w.transpose(1, 2))
            gate, up = gate_up_out.chunk(2, dim=-1)
            if swiglu_limit is not None:
                gate = gate.clamp(max=swiglu_limit)
                up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
            act = act_fn(gate) * up
            dn_w = down.index_select(0, exps)
            out = torch.bmm(act, dn_w.transpose(1, 2)).reshape(-1, hidden_dim)
            rows = out.index_select(0, flat_rows)
            w = weights_flat.index_select(0, pair_idx)
            scaled = (rows.float() * w.float().unsqueeze(-1)).to(hidden.dtype)
            out_flat.index_copy_(0, pair_idx, scaled)
        final = out_flat.view(num_tokens, index.shape[1], hidden_dim).sum(dim=1, dtype=torch.float32)
        ctx.save_for_backward(hidden, weights, gate_up, down)
        ctx.chunks = chunks
        ctx.meta = (num_tokens, hidden_dim, index.shape[1], activation, swiglu_limit)
        return final.to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_final):
        """Recompute each chunk with autograd and accumulate expert/weight gradients."""
        hidden, weights, gate_up, down = ctx.saved_tensors
        chunks = ctx.chunks
        num_tokens, hidden_dim, top_k, activation, swiglu_limit = ctx.meta
        device = hidden.device
        act_fn = resolve(activation)
        num_pairs = num_tokens * top_k
        weights_flat = weights.reshape(-1)
        grad_final_f = grad_final.float()
        g_pair = grad_final_f.unsqueeze(1).expand(num_tokens, top_k, hidden_dim).reshape(num_pairs, hidden_dim)

        grad_hidden = torch.zeros_like(hidden)
        grad_gate_up = torch.zeros_like(gate_up)
        grad_down = torch.zeros_like(down)
        grad_weights = torch.zeros(num_pairs, dtype=weights.dtype, device=device)

        for exps, padded_tokens, flat_rows, pair_idx, num_slots, max_count in chunks:
            with torch.enable_grad():
                x = hidden.detach().index_select(0, padded_tokens).view(num_slots, max_count, hidden_dim)
                x.requires_grad_(True)
                gu_w = gate_up.detach().index_select(0, exps).requires_grad_(True)
                dn_w = down.detach().index_select(0, exps).requires_grad_(True)
                w = weights_flat.detach().index_select(0, pair_idx).requires_grad_(True)
                gate_up_out = torch.bmm(x, gu_w.transpose(1, 2))
                gate, up = gate_up_out.chunk(2, dim=-1)
                if swiglu_limit is not None:
                    gate = gate.clamp(max=swiglu_limit)
                    up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
                act = act_fn(gate) * up
                out = torch.bmm(act, dn_w.transpose(1, 2)).reshape(-1, hidden_dim)
                rows = out.index_select(0, flat_rows)
                scaled = (rows.float() * w.float().unsqueeze(-1)).to(hidden.dtype)
                loss_c = (scaled.float() * g_pair.index_select(0, pair_idx)).sum()
                loss_c.backward()
            grad_hidden.index_add_(0, padded_tokens, x.grad.reshape(-1, hidden_dim))
            grad_gate_up.index_add_(0, exps, gu_w.grad)
            grad_down.index_add_(0, exps, dn_w.grad)
            grad_weights.index_copy_(0, pair_idx, w.grad)

        return (
            grad_hidden,
            None,
            grad_weights.view(num_tokens, top_k),
            grad_gate_up,
            grad_down,
            None,
            None,
            None,
            None,
        )


def chunked_experts_forward(
    hidden_states: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
    gate_up_proj: Tensor,
    down_proj: Tensor,
    act_fn,
    num_experts: int,
    swiglu_limit: float | None = None,
    row_budget: int = _ROW_BUDGET,
    max_slots: int = _MAX_SLOTS,
    activation: str = "silu",
) -> Tensor:
    """Forward routed SwiGLU experts over unsharded weights in token-bounded chunks."""
    del act_fn
    if gate_up_proj.shape[0] != num_experts:
        raise ValueError("chunked experts requires unsharded (EP=1) weights")
    num_tokens, hidden_dim = hidden_states.shape
    if top_k_index.shape[1] == 0 or num_tokens == 0:
        return hidden_states.new_zeros((num_tokens, hidden_dim)) + hidden_states * 0
    counts = torch.bincount(top_k_index.reshape(-1).to(torch.long), minlength=num_experts)
    if os.environ.get("VEOMNI_XPU_MOE_STATS") == "1" and os.environ.get("RANK") in (None, "0"):
        max_count = int(counts.max().item())
        print(
            f"MOE_STATS tokens={num_tokens} max_count={max_count} "
            f"chunks={len(_build_chunks(counts.tolist(), row_budget, max_slots))}",
            flush=True,
        )
    return _ChunkedExpertsFn.apply(
        hidden_states,
        top_k_index,
        top_k_weights,
        gate_up_proj,
        down_proj,
        activation,
        swiglu_limit,
        row_budget,
        max_slots,
    )


def wrapper(
    hidden_states: Tensor,
    routing_weights: Tensor,
    selected_experts: Tensor,
    fc1_1_weight: Tensor,
    fc1_2_weight: Tensor,
    fc2_weight: Tensor,
    fc1_1_2_weight: Tensor,
    *,
    num_experts: int,
    swiglu_limit: float | None = None,
    assume_distinct_experts: bool = False,
    block_size: int = 128,
    dtype: str = "fp8",
    activation: str = "silu",
) -> Tensor:
    """XPU chunked grouped-GEMM routed-experts MLP (merged or split fc1)."""
    del assume_distinct_experts, block_size, dtype
    has_split = fc1_1_weight is not None and fc1_1_weight.numel() > 0
    if has_split:
        if fc1_2_weight is None or fc1_2_weight.numel() == 0:
            raise ValueError("Split fc1 mode requires both fc1_1_proj and fc1_2_proj.")
        if fc1_1_2_weight is not None and fc1_1_2_weight.numel() > 0:
            raise ValueError("Provide either split fc1 weights or merged gate_up_proj, not both.")
        gate_up_proj = torch.cat([fc1_1_weight, fc1_2_weight], dim=1)
    else:
        if fc1_1_2_weight is None or fc1_1_2_weight.numel() == 0:
            raise ValueError("Provide either split fc1 weights or merged gate_up_proj, not neither.")
        gate_up_proj = fc1_1_2_weight
    if gate_up_proj.shape[0] != num_experts:
        raise ValueError(
            "xpu moe_experts requires unsharded (EP=1) weights: "
            f"got {gate_up_proj.shape[0]} local experts for num_experts={num_experts}."
        )
    row_budget = int(os.environ.get("VEOMNI_XPU_MOE_CHUNK_ROWS", _ROW_BUDGET))
    max_slots = int(os.environ.get("VEOMNI_XPU_MOE_MAX_SLOTS", _MAX_SLOTS))
    return chunked_experts_forward(
        hidden_states,
        selected_experts,
        routing_weights,
        gate_up_proj,
        fc2_weight,
        resolve(activation),
        num_experts,
        swiglu_limit,
        row_budget=row_budget,
        max_slots=max_slots,
        activation=activation,
    )
