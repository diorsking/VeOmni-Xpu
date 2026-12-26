# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""TE/XTE grouped-GEMM routed-expert MLP for XPU (torch_xmlir).

Uses the XTE packed 3D ``tex.moe_fc_fusion`` and
``tex.moe_bwd_weight_fusion`` kernels through
``XteGroupedLinearFunction``: expert tokens are sorted once by expert and
computed as two grouped GEMMs (gate/up and down) without padding chunks,
Python chunk replay or per-chunk host synchronisation. The routing weight is
applied per (token, expert) pair after the down projection and reduced over
top-k in FP32, matching the chunked XPU row's arithmetic.

Falls back to the chunked XPU row when TE is unavailable or inputs are
outside the supported layout.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ....activation import resolve
from . import xpu as xpu_chunked

_TE_KERNELS = None
_TE_CHECKED = False


def _te_kernels():
    """Lazily load XTE's grouped-GEMM kernel entry points."""
    global _TE_KERNELS, _TE_CHECKED
    if _TE_CHECKED:
        return _TE_KERNELS
    if not torch.cuda.is_available():
        return None
    try:
        import transformer_engine.pytorch  # noqa: F401  (loads extension and optimizer hook)
        from transformer_engine.pytorch.module.grouped_linear import (
            fc_fusion_context,
            fast_fc_direction_enabled,
            moe_bwd_weight_fusion,
            moe_fc_fusion,
        )
    except ImportError:
        kernels = None
    else:
        kernels = (moe_fc_fusion, moe_bwd_weight_fusion, fc_fusion_context, fast_fc_direction_enabled)
    _TE_CHECKED = True
    _TE_KERNELS = kernels
    return _TE_KERNELS


class _XteGroupedLinearFn(torch.autograd.Function):
    """Grouped GEMM forward/dgrad/wgrad on XTE kernels with a single saved-tensor unpack.

    TE's ``XteGroupedLinearFunction.backward`` reads ``ctx.saved_tensors`` twice
    (dgrad then wgrad), which non-reentrant gradient checkpointing rejects. This
    Function unpacks once and calls the same kernels with the same layout.
    """

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, tokens_per_expert: Tensor) -> Tensor:
        """Run the XTE grouped GEMM and save input, weight and LOD once."""
        moe_fc_fusion, _, fc_fusion_context, fast_fc_direction_enabled = _te_kernels()
        lod = torch.cumsum(torch.nn.functional.pad(tokens_per_expert, (1, 0)), dim=0).int()
        x = x.contiguous()
        weight = weight.contiguous()
        ctx.inp_shape = x.shape
        ctx.inp_dtype = x.dtype
        ctx.inp_device = x.device
        ctx.save_for_backward(x, weight, lod)
        with fc_fusion_context(fast_fc_direction_enabled("fprop")):
            return moe_fc_fusion(
                x,
                weight,
                lod,
                bias=None,
                rhs_trans=True,
                rhs_is_parameter=False,
            )

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        """Return dgrad via moe_fc_fusion and wgrad via moe_bwd_weight_fusion."""
        moe_fc_fusion, moe_bwd_weight_fusion, fc_fusion_context, fast_fc_direction_enabled = _te_kernels()
        x, weight, lod = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_x = None
        grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.empty(ctx.inp_shape, dtype=ctx.inp_dtype, device=ctx.inp_device)
            with fc_fusion_context(fast_fc_direction_enabled("dgrad")):
                moe_fc_fusion(
                    grad_output,
                    weight,
                    lod,
                    rhs_trans=False,
                    out=grad_x,
                    rhs_is_parameter=False,
                    is_dgrad=True,
                )
        if ctx.needs_input_grad[1]:
            grad_weight = torch.empty_like(weight)
            with fc_fusion_context(fast_fc_direction_enabled("wgrad")):
                moe_bwd_weight_fusion(
                    grad_output,
                    x,
                    lod,
                    lhs_trans=True,
                    out=grad_weight,
                )
        return grad_x, grad_weight, None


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
    """Run routed experts through XTE grouped GEMM kernels with chunked-XPU fallback."""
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
            "xpu_te moe_experts requires unsharded (EP=1) weights: "
            f"got {gate_up_proj.shape[0]} local experts for num_experts={num_experts}."
        )

    backend = _te_kernels()
    supported = (
        backend is not None
        and hidden_states.ndim == 2
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.shape[0] > 0
        and hidden_states.shape[1] > 0
        and selected_experts.ndim == 2
        and selected_experts.dtype in (torch.int32, torch.int64)
        and selected_experts.is_cuda
        and selected_experts.shape[0] == hidden_states.shape[0]
        and selected_experts.shape[1] > 0
        and routing_weights.shape == selected_experts.shape
        and routing_weights.is_cuda
        and gate_up_proj.ndim == 3
        and gate_up_proj.shape[0] == num_experts
        and gate_up_proj.shape[1] % 2 == 0
        and gate_up_proj.dtype == torch.bfloat16
        and gate_up_proj.is_cuda
        and fc2_weight is not None
        and fc2_weight.ndim == 3
        and fc2_weight.shape == (num_experts, hidden_states.shape[1], gate_up_proj.shape[1] // 2)
        and fc2_weight.dtype == torch.bfloat16
        and fc2_weight.is_cuda
    )
    if not supported:
        return xpu_chunked.wrapper(
            hidden_states,
            routing_weights,
            selected_experts,
            fc1_1_weight,
            fc1_2_weight,
            fc2_weight,
            fc1_1_2_weight,
            num_experts=num_experts,
            swiglu_limit=swiglu_limit,
            activation=activation,
        )

    act_fn = resolve(activation)
    num_tokens, hidden_dim = hidden_states.shape
    top_k = selected_experts.shape[1]
    flat_experts = selected_experts.reshape(-1).to(torch.long)
    counts = torch.bincount(flat_experts, minlength=num_experts)
    order = torch.argsort(flat_experts, stable=True)
    tokens_of_pair = order // top_k
    x_sorted = hidden_states.index_select(0, tokens_of_pair)
    gate_up_out = _XteGroupedLinearFn.apply(x_sorted, gate_up_proj, counts)
    gate, up = gate_up_out.chunk(2, dim=-1)
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    act = act_fn(gate) * up
    down_out = _XteGroupedLinearFn.apply(act, fc2_weight, counts)

    weights_sorted = routing_weights.reshape(-1).index_select(0, order)
    scaled = (down_out.float() * weights_sorted.float().unsqueeze(-1)).to(hidden_states.dtype)
    out_flat = torch.empty((num_tokens * top_k, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device)
    out_flat.index_copy_(0, order, scaled)
    final = out_flat.view(num_tokens, top_k, hidden_dim).sum(dim=1, dtype=torch.float32)
    return final.to(hidden_states.dtype)

