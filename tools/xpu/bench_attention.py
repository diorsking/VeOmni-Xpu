"""Benchmark VeOmni attention backends (eager vs sdpa) on XPU.

Usage: python tools/xpu/bench_attention.py --backend eager --seq-len 16384 --q-heads 8 --kv-heads 1
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from veomni.ops.kernels.attention import lookup  # noqa: E402


class _DummyModule(torch.nn.Module):
    def __init__(self, num_key_value_groups: int):
        super().__init__()
        self.num_key_value_groups = num_key_value_groups
        self.is_causal = True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("eager", "sdpa"), required=True)
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--q-heads", type=int, default=8)
    ap.add_argument("--kv-heads", type=int, default=1)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--iters", type=int, default=1)
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    device = "cuda:0"
    torch.manual_seed(0)
    q = torch.randn(1, args.q_heads, args.seq_len, args.head_dim, device=device, dtype=dtype)
    k = torch.randn(1, args.kv_heads, args.seq_len, args.head_dim, device=device, dtype=dtype)
    v = torch.randn(1, args.kv_heads, args.seq_len, args.head_dim, device=device, dtype=dtype)
    module = _DummyModule(args.q_heads // args.kv_heads)
    fn = lookup(args.backend)
    torch.cuda.reset_peak_memory_stats(device)

    def run():
        for t in (q, k, v):
            t.grad = None
        qr, kr, vr = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True), v.detach().clone().requires_grad_(True)
        out, _ = fn(module, qr, kr, vr, None, is_causal=True, skip_ulysses=True)
        loss = out.float().pow(2).mean()
        loss.backward()
        return out.detach(), qr.grad, kr.grad, vr.grad

    run()  # warmup
    torch.cuda.synchronize()
    fwd_t, bwd_t = [], []
    out_ref = None
    tot_t = []
    for i in range(args.iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for t in (q, k, v):
            t.grad = None
        qr, kr, vr = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True), v.detach().clone().requires_grad_(True)
        out, _ = fn(module, qr, kr, vr, None, is_causal=True, skip_ulysses=True)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        loss = out.float().pow(2).mean()
        loss.backward()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        fwd_t.append(t1 - t0)
        bwd_t.append(t2 - t1)
        tot_t.append(t2 - t0)
        out_ref = out.detach()
        finite = bool(torch.isfinite(qr.grad).all() and torch.isfinite(kr.grad).all() and torch.isfinite(vr.grad).all())
    peak = torch.cuda.max_memory_allocated(device) / 1e9
    print(
        f"backend={args.backend} seq={args.seq_len} qh={args.q_heads} kvh={args.kv_heads} d={args.head_dim} "
        f"fwd={sum(fwd_t)/len(fwd_t):.2f}s bwd={sum(bwd_t)/len(bwd_t):.2f}s "
        f"total={sum(tot_t)/len(tot_t):.2f}s "
        f"finite_grad={finite} peak_gb={peak:.1f} out_absmax={out_ref.float().abs().max().item():.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
