"""Per-layer forward/backward benchmark for DeepSeek-V4.1 on XPU.

Usage:
    python tools/xpu/bench_layer.py --model <ckpt> --layer 23 --seq-len 4096 [--profile]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def _load_helper():
    path = os.path.join(ROOT, "scripts", "debug_ds41_xpu_layers.py")
    spec = importlib.util.spec_from_file_location("dbg_layers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/opt/ml/input/data/models/ds-v4.1-mini-e8d16-20261225")
    ap.add_argument("--layer", type=int, default=23)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--moe-impl", default=None, help="override moe_implementation (eager|xpu)")
    ap.add_argument("--dsa-attn-impl", default=None, help="override dsa_attention_implementation (eager|xpu)")
    ap.add_argument("--dsa-indexer-impl", default=None, help="override dsa_indexer_implementation (eager|xpu)")
    ap.add_argument("--mhc-impl", default=None, help="override mhc_implementation (eager|xpu)")
    ap.add_argument("--rmsnorm-impl", default=None, help="override rms_norm_implementation (eager|xte)")
    args = ap.parse_args()

    dbg = _load_helper()
    loader = dbg.Loader(args.model, args.device, torch.bfloat16)
    if args.moe_impl or args.dsa_attn_impl or args.dsa_indexer_impl or args.mhc_impl or args.rmsnorm_impl:
        loader.op_overrides = {}
        if args.moe_impl:
            loader.op_overrides["moe_implementation"] = args.moe_impl
        if args.dsa_attn_impl:
            loader.op_overrides["dsa_attention_implementation"] = args.dsa_attn_impl
        if args.dsa_indexer_impl:
            loader.op_overrides["dsa_indexer_implementation"] = args.dsa_indexer_impl
        if args.mhc_impl:
            loader.op_overrides["mhc_implementation"] = args.mhc_impl
        if args.rmsnorm_impl:
            loader.op_overrides["rms_norm_implementation"] = args.rmsnorm_impl
    t0 = time.time()
    model = loader.load_llm([args.layer])
    print(f"loaded layer {args.layer} in {time.time()-t0:.1f}s", flush=True)
    model.train()

    S = args.seq_len
    hidden = torch.randn(1, S, loader.llm_config.hidden_size, device=args.device, dtype=torch.bfloat16)
    pos = torch.arange(S, device=args.device).unsqueeze(0)

    def step(profile=False):
        model.zero_grad(set_to_none=True)
        x = hidden.clone().requires_grad_(True)
        if profile:
            from torch.profiler import profile, ProfilerActivity
            prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            prof.start()
        out = model(inputs_embeds=x, position_ids=pos)
        h = out["hidden_states"] if isinstance(out, dict) else out[0]
        loss = h.float().pow(2).mean()
        loss.backward()
        if profile:
            prof.stop()
            print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=35), flush=True)
        return loss

    layer_mod = model
    for cand in ("model", "layers"):
        if hasattr(layer_mod, cand):
            layer_mod = getattr(layer_mod, cand)
    dec = None
    for m in model.modules():
        if m.__class__.__name__ == "DeepseekV41DecoderLayer":
            dec = m
            break
    if dec is not None:
        print("decoder layer children:", [n for n, _ in dec.named_children()], flush=True)

    # per-child module timings (forward only; calls are synchronous on this stack)
    child_times = {}
    if dec is not None:
        for name, child in dec.named_children():
            def _pre(mod, inp, _name=name):
                mod._t0 = time.perf_counter()
            def _post(mod, inp, out, _name=name):
                child_times[_name] = child_times.get(_name, 0.0) + (time.perf_counter() - getattr(mod, "_t0", time.perf_counter()))
            child.register_forward_pre_hook(_pre)
            child.register_forward_hook(_post)

    child_bwd = {}
    if dec is not None:
        for name, child in dec.named_children():
            def _bpre(mod, grad_out, _name=name):
                mod._bt0 = time.perf_counter()
            def _bpost(mod, grad_in, grad_out, _name=name):
                child_bwd[_name] = child_bwd.get(_name, 0.0) + (time.perf_counter() - getattr(mod, "_bt0", time.perf_counter()))
            child.register_full_backward_pre_hook(_bpre)
            child.register_full_backward_hook(_bpost)

    # warmup
    step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(args.device)
    if child_times:
        print("child fwd times (warmup): " + ", ".join(f"{k}={v:.3f}s" for k, v in child_times.items()), flush=True)
        child_times.clear()
    # timings per iteration
    iter_children = []
    fwd, bwd, total = [], [], []
    for i in range(args.iters):
        model.zero_grad(set_to_none=True)
        x = hidden.clone().requires_grad_(True)
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        out = model(inputs_embeds=x, position_ids=pos)
        h = out["hidden_states"] if isinstance(out, dict) else out[0]
        loss = h.float().pow(2).mean()
        torch.cuda.synchronize()
        t_mid = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        f = t_mid - t_start
        b = t_end - t_mid
        fwd.append(f); bwd.append(b); total.append(f + b)
        print(f"iter {i}: fwd={f:.2f}s bwd={b:.2f}s total={f+b:.2f}s loss={loss.item():.4f}", flush=True)
        if child_times:
            print("  child fwd: " + ", ".join(f"{k}={v:.3f}s" for k, v in sorted(child_times.items())), flush=True)
            child_times.clear()
        if child_bwd:
            print("  child bwd: " + ", ".join(f"{k}={v:.3f}s" for k, v in sorted(child_bwd.items())), flush=True)
            child_bwd.clear()

    print(f"MEAN fwd={sum(fwd)/len(fwd):.2f}s bwd={sum(bwd)/len(bwd):.2f}s total={sum(total)/len(total):.2f}s", flush=True)
    peak = torch.cuda.max_memory_allocated(args.device) / 1e9
    print(f"peak_gpu_gb={peak:.2f}", flush=True)
    if args.profile:
        print("=== profile ===", flush=True)
        step(profile=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
