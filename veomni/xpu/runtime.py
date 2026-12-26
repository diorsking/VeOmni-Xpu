"""Kunlun P800 (torch_xmlir) runtime compatibility layer for VeOmni-xpu.

Activated either explicitly via :func:`apply_xpu_patches` or by setting
``VEOMNI_XPU_COMPAT=1`` before importing :mod:`veomni`.

The layer collects the workarounds that are required on the torch_xmlir XPU
stack (PyTorch 2.9 + torch_xmlir, XPU presented through the CUDA API):

* longer default distributed process-group timeout (weight broadcast on CFS
  can exceed the stock 10 minutes);
* native-autograd CE fallback: the torch.func fused CE path raises
  "Cannot access data pointer of Tensor that doesn't have storage" and the
  XMLIR cross_entropy kernel intermittently raises INVALID PARAMETER, so the
  loss is computed as log_softmax + gather + masked mean in float32;
* explicit L2 gradient-norm clipping: FSDP2's stock clipper returns NaN on
  this stack even when every local grad is finite;
* optional DEBUG_GRAD / DEBUG_PARAM diagnostics.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

_APPLIED = False


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


def _log_next_token_accuracy(logits, target, valid):
    """Side-channel next-token accuracy consumed by the training monitor."""
    log_dir = os.environ.get("DS41_ACC_LOG_DIR")
    if not log_dir:
        return
    try:
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return
        with torch.no_grad():
            correct = int(((logits.argmax(dim=-1) == target) & valid).sum().item())
        os.makedirs(log_dir, exist_ok=True)
        rank = os.environ.get("RANK", "0")
        with open(os.path.join(log_dir, f"acc_rank{rank}.jsonl"), "a") as f:
            f.write(json.dumps({"ts": time.time(), "correct": correct, "valid": n_valid}) + "\n")
    except Exception:
        pass


def _patch_process_group_timeout():
    original = torch.distributed.init_process_group
    if getattr(original, "_veomni_xpu_patched", False):
        return

    def init_process_group_long_timeout(*args, **kwargs):
        kwargs.setdefault("timeout", datetime.timedelta(minutes=60))
        return original(*args, **kwargs)

    init_process_group_long_timeout._veomni_xpu_patched = True
    torch.distributed.init_process_group = init_process_group_long_timeout


def _patch_transformers_outputs():
    """Alias newer multimodal output classes that transformers 5.20 lacks."""
    import transformers.modeling_outputs as mo

    for name, base in (
        ("MultimodalCausalLMOutputWithPast", "CausalLMOutputWithPast"),
        ("MultimodalMoeCausalLMOutputWithPast", "MoeCausalLMOutputWithPast"),
    ):
        if not hasattr(mo, name):
            setattr(mo, name, getattr(mo, base))


def _patch_cross_entropy():
    import veomni.models.loss_utils as loss_utils
    from veomni.models.loss_utils import cross_entropy_loss as ce

    original_ce = ce.ForCausalLMLoss
    if getattr(original_ce, "_veomni_xpu_patched", False):
        return

    def native_autograd_ce(
        logits=None,
        labels=None,
        vocab_size=None,
        num_items_in_batch=None,
        ignore_index=-100,
        shift_labels=None,
        *,
        op=None,
        loss_reduction_group=None,
        **kwargs,
    ):
        del vocab_size
        op_impl = getattr(op, "impl", None)
        del op
        hidden_states = kwargs.pop("hidden_states", None)
        weights = kwargs.pop("weights", None)
        special = (
            kwargs.get("return_log_probs", False)
            or kwargs.get("teacher_topk_ids") is not None
            or kwargs.get("logits_bias") is not None
            or kwargs.get("logits_bias_weight") is not None
        )
        if special:
            return original_ce(
                logits,
                labels,
                num_items_in_batch=num_items_in_batch,
                ignore_index=ignore_index,
                shift_labels=shift_labels,
                loss_reduction_group=loss_reduction_group,
                hidden_states=hidden_states,
                weights=weights,
                **kwargs,
            )
        if hidden_states is None and logits is None:
            raise ValueError("hidden_states or logits must be provided.")
        sp_enabled = ce.get_parallel_state().sp_enabled
        target = ce._select_causal_target(labels, shift_labels, ignore_index=ignore_index, sp_enabled=sp_enabled)
        if hidden_states is not None:
            hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        if logits is not None:
            logits = logits.view(-1, logits.size(-1))
        device = logits.device if logits is not None else hidden_states.device
        target = target.view(-1).to(device)
        hidden, weight, out_logits = ce._select_hidden_weight(logits, hidden_states, weights)
        if op_impl == "xte" and hidden_states is not None and weights is not None:
            from .te_loss import te_parallel_cross_entropy

            parallel_cross_entropy = te_parallel_cross_entropy()
            if (
                parallel_cross_entropy is not None
                and weight.numel() > 0
                and hidden.is_cuda
                and weight.is_cuda
                and hidden.ndim == 2
                and weight.ndim == 2
                and target.ndim == 1
                and target.numel() == hidden.shape[0]
                and hidden.shape[1] == weight.shape[1]
                and hidden.dtype == weight.dtype
                and hidden.dtype in (torch.bfloat16, torch.float16)
                and hidden.numel() > 0
            ):
                logits_bf16 = F.linear(hidden, weight)
                target_long = target.to(torch.long) if target.dtype != torch.int64 else target
                token_loss = parallel_cross_entropy(
                    logits_bf16.unsqueeze(0),
                    target_long.unsqueeze(0),
                    label_smoothing=0.0,
                    reduce_loss=False,
                    ignore_idx=ignore_index,
                ).reshape(-1)
                valid = target_long != ignore_index
                loss_sum = (token_loss * valid).sum()
                if num_items_in_batch is not None:
                    if isinstance(num_items_in_batch, torch.Tensor):
                        denominator = num_items_in_batch.to(dtype=loss_sum.dtype, device=loss_sum.device)
                        denominator = torch.where(denominator == 0, torch.ones_like(denominator), denominator)
                    else:
                        denominator = 1 if num_items_in_batch == 0 else num_items_in_batch
                    loss = loss_sum / denominator
                else:
                    loss = loss_sum / valid.sum().clamp(min=1)
                _log_next_token_accuracy(logits_bf16, target_long, valid)
                loss = ce._maybe_reduce_loss(
                    loss,
                    target_long,
                    ignore_index=ignore_index,
                    sp_enabled=sp_enabled,
                    loss_reduction_group=loss_reduction_group,
                )
                return loss, out_logits, None
        calc_logits = F.linear(hidden, weight).float() if weight.numel() else out_logits
        calc_logits = calc_logits.contiguous()
        target = target.contiguous()
        valid = target != ignore_index
        safe_target = target.clamp(min=0)
        log_probs = F.log_softmax(calc_logits, dim=-1)
        token_nll = -log_probs.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
        loss = (token_nll * valid).sum() / valid.sum().clamp(min=1)
        _log_next_token_accuracy(calc_logits, target, valid)
        if num_items_in_batch is not None:
            loss = loss * (target != ignore_index).sum() / num_items_in_batch
        loss = ce._maybe_reduce_loss(
            loss,
            target,
            ignore_index=ignore_index,
            sp_enabled=sp_enabled,
            loss_reduction_group=loss_reduction_group,
        )
        return loss, out_logits, None

    native_autograd_ce._veomni_xpu_patched = True
    native_autograd_ce._veomni_original = original_ce
    ce.ForCausalLMLoss = native_autograd_ce
    loss_utils.ForCausalLMLoss = native_autograd_ce


def _patch_grad_clip():
    from veomni.distributed import clip_grad_norm as clip_norm_module

    if getattr(clip_norm_module.veomni_omni_module_clip_grad_norm, "_veomni_xpu_patched", False):
        return

    def xpu_module_clip_grad_norm(model, max_norm, norm_type=2.0):
        parallel_state = clip_norm_module.get_parallel_state()
        # DDP only all-reduces over ``dp_group``; with sequence parallelism a
        # DDP module's gradients are per-SP-slice and still need averaging over
        # ``fsdp_group`` (dp_sp) before the optimizer sees them, exactly as the
        # stock ``veomni_omni_module_clip_grad_norm`` does up front. Skipping it
        # lets each SP rank's replica of the module drift apart, which breaks
        # checkpoint save/resume of replicated optimizer state.
        if parallel_state.dp_mode == "ddp" and parallel_state.sp_size > 1:
            clip_norm_module._allreduce_ddp_sp_grads(model, parallel_state)
        elif getattr(parallel_state, "extra_parallel_only", False):
            clip_norm_module._average_extra_parallel_only_replicated_grads(model)

        bad = []
        dt_total = None
        dense_total = None
        is_inf = math.isinf(float(norm_type))
        for name, param in model.named_parameters():
            grad = param.grad
            if grad is None:
                continue
            local = grad.to_local() if hasattr(grad, "to_local") else grad
            if _env_flag("DEBUG_GRAD") and not bool(torch.isfinite(local).all()):
                bad.append(name)
            if local.numel() == 0:
                value = torch.zeros((), device=local.device)
            elif is_inf:
                value = local.float().abs().max()
            else:
                value = local.float().abs().pow(norm_type).sum()
            if hasattr(grad, "to_local"):
                dt_total = value if dt_total is None else dt_total + value
            else:
                dense_total = value if dense_total is None else dense_total + value
        if _env_flag("DEBUG_GRAD"):
            print(
                f"DEBUG_CLIP rank={os.environ.get('RANK')} module={getattr(model, '_module_name', '?')} "
                f"bad_count={len(bad)} bad={bad[:20]}",
                flush=True,
            )
        total = None
        if dt_total is not None:
            group = parallel_state.fsdp_group
            if parallel_state.dp_mode == "fsdp2" and group is not None and dist.get_world_size(group) > 1:
                dist.all_reduce(dt_total, op=dist.ReduceOp.SUM, group=group)
            total = dt_total
        if dense_total is not None:
            total = dense_total if total is None else total + dense_total
        if total is None:
            return 0.0
        if is_inf:
            total = total
        else:
            total = total.pow(1.0 / float(norm_type))
        if max_norm and bool(torch.isfinite(total).item()) and total > max_norm:
            coeff = max_norm / (total + 1e-6)
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(coeff)
        return total.item()

    xpu_module_clip_grad_norm._veomni_xpu_patched = True
    clip_norm_module.veomni_omni_module_clip_grad_norm = xpu_module_clip_grad_norm
    try:
        from veomni.models.seed_omni import omni_module_runtime

        if hasattr(omni_module_runtime, "veomni_omni_module_clip_grad_norm"):
            omni_module_runtime.veomni_omni_module_clip_grad_norm = xpu_module_clip_grad_norm
    except Exception:
        pass


def _install_debug_hooks():
    if not (_env_flag("DEBUG_PARAM") or _env_flag("DEBUG_GRAD")):
        return
    from veomni.trainer.omni.omni_trainer import OmniTrainer

    if _env_flag("DEBUG_PARAM") and not getattr(OmniTrainer.train, "_veomni_xpu_patched", False):
        original_train = OmniTrainer.train

        def _debug_train(self):
            root = getattr(self.model, "model", self.model)
            bad = []
            nonfinite_n = 0
            for name, param in root.named_parameters():
                local = param.to_local() if hasattr(param, "to_local") else param
                if not bool(torch.isfinite(local).all()):
                    bad.append(name)
                    nonfinite_n += int((~torch.isfinite(local)).sum().item())
            print(
                f"DEBUG_PARAM rank={os.environ.get('RANK')} bad_count={len(bad)} "
                f"nonfinite={nonfinite_n} bad={bad[:20]}",
                flush=True,
            )
            return original_train(self)

        _debug_train._veomni_xpu_patched = True
        OmniTrainer.train = _debug_train

    if _env_flag("DEBUG_GRAD") and not getattr(OmniTrainer.on_step_end, "_veomni_xpu_patched", False):
        original_on_step_end = OmniTrainer.on_step_end

        def _debug_on_step_end(self, loss, loss_dict, grad_norm):
            bad = []
            root = getattr(self.model, "model", self.model)
            for name, param in root.named_parameters():
                grad = param.grad
                if grad is None:
                    continue
                local = grad.to_local() if hasattr(grad, "to_local") else grad
                if not bool(torch.isfinite(local).all()):
                    bad.append(name)
                    if len(bad) >= 20:
                        break
            print(f"DEBUG_GRAD rank={os.environ.get('RANK')} bad_count={len(bad)} bad={bad}", flush=True)
            return original_on_step_end(self, loss, loss_dict, grad_norm)

        _debug_on_step_end._veomni_xpu_patched = True
        OmniTrainer.on_step_end = _debug_on_step_end


def _install_phase_profiler():
    """Optional per-step phase timings, enabled by VEOMNI_XPU_PROFILE=1."""
    if not _env_flag("VEOMNI_XPU_PROFILE"):
        return
    from veomni.models.seed_omni.omni_model_runtime import OmniModelRuntime
    from veomni.trainer.omni.omni_trainer import OmniTrainer

    if getattr(OmniTrainer.train_step, "_veomni_xpu_profiled", False):
        return

    stats = {"fwd": 0.0, "bwd": 0.0, "clip": 0.0, "micro": 0}

    def _sync():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

    original_fb = OmniTrainer.forward_backward_step

    def _profiled_fb(self, micro_batch, **kwargs):
        model_obj = self.model
        original_forward = model_obj.forward
        forward_time = [0.0]

        def timed_forward(mb):
            _sync()
            start = time.perf_counter()
            out = original_forward(mb)
            _sync()
            forward_time[0] += time.perf_counter() - start
            return out

        model_obj.forward = timed_forward
        try:
            _sync()
            start = time.perf_counter()
            result = original_fb(self, micro_batch, **kwargs)
            _sync()
            total = time.perf_counter() - start
        finally:
            model_obj.forward = original_forward
        stats["fwd"] += forward_time[0]
        stats["bwd"] += total - forward_time[0]
        stats["micro"] += 1
        return result

    _profiled_fb._veomni_xpu_profiled = True
    OmniTrainer.forward_backward_step = _profiled_fb

    original_clip = OmniModelRuntime.clip_grad_norm

    def _profiled_clip(self, *args, **kwargs):
        _sync()
        start = time.perf_counter()
        out = original_clip(self, *args, **kwargs)
        _sync()
        stats["clip"] += time.perf_counter() - start
        return out

    _profiled_clip._veomni_xpu_profiled = True
    OmniModelRuntime.clip_grad_norm = _profiled_clip

    original_step = OmniTrainer.train_step

    def _profiled_train_step(self, data_iterator):
        for key in stats:
            stats[key] = 0
        _sync()
        start = time.perf_counter()
        original_step(self, data_iterator)
        _sync()
        total = time.perf_counter() - start
        if _env_flag("VEOMNI_XPU_EMPTY_CACHE_STEP"):
            _sync()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        forward = stats["fwd"]
        backward = stats["bwd"]
        clip = stats["clip"]
        other = total - forward - backward - clip
        try:
            peak = torch.cuda.max_memory_allocated() / 1e9
            cur = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
        except Exception:
            peak = cur = reserved = float("nan")
        print(
            f"PROFILE_XPU step={self.state.global_step} total={total:.2f}s fwd={forward:.2f}s "
            f"bwd={backward:.2f}s clip={clip:.2f}s other={other:.2f}s micro={stats['micro']} "
            f"peak_gb={peak:.1f} cur_gb={cur:.1f} reserved_gb={reserved:.1f}",
            flush=True,
        )

    _profiled_train_step._veomni_xpu_profiled = True
    OmniTrainer.train_step = _profiled_train_step


def apply_xpu_patches():
    """Install all XPU compatibility patches (idempotent)."""
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True
    _patch_transformers_outputs()
    _patch_process_group_timeout()
    _patch_cross_entropy()
    _patch_grad_clip()
    _install_debug_hooks()
    _install_phase_profiler()
