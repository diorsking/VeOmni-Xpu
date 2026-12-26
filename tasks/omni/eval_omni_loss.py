"""Evaluate token-level loss, perplexity, and next-token accuracy of an Omni model.

Runs the standard Omni training DAG in forward-only mode over a validation
stream configured by data.train_path and builds the batch/pipeline exactly
like OmniTrainer. Model weights are loaded from model.model_path, or restored
from a DCP step directory when --train.checkpoint.load_path is set.

Environment:
    EVAL_NUM_STEPS: number of validation steps (global batches) per phase.
    EVAL_OUT: optional path for a JSON result file (written by rank 0).
    EVAL_LOAD_PATH: when set, evaluate the base model first, then load this DCP
        step directory and evaluate the trained model on the same batches.
    DS41_ACC_LOG_DIR: base directory for next-token accuracy side-channel files.

Usage:
    python -m torch.distributed.run --nnodes=... tasks/omni/eval_omni_loss.py \\
        <config.yaml> --data.train_path <val.yaml> [train overrides...]
"""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

os.environ.setdefault("VEOMNI_XPU_COMPAT", "1")

import veomni  # noqa: F401,E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from veomni.arguments.omni_arguments_types import OmniArguments  # noqa: E402
from veomni.arguments.omni_parser import parse_omni_args  # noqa: E402
from veomni.ops.batch_invariant import set_batch_invariant_mode  # noqa: E402
from veomni.trainer.base import VeOmniIter  # noqa: E402
from veomni.trainer.omni import OmniTrainer  # noqa: E402
from veomni.utils.loss_utils import OmniLossAccumulator  # noqa: E402


def _rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def _read_accuracy(acc_dir: str | None) -> dict[str, int]:
    """Sum next-token correct/valid counters written by every rank."""
    totals = {"correct": 0, "valid": 0}
    if not acc_dir or not os.path.isdir(acc_dir):
        return totals
    for path in sorted(Path(acc_dir).glob("acc_rank*.jsonl")):
        try:
            lines = path.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            totals["correct"] += int(record.get("correct", 0))
            totals["valid"] += int(record.get("valid", 0))
    return totals


def _reset_data(trainer: OmniTrainer) -> None:
    """Rebuild the validation dataset/dataloader so the next phase sees the same order."""
    old_loader = getattr(trainer, "train_dataloader", None)
    trainer.train_dataloader = None
    if old_loader is not None:
        del old_loader
    gc.collect()
    trainer._build_dataset()
    trainer._build_dataloader()


def _evaluate_phase(
    trainer: OmniTrainer,
    args: OmniArguments,
    phase_name: str,
    num_steps: int,
    acc_dir: str | None,
) -> dict[str, Any]:
    """Run one forward-only evaluation pass and return its summary."""
    if hasattr(trainer.train_dataloader, "set_epoch"):
        trainer.train_dataloader.set_epoch(0)
    data_iter = VeOmniIter(
        trainer.train_dataloader,
        use_background_prefetcher=args.data.dataloader.use_background_prefetcher,
    )
    loss_reduction = getattr(args.train, "loss_reduction", "sample_mean")
    per_key_num: dict[str, float] = {}
    per_key_den: dict[str, float] = {}
    step_rows: list[dict[str, Any]] = []
    total_samples = 0
    executed = 0
    for _ in range(num_steps):
        try:
            micro_batches = next(data_iter)
        except StopIteration:
            break
        micro_batches = list(micro_batches)
        num_micro_steps = len(micro_batches)
        accumulator = OmniLossAccumulator(loss_reduction=loss_reduction, num_micro_steps=num_micro_steps)
        step_samples = 0
        step_tokens: dict[str, float] = {}
        with torch.no_grad(), set_batch_invariant_mode(args.train.enable_batch_invariant_mode):
            for micro_step, micro_batch in enumerate(micro_batches):
                step_samples += len(micro_batch.get("conversation_list", []))
                trainer.model_reshard(micro_step, num_micro_steps)
                micro_batch = trainer.preforward(micro_batch)
                result = trainer.model.forward(micro_batch)
                loss = result["loss"]
                loss_dict = result.get("losses") or {"foundation_loss": loss}
                loss_tokens = result.get("loss_tokens") or {}
                token_counts: dict[str, torch.Tensor] = {}
                for key in loss_dict:
                    value = loss_tokens.get(key)
                    if value is None:
                        value = next(iter(loss_tokens.values()), torch.tensor(1, device=loss.device))
                    token_counts[key] = value
                    step_tokens[key] = step_tokens.get(key, 0.0) + float(value.item())
                accumulator.update(loss, loss_dict, token_counts)
                del result, micro_batch
                micro_batches[micro_step] = None
        total_loss, total_loss_dict, _ = accumulator.finalize()
        for key, value in total_loss_dict.items():
            tokens = step_tokens.get(key, 1.0)
            per_key_num[key] = per_key_num.get(key, 0.0) + value * tokens
            per_key_den[key] = per_key_den.get(key, 0.0) + tokens
        step_rows.append(
            {
                "step": executed + 1,
                "samples": step_samples,
                "loss": total_loss,
                "losses": total_loss_dict,
                "tokens": step_tokens,
            }
        )
        total_samples += step_samples
        executed += 1
        print(
            f"EVAL_STEP phase={phase_name} step={executed} samples={step_samples} "
            f"loss={total_loss:.6f} "
            + " ".join(f"{k}={v:.6f}" for k, v in total_loss_dict.items()),
            flush=True,
        )
    per_key: dict[str, Any] = {}
    for key in sorted(per_key_num):
        denom = per_key_den.get(key, 0.0)
        mean = per_key_num[key] / denom if denom > 0 else 0.0
        per_key[key] = {
            "loss": mean,
            "perplexity": math.exp(mean) if mean < 100.0 else float("inf"),
            "tokens": denom,
        }
    summary: dict[str, Any] = {
        "steps": executed,
        "samples": total_samples,
        "loss_reduction": loss_reduction,
        "losses": per_key,
        "step_metrics": step_rows,
        "load_path": args.train.checkpoint.load_path,
        "train_path": args.data.train_path,
        "world_size": args.train.world_size,
    }
    overall_num = sum(v["loss"] * v["tokens"] for v in per_key.values())
    overall_den = sum(v["tokens"] for v in per_key.values())
    if overall_den > 0:
        overall = overall_num / overall_den
        summary["loss"] = overall
        summary["perplexity"] = math.exp(overall) if overall < 100.0 else float("inf")
        summary["tokens"] = overall_den
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    if _rank() == 0:
        accuracy = _read_accuracy(acc_dir)
        summary["next_token_accuracy"] = (
            accuracy["correct"] / accuracy["valid"] if accuracy["valid"] else None
        )
        summary["accuracy_counts"] = accuracy
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return summary


def main() -> None:
    args = parse_omni_args(OmniArguments, preload_path_fields=("model.model_config.modules",))
    num_steps = int(os.environ.get("EVAL_NUM_STEPS", "8"))
    out_path = os.environ.get("EVAL_OUT")
    trained_load_path = os.environ.get("EVAL_LOAD_PATH")

    trainer = OmniTrainer(args)
    trainer.LOG_SAMPLE = False
    base_acc_root = os.environ.get("DS41_ACC_LOG_DIR")

    phases: list[tuple[str, str | None]] = []
    if trained_load_path:
        phases.append(("base", None))
        phases.append(("trained", trained_load_path))
    else:
        if args.train.checkpoint.load_path:
            trainer.model.load()
        phases.append(("current", args.train.checkpoint.load_path))

    results: dict[str, Any] = {}
    for index, (phase_name, load_path) in enumerate(phases):
        if index > 0:
            _reset_data(trainer)
        if load_path and load_path != args.train.checkpoint.load_path:
            args.train.checkpoint.load_path = load_path
            trainer.model.load()
        trainer.model.model.train()
        phase_acc_dir = None
        if base_acc_root:
            phase_acc_dir = os.path.join(base_acc_root, phase_name)
            if _rank() == 0:
                shutil.rmtree(phase_acc_dir, ignore_errors=True)
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
            os.environ["DS41_ACC_LOG_DIR"] = phase_acc_dir
        results[phase_name] = _evaluate_phase(trainer, args, phase_name, num_steps, phase_acc_dir)

    summary = {
        "phases": results,
        "train_path": args.data.train_path,
        "world_size": args.train.world_size,
    }
    if _rank() == 0:
        text = json.dumps(summary, indent=2, ensure_ascii=False)
        print("EVAL_RESULT " + json.dumps(summary, ensure_ascii=False), flush=True)
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(text + chr(10))
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


if __name__ == "__main__":
    main()
