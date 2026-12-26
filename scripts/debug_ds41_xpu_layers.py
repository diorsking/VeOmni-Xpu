"""Fast real-weight diagnostic for selected DeepSeek-V4.1-mini LLM layers.

Loads only the requested layers from the release checkpoint instead of the full
97GB model. Useful for isolating XPU compute/gradient issues in seconds.

Examples:
    # Each layer in its own one-layer model, real embed + lm_head CE loss.
    python scripts/debug_ds41_xpu_layers.py --mode per-layer --layers 0,2,12,31

    # The selected layers chained in one model.
    python scripts/debug_ds41_xpu_layers.py --mode combined --layers 0,1,2,3,12,13
"""
from __future__ import annotations

import argparse
import copy
import gc
import sys
import time

import torch
import torch.nn.functional as F

# Dependencies come from the active interpreter (VeOmni-xpu defaults to python312).
import transformers.modeling_outputs as mo

mo.MultimodalCausalLMOutputWithPast = getattr(mo, "MultimodalCausalLMOutputWithPast", mo.CausalLMOutputWithPast)
mo.MultimodalMoeCausalLMOutputWithPast = getattr(mo, "MultimodalMoeCausalLMOutputWithPast", mo.MoeCausalLMOutputWithPast)

from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modules import OMNI_MODEL_REGISTRY
from veomni.models.seed_omni.modules.module_configuration_base import OmniModuleConfig
from veomni.models.seed_omni.utils.hf_layout import resolve_omni_checkpoint_root
from veomni.models.seed_omni.utils.modules import load_omni_module

MODEL = "/opt/ml/input/data/models/ds-v4.1-mini-e128t4"
LLM = "deepseek_v41_llm"
TEXT_ENCODER = "deepseek_v41_text_encoder"


def parse_layers(spec: str) -> list[int]:
    layers = sorted({int(item) for item in spec.split(",") if item.strip()})
    if not layers:
        raise ValueError("--layers must list at least one layer id")
    return layers


def build_layer_config(base_config, selected_layers: list[int]):
    config = copy.deepcopy(base_config)
    ratios = list(base_config.compress_ratios)
    source_kv = set(base_config.kv_source_layer_ids)
    source_index = set(base_config.index_source_layer_ids)

    compress_ratios = [ratios[layer] for layer in selected_layers]
    kv_sources: list[int] = []
    index_sources: list[int] = []
    active_ratio = None
    active_index_ratio = None
    for new_idx, orig_idx in enumerate(selected_layers):
        ratio = ratios[orig_idx]
        if orig_idx in source_kv or (ratio > 0 and active_ratio != ratio):
            kv_sources.append(new_idx)
            active_ratio = ratio
        if orig_idx in source_index or (ratio > 0 and active_index_ratio != ratio):
            index_sources.append(new_idx)
            active_index_ratio = ratio

    candidate_orig = base_config.candidate_source_layer_id
    if candidate_orig in selected_layers:
        candidate = selected_layers.index(candidate_orig)
        if candidate not in kv_sources:
            kv_sources.append(candidate)
            kv_sources.sort()
    else:
        candidate = index_sources[0] if index_sources else 0

    config.num_hidden_layers = len(selected_layers)
    config.kept_layer_ids = selected_layers
    config.compress_ratios = compress_ratios
    config.kv_source_layer_ids = kv_sources
    config.index_source_layer_ids = sorted(set(index_sources))
    config.candidate_source_layer_id = candidate
    config.engram_layer_ids = []
    config.dspark_block_size = 0
    config.dspark_target_layer_ids = []
    config.num_nextn_predict_layers = 0
    config.emit_draft_hiddens = False
    config.weight_quantization = None
    config.ops_implementation = {
        "mhc_implementation": "eager",
        "moe_implementation": "eager",
        "rms_norm_implementation": "eager",
        "gated_mlp_implementation": "eager",
        "linear_implementation": "eager",
        "kv_round_implementation": "none",
        "dsa_indexer_implementation": "eager",
        "dsa_attention_implementation": "eager",
        "rotary_pos_emb_implementation": "eager",
    }
    config.validate_layer_schedule()
    return config


class Loader:
    def __init__(self, model_path: str, device: str, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.view = resolve_omni_checkpoint_root(model_path)
        self.omni_config = OmniConfig.from_pretrained(model_path)
        self.hf_source = self.omni_config._hf_source
        self.llm_config = self.omni_config._module_configs[LLM]
        self.text_config = copy.deepcopy(self.omni_config._module_configs[TEXT_ENCODER])
        self.text_config.dspark_block_size = 0

    def _path(self, name: str) -> str:
        return OmniModuleConfig.resolve_path(
            self.view, name, self.omni_config._module_entries[name].get("model_path")
        )

    def load_llm(self, selected_layers: list[int]):
        config = build_layer_config(self.llm_config, selected_layers)
        config.ops_implementation.update(getattr(self, "op_overrides", {}))
        cls = OMNI_MODEL_REGISTRY[config.model_type]()
        model = load_omni_module(
            cls, LLM, config, self._path(LLM), hf_source=self.hf_source,
            device_map=self.device, torch_dtype=self.dtype,
        )
        return model.train()

    def load_text_encoder(self):
        cls = OMNI_MODEL_REGISTRY[self.text_config.model_type]()
        model = load_omni_module(
            cls, TEXT_ENCODER, self.text_config, self._path(TEXT_ENCODER),
            hf_source=self.hf_source, device_map=self.device, torch_dtype=self.dtype,
        )
        return model.train()


def bad_grad_names(modules: list[torch.nn.Module]) -> list[str]:
    bad = []
    for index, module in enumerate(modules):
        for name, param in module.named_parameters():
            if param.grad is not None and not bool(torch.isfinite(param.grad).all()):
                bad.append(f"{index}:{name}")
    return bad


def run_case(loader: Loader, layers: list[int], args, text_encoder=None) -> tuple[bool, list[str]]:
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats(args.device)
    started = time.time()
    model = loader.load_llm(layers)
    ids = torch.randint(0, loader.llm_config.vocab_size, (1, args.seq_len), device=args.device)
    positions = torch.arange(args.seq_len, device=args.device).unsqueeze(0)
    modules = [model]
    if args.loss == "ce":
        if text_encoder is None:
            text_encoder = loader.load_text_encoder()
        modules.append(text_encoder)
        inputs_embeds = text_encoder.embed_tokens(ids)
    else:
        inputs_embeds = torch.randn(
            1, args.seq_len, loader.llm_config.hidden_size, device=args.device, dtype=args.dtype
        )

    output = model(inputs_embeds=inputs_embeds, position_ids=positions)
    hidden = output["hidden_states"]
    if args.loss == "ce":
        logits = text_encoder.lm_head(hidden).float()
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), ids.view(-1))
    else:
        loss = hidden.float().pow(2).mean()
    loss.backward()

    bad = bad_grad_names(modules)
    hidden_ok = bool(torch.isfinite(hidden).all())
    loss_ok = bool(torch.isfinite(loss).all())
    elapsed = time.time() - started
    peak_gb = torch.cuda.max_memory_allocated(args.device) / 1e9
    print(
        f"layers={layers} loss={loss.item():.6f} finite_hidden={hidden_ok} finite_loss={loss_ok} "
        f"bad_grads={len(bad)} elapsed={elapsed:.1f}s peak_gpu_gb={peak_gb:.2f}",
        flush=True,
    )
    if bad:
        print("  bad_grad_names:", bad[:20], flush=True)

    del model, output, hidden, loss
    gc.collect()
    torch.cuda.empty_cache()
    return hidden_ok and loss_ok and not bad, bad


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--layers", default="0,2,12,31")
    parser.add_argument("--mode", choices=("per-layer", "combined"), default="per-layer")
    parser.add_argument("--loss", choices=("ce", "norm"), default="ce")
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    layers = parse_layers(args.layers)
    loader = Loader(args.model, args.device, torch.bfloat16)
    text_encoder = loader.load_text_encoder() if args.loss == "ce" else None

    cases = [[layer] for layer in layers] if args.mode == "per-layer" else [layers]
    all_ok = True
    for case in cases:
        ok, _ = run_case(loader, case, args, text_encoder)
        all_ok = all_ok and ok

    print("LAYER DIAGNOSTIC", "PASSED" if all_ok else "FAILED", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
