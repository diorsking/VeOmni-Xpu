# VeOmni-xpu 快速上手清单（一页版）

适用：昆仑芯 P800（torch_xmlir，PyTorch 2.9，XPU 通过 CUDA 兼容 API 暴露）；已验证 DeepSeek-V4.1-Mini（e8d16），2 节点 × 8 XPU。完整说明见 [README.md](README.md)。

## 1. 环境准备（每个节点）

- Python 环境：`/root/miniconda/envs/python312_torch29_cuda`（Python 3.12 + torch 2.9.0+cu129 + torch_xmlir + 自带 `xcudart/lib`；节点本地盘，多节点需各自具备）。
- 必需 XPU 原生包：`flash_mla`（`BACKEND=='xpu'`）、`cudnn.deepseek_sparse_attention.xpu`、XPU 版 `transformer_engine`/`transformer_engine_torch`、`okeanos_dl`；版本参考 `docs/xpu/requirements-xpu.txt`。
- 模型模板目录（V4.1 encoding）加入 `PYTHONPATH`；模型路径与数据 YAML 改为本环境路径。

```bash
export PYTHONPATH=/opt/ml/input/data/VeOmni-xpu:/opt/ml/input/data/models/ds-v4.1-mini-e128t4/encoding
export VEOMNI_XPU_COMPAT=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

**自检（必须通过）：**
```bash
/root/miniconda/envs/python312_torch29_cuda/bin/python - <<'PY'
import torch, transformer_engine.pytorch  # noqa: F401
import transformer_engine_torch as tex; from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy
import flash_mla; from flash_mla.xpu import _ensure_loaded as f_ensure; f_ensure()
from cudnn._xpu_native import native; native()
import okeanos_dl; from okeanos_dl.megatron import mhc as o; okeanos_dl._native.load()
print(torch.cuda.is_available(), torch.cuda.device_count(), flash_mla.BACKEND,
      o._custom_ops_available('mhc_sinkhorn_forward', 'mhc_proj_rms_compute_h_forward'))
PY
```
期望：`True 8 xpu True`。

## 2. 选配置

| 配置目录（`configs/seed_omni/DeepSeek/`） | 序列 | 拓扑 | GBS |
|---|---|---|---|
| `deepseek_v41_mini_e8d16_bf16_xpu/` | 16k | CP4/dp4 | 16 |
| `deepseek_v41_mini_e8d16_bf16_xpu_32k/` | 32k | CP8/dp2 | 8 |

新模型/新数据：复制最接近的目录，改 `base.yaml` 的 `model_path` / `train_path` / `output_dir` / `max_seq_len` / `global_batch_size` / `cp_size`，以及 `modules_train.yaml` 的路径与 `cp_size`。
- 保留算子选择：`moe_implementation: xpu_te`、`mhc_implementation: xpu`、`dsa_attention_implementation: xpu`、`dsa_indexer_implementation: xpu`、`rms_norm_implementation: xte`、`cross_entropy_loss_implementation: xte`。
- 拓扑规则：所有模块 `cp_size * ulysses_size` 必须相同；32k 下 vision 也要 `ulysses_size: 8`。

## 3. 启动训练

```bash
# 16k
MODEL_PATH=/tmp/ds41_model MAX_STEPS=5 MAX_EPOCHS=1 SAVE_STEPS=1000 \
VEOMNI_XPU_PROFILE=1 DS41_LOGDIR=/path/logs DS41_OUT=/path/out \
python3 /opt/ml/input/data/ds41_train/launch_ds41_e8d16.py

# 32k（独立 32k 配置目录）
DS41_CONFIG=configs/seed_omni/DeepSeek/deepseek_v41_mini_e8d16_bf16_xpu_32k/base.yaml \
MODEL_PATH=/tmp/ds41_model MAX_STEPS=5 MAX_EPOCHS=1 SAVE_STEPS=1000 \
VEOMNI_XPU_PROFILE=1 DS41_LOGDIR=/path/logs32k DS41_OUT=/path/out32k \
python3 /opt/ml/input/data/ds41_train/launch_ds41_e8d16.py
```
- 通用入口：`tasks/omni/train_xpu.py <config>/base.yaml`（`torchrun --nnodes=2 --nproc-per-node=8`）。
- 常用环境变量：`DS41_CONFIG`、`MAX_STEPS`、`MAX_EPOCHS`、`MAX_SEQ_LEN`、`MODEL_PATH`、`SAVE_STEPS`、`DS41_LOGDIR`、`DS41_OUT`、`VEOMNI_XPU_PROFILE`。

## 4. 验证

```bash
# 单层 bench/profiler
python tools/xpu/bench_layer.py --model /tmp/ds41_model --layer 23 --seq-len 4096 --iters 4 \
  --moe-impl xpu_te --mhc-impl xpu --dsa-attn-impl xpu --dsa-indexer-impl xpu --rmsnorm-impl xte --profile
# 相关单测
PYTHONPATH=$PWD python -m pytest -q tests/ops/base/test_builtin_entries.py \
  tests/ops/base/test_op_config_names.py tests/ops/base/test_op_documentation.py::test_owned_op_modules_and_callables_have_docstrings \
  tests/seed_omni/modules/deepseek_v41/test_deepseek_v41_modules.py
```
- 训练回归看：两节点 `node*.exit=0`、日志无 `non-finite`；修复后 32k 50 步 step_time≈22.0 s、MFU≈3.94%、loss 0.15–1.36、grad_norm 0.81–26.18。
- checkpoint 验证：`MAX_STEPS=50 SAVE_STEPS=25` 保存 step25/50；用 `LOAD_PATH=<output>/checkpoints/global_step_25` 重启到 50，step26–50 loss/grad 应与不中断运行逐项一致（已验证 max |Δ|=0.0）。旧版（修复前）checkpoint 请勿用于恢复。
- 效果评估：`DS41_ENTRY=tasks/omni/eval_omni_loss.py DATA_TRAIN_PATH=<val.yaml> EVAL_NUM_STEPS=16 EVAL_LOAD_PATH=<step50_dir> EVAL_OUT=<json>` 一次完成基座与训练后模型的 held-out loss/ppl/accuracy 对比（评估保持 train 模式，避免 fp8 kv_round 路径）。

## 5. 常见问题速查

| 问题 | 处理 |
|---|---|
| `mismatched module topologies` | 各模块 `cp_size * ulysses_size` 不一致，统一（vision 也要对齐） |
| `XFA ... backward GEMM must be auto/float/tfloat32/xbfloat16` | 已在 DSA xpu 行内部处理 `XFA_GEMM_TYPE=float16`，无需改环境 |
| `Proteus ... storage was reallocated` | 不要直接传 Parameter 给 TE pinned 路径；当前 MoE 行已固定 `rhs_is_parameter=False` |
| `Unpack ... already unpacked once` | 不要直接用 TE `XteGroupedLinearFunction`；当前 xpu_te 使用本地 `_XteGroupedLinearFn` |
| Triton `CUDA_ERROR_NOT_SUPPORTED` | P800 不支持 Triton，用 TE/okeanos/xcudnn/xflashmla 原生算子 |
| 32k OOM | 用 32k 配置目录（CP8/dp2/GBS8），不要用 16k CP4 直接跑 32k |
| 训练卡住/显存异常 | 清理各节点残余 `python312` 进程，确认 `BKCL_TIMEOUT` 与 RDMA NIC 配置 |
| 模型加载慢 | 预拷到节点本地 `/tmp/ds41_model`，用 `MODEL_PATH=/tmp/ds41_model` |
| 恢复后 loss 突然飙升 / 优化器状态异常 | 确认已包含 `xpu_module_clip_grad_norm` 的 DDP+SP 梯度同步修复；不要使用修复前旧 checkpoint |
| 评估报 `float8_e4m3fn` copy not implemented | 评估脚本保持 train 模式（`kv_round: none`），不要对 32k 配置直接 `.eval()` |

## 6. 非 P800 / NVIDIA 环境

不要设置 `VEOMNI_XPU_COMPAT=1`，不要选 `xpu`/`xpu_te`/`xte` 实现；改用上游行（`moe: fused_triton/eager`、`mhc: tilelang/eager`、`dsa: tilelang/triton/eager`、`rms_norm: liger_kernel/eager`、CE: `liger_kernel/chunk_loss/eager`），模型/数据/32k 配置结构可复用。

## 7. 关键文件

- 运行时补丁：`veomni/xpu/runtime.py`；TE CE：`veomni/xpu/te_loss.py`
- XPU 算子：`veomni/ops/kernels/{dsa,mhc,moe_experts,rms_norm,loss}/.../xpu*.py` / `xte.py`
- 单层 bench：`tools/xpu/bench_layer.py`；完整适配记录：`docs/xpu/README.md`；依赖：`docs/xpu/requirements-xpu.txt`