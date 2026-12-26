# VeOmni-xpu

VeOmni-xpu 是在 VeOmni 基础上适配昆仑芯 P800（torch_xmlir / XPYTORCH，PyTorch 2.9 + CUDA 兼容层）的分支。目标：为所有 VeOmni 支持的模型（含各尺寸 DeepSeek-V4.1）提供**通用、可复用**的 XPU 训练支持，不做模型/规模专用脚本。

分支：`veomni-xpu`（仓库：`/opt/ml/input/data/VeOmni-xpu`）

> 在新环境部署/复用本框架，请看专门手册：[docs/xpu/REUSE.md](REUSE.md)（环境自检、配置选择、16k/32k 启动、回归检查与排错）。

## 默认环境（python312）

主环境固定为 `/root/miniconda/envs/python312_torch29_cuda`：

- Python 3.12.7；torch 2.9.0+cu129 + torch_xmlir（XPU 通过 CUDA 兼容 API 暴露，8 卡可见）
- 自带 `xcudart/lib`（libcudart/libxpucuda/libxpurt 等昆仑芯运行时 shim），无需借用其他 venv
- transformers 5.24.1（与 VeOmni 上游 pin 对齐）；tokenizers 0.23.3；torchdata 0.11.0
- VeOmni 通过 `PYTHONPATH=/opt/ml/input/data/VeOmni-xpu` 引入；`models/ds-v4.1-mini-e128t4/encoding` 提供 V4.1 chat template
- 注意：`/root/miniconda` 位于节点本地盘，多机环境下每个节点都要执行同样的 pip 安装（torchdata/transformers），或改用共享盘上的环境。
- 依赖版本清单见 `docs/xpu/requirements-xpu.txt`（仓库根目录无 requirements.txt，依赖仍以 `pyproject.toml` 为准）。

```bash
export PYTHONPATH=/opt/ml/input/data/VeOmni-xpu:/opt/ml/input/data/models/ds-v4.1-mini-e128t4/encoding
export VEOMNI_XPU_COMPAT=1
export TOKENIZERS_PARALLELISM=false
/root/miniconda/envs/python312_torch29_cuda/bin/python -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=8 --node-rank=<R> --rdzv_endpoint=<master>:29570 \
  tasks/omni/train_xpu.py <config.yaml> [train_omni overrides...]
```

- `tasks/omni/train_xpu.py` 是通用入口：设置 `VEOMNI_XPU_COMPAT=1` 后运行标准 `tasks/omni/train_omni.py`。
- 直接运行 `tasks/omni/train_omni.py` 并在导入前设置 `VEOMNI_XPU_COMPAT=1` 等价。
- 旧入口 `tasks/omni/train_ds41_mini_xpu.py` 仅保留为兼容别名。
- 启动脚本（DeepSeek-V4.1 示例）：`/opt/ml/input/data/ds41_train/ds41_e8d16_node.sh`、`/opt/ml/input/data/ds41_train/launch_ds41_e8d16.py`，默认使用 python312；支持环境变量 `MAX_STEPS` / `MAX_EPOCHS` / `MAX_SEQ_LEN` / `MODEL_PATH` / `SAVE_STEPS` / `VEOMNI_XPU_PROFILE` 等。

## XPU 适配内容

1. **运行时兼容层** `veomni/xpu/runtime.py`（随 `VEOMNI_XPU_COMPAT=1` 自动安装）
   - 进程组默认超时提升到 60 分钟（CFS 上权重广播可能超过默认 10 分钟）。
   - transformers 多模态输出类别别名（`MultimodalCausalLMOutputWithPast` 等）。
   - 原生 autograd CE 回退：避开 torch.func fused CE 的 storage 报错与 XMLIR cross_entropy 内核间歇性 `INVALID PARAMETER`；用 fp32 `log_softmax + gather + masked mean` 实现。
   - 显式 L2 梯度裁剪：替代 FSDP2 在 XPU 上返回 NaN 的自带 clipper。
   - 可选诊断（均需显式置 `1`）：`DEBUG_GRAD` / `DEBUG_PARAM` / `DS41_ACC_LOG_DIR`。
   - 分步耗时剖析 `VEOMNI_XPU_PROFILE=1`：每步打印 `PROFILE_XPU step=.. total=.. fwd=.. bwd=.. clip=.. other=.. micro=.. peak_gb=.. cur_gb=.. reserved_gb=..`。
   - `VEOMNI_XPU_EMPTY_CACHE_STEP=1`：每步结束调用 `torch.cuda.empty_cache()`。

2. **DeepSeek-V4.1 数值稳定性**
   - `veomni/models/seed_omni/modules/deepseek_v41/llm/modeling.py` 与 `veomni/models/transformers/deepseek_v4/modeling_deepseek_v4.py`：`sqrtsoftplus` 使用 `softplus(x.clamp_min(-80)).sqrt()`，避免 fp32 softplus 下溢为 0 后 sqrt 反向产生 NaN。
   - `veomni/ops/kernels/mhc/post/eager.py`：mHC post 混合改用显式 element-wise 流循环，避开 XPU 上 batched GEMM/transpose 反向路径的数值问题。

3. **XPU MoE 算子** `veomni/ops/kernels/moe_experts/standard/xpu.py`（`moe_implementation: xpu`）
   - 实测 V4.1 路由严重倾斜：16k 序列 / 128 专家时单一专家 `max_count` 约 1000–1700（均值约 128），并常有 1–5 个专家未命中。
   - 该行把活跃专家按 token 数排序分桶（行数预算 `VEOMNI_XPU_MOE_CHUNK_ROWS`，默认 32768；每桶最多 `VEOMNI_XPU_MOE_MAX_SLOTS`，默认 32），每桶做一次 padded bmm，并配自定义 autograd Function：反向逐桶重算小图并把权重梯度累加进一次性缓冲，避免 `slice/index_select` 反向为每桶生成全尺寸零梯度（那正是 P800 上 4.99 GiB OOM 的来源）。
   - 可选 `VEOMNI_XPU_MOE_STATS=1` 打印每层 `MOE_STATS tokens=.. max_count=.. chunks=..`。
   - 单层对照（S=4096，e8d16 layer 23，真实路由 `max_count=400`，8 桶）：eager `fwd 0.14 s + bwd 0.86 s` vs xpu `fwd 0.07 s + bwd 0.14 s`（约 4.8×）。

4. **XPU FlashMLA 稀疏注意力** `veomni/ops/kernels/dsa/attention/deepseek_v4/xpu.py`（`dsa_attention_implementation: xpu`）
   - 使用环境自带的 XPU FlashMLA/XFA 原生算子：前向 `flash_mla.flash_mla_sparse_fwd`（`torch.ops.xflashmla.sparse_forward`），反向 `cudnn.deepseek_sparse_attention.xpu.api.sparse_attention_backward_wrapper`（`torch.ops.xcudnn.hybrid_attention_backward`，返回 dq/dkv/d_sink），不再物化 eager 的 `fp32 [S, K, D]` gather 表。
   - 适用条件：调用方提供 `topk_idxs`（模型的主路径）、KV 为单头共享 MQA、`cmp_kv is None`、`D=512`、bf16、无 dropout/attention weights；其余情况自动回退 eager。
   - LSE 语义已对齐：FlashMLA 返回自然对数且不含 sink，这里转成含 sink 的 base-2 LSE，并处理无有效候选行（`lse=+inf`）以便后续开启 indexer loss。
   - 兼容运行时环境：`dist_test/xpu_env.sh` 默认导出 `XFA_GEMM_TYPE=float16`，反向 wrapper 只接受 `auto/float/tfloat32/xbfloat16`；实现内部将 bf16 别名映射为 `xbfloat16` 并只在调用期间设置 `XFA_BWD_GEMM_TYPE`。
   - 单层实测（`tools/xpu/bench_layer.py --layer 23 --seq-len 4096 --moe-impl xpu`，新增 `--dsa-attn-impl eager|xpu`）：
     - eager：fwd 0.07 s + bwd 0.14 s = 0.21 s，peak 28.67 GB
     - xpu：fwd 0.06 s + bwd 0.11 s = **0.17 s**，peak **11.51 GB**（总耗时约 −19%，峰值显存约 −60%）
     - 同权重同输入：loss 0.79049045 vs 0.79049110，attention 输出最大差 ~1 bf16 ulp（隐藏态少数 token 差异来自 MoE top-k 路由翻转）。
   - 2 节点 × 8 XPU / 16k 序列 2 步实测（日志 `logs/ds41_xpu_flashmla2`）：两节点 exit=0、`non-finite=0`；step1 `loss=0.65, grad_norm=1.28, step_time=32.57 s, MFU=2.79%`（eager 基线 `37.71 s, MFU=2.41%`），step2 `30.55 s, MFU=2.97%`。配置 `deepseek_v41_mini_e8d16_bf16_xpu/modules_train.yaml` 已切换为 `dsa_attention_implementation: xpu`。

5. **XPU 原生 indexer** `veomni/ops/kernels/dsa/indexer/deepseek_v41/xpu.py`（`dsa_indexer_implementation: xpu`）
   - 分数计算改用环境自带的 `cudnn.deepseek_sparse_attention.xpu.indexer.indexer_scores`（`torch.ops.xcudnn.indexer_scores`，XBF16 MAC + FP32 累加，融合 ReLU 与 head 权重求和），替代 eager 的分块 `bf16 [chunk, H, T]` einsum + fp32 relu/weight 归约；visibility mask、两阶段候选块过滤、top-k 排序与 `return_scores` 的 student 可微路径保持与原 eager 完全一致。
   - 支持条件：bf16 query/index_k、CUDA 布局（含 torch_xmlir）、`index_head_dim == 128`、`range_starts/range_ends` 为 1D；否则回退 eager。
   - 数值：top-k 集合平均重合率 99.75%（约 0.7% 行因 bf16 分数舍入在边界处翻转，属于精度差异）；单层 loss 保持 0.7905。
   - 单卡实测（S=4096 / T=16384 / H=24 / D=128 / topk=512）：scores+topk 完整 indexer wrapper eager 0.0348 s / 1.29 GB → xpu **0.0219 s / 0.98 GB**（约 1.6×）；`bench_layer` layer 23（`--dsa-indexer-impl eager|xpu`）总时长 0.17→0.16 s。
   - 2 节点 × 8 XPU / 16k 序列 2 步实测（日志 `logs/ds41_xpu_idx1`）：两节点 exit=0、`non-finite=0`；step1 `loss=0.65, grad_norm=1.28, step_time=31.47 s, MFU=2.89%`，step2 `29.27 s, MFU=3.10%`（较仅接 FlashMLA 的 P0 再快约 1.1–1.3 s/step）。配置已同时启用 `dsa_attention_implementation: xpu` 与 `dsa_indexer_implementation: xpu`。
   - 32k 候选块过滤（原生 CSA2 算子）：候选源层的块选择改用 `csa2_block_max(scores_b, range_ends, block_size)` + `csa2_compact_positions`（块级 top-k），最终 top-k 也使用 `csa2_compact_positions`（自动丢弃 `-inf` 并输出升序有效索引）；consumer 层按候选块掩码后走同一 top-k。16k 时 `candidate_topk_blocks=2048 × block_size=8 = 16384` 等于全量（不剪枝）；32k 时保留 2048/4096 块（约一半）。
   - 单卡 indexer 实测（S=4096 / H=24 / D=128 / topk=512）：T=32768 时 eager src 0.0685 s / cons 0.0705 s → xpu 原生 **0.0322 s / 0.0373 s**（约 2.1×；较仅用 native score 的 0.0425/0.0444 s 再降 24%/16%）；T=16384 时 xpu src 0.0174 s / cons 0.0197 s（eager 0.0380/0.0385 s）。
   - 一致性：小尺寸 packed 非零 `range_starts` 下 topk 集合、student 与梯度逐位一致；32k 随机数据 top-k 集合重合率 99.8%（仅分数舍入边界翻转）；原生 emitted 块掩码只保留有限分数的块（XPU 上 `amax` 对全 `-inf` 返回 `-FLT_MAX`，eager 掩码会多保留任意块，但 consumer 中这些块分数恒为 `-inf`，实测两种掩码得到相同候选集）。
   - 2 节点 × 8 XPU / 16k 2 步（日志 `logs/ds41_xpu_cand1`）：两节点 exit=0、`non-finite=0`；step1 `30.95 s / MFU 2.94%`、step2 `28.80 s / MFU 3.15%`，loss/grad 与上一版一致（0.65/1.28、0.83/3.56）。
   - 32k 全链路训练回归（2026-12-26，日志 `logs/ds41_xpu_32k2`）：使用独立 32k 配置目录 `deepseek_v41_mini_e8d16_bf16_xpu_32k/`（`cp_size: 8` / `max_seq_len: 32768` / `global_batch_size: 8`，text_encoder/llm `cp_size: 8`、vision `ulysses_size: 8`，模块拓扑同为 dp2）；2 节点 × 8 XPU 2 步 `exit=0`、`non-finite=0`：step1 `loss=0.65, grad_norm=1.39, 23.53 s, MFU=3.83%, peak=45.5 GB, reserved=57.1 GB`，step2 `loss=0.85, grad_norm=3.72, 22.39 s, MFU=3.91%, peak=64.4 GB, reserved=76.3 GB`。32k 下每 rank 本地 token 仍为 4096（同 16k/CP4），因此步时/显存与 16k 相当；loss/grad 差异来自 32k 打包 batch 与 CP8 切分不同。16k 默认配置目录保持不变。
- 梯度检查点重算缓存：`SharedAttentionState.indexer_topk_layer` 记录 `topk_idxs` 来自哪一层；在 `dsa_indexer_loss` 关闭时，checkpoint 反向重放索引源层直接复用前向选择，不再重算 indexer 的前向分数/top-k（`builds_indexer_loss=True` 时仍重算以保证 student 梯度）。单层验证：重放期间 indexer forward 调用 1→0 次，梯度与未开启 checkpoint 的基线逐位一致；2 节点 16k 2 步（日志 `logs/ds41_xpu_idxcache1`）两节点 exit=0、`non-finite=0`，step1 `30.97 s / MFU 2.94%`、step2 `28.79 s / MFU 3.15%`（较未缓存再快约 0.5 s/step）。

6. **融合 mHC（okeanos_dl 原生 XPU 算子）** `veomni/ops/kernels/mhc/{pre,collapse,post}/xpu.py`（`mhc_implementation: xpu`，head 变体回退 eager）
   - pre：`okeanos_dl.megatron.mhc.fused_proj_rms_compute_h`（RMSNorm + projection + pre/post/comb logits 融合）+ `fused_sinkhorn`；collapse：`fused_h_aggregate`（输入转 FP32 以与 eager 逐位一致再 cast 回 bf16）；post：`fused_h_post_bda`（bf16 residual 混合）。由 `xpu_backend.fused_mhc_backend()` 懒加载并校验 8 个 `okeanos_custom` 原生 op，缺失/条件不满足自动回退 eager。
   - 数值：pre/post/comb 相对差约 5e-7；collapse 输出与输入梯度与 eager 逐位一致；post 输出/梯度为 bf16 ulp（约 0.5–0.7%，融合算子按更高精度累加后一次 cast，eager 为逐流 bf16 舍入）。
   - 微基准（S=4096 / hc=4 / D=3072）：pre+collapse+post fwd+bwd eager 0.0136 s → 融合 **0.0059–0.0061 s（2.3×）**；`bench_layer` layer 23（`--mhc-impl eager|xpu`）总时长 0.15→0.14 s，peak 11.47→10.96 GB，loss 0.7905 一致。
   - 2 节点 × 8 XPU / 16k 2 步（日志 `logs/ds41_xpu_mhc2`）：两节点 exit=0、`non-finite=0`；step1 `loss=0.65, grad_norm=1.26, step_time=28.81 s, MFU=3.16%`，step2 `loss=0.83, grad_norm=3.55, step_time=26.60 s, MFU=3.41%`（较上一版 `logs/ds41_xpu_cand1` 的 30.95/28.80 s、MFU 2.94/3.15% 再快约 2.1–2.2 s/step，MFU +约 8%；grad_norm 1.28→1.26 来自 post 融合的 bf16 舍入差异，loss 一致）。
7. **TE/XTE grouped-GEMM MoE** `veomni/ops/kernels/moe_experts/standard/xpu_te.py`（`moe_implementation: xpu_te`，e8d16 配置已启用）
   - 把 token 按 expert 稳定排序一次，经 `veomni` 内的 `_XteGroupedLinearFn` 调用 XTE 分组 GEMM（`tex.moe_fc_fusion` 前向/dgrad + `tex.moe_bwd_weight_fusion` wgrad）完成 gate/up 与 down，再按 pair 乘路由权重并 scatter 回 token 顺序、FP32 归约 top-k；不再分桶 padding、不再逐 chunk 重放 autograd，也去掉 chunk 打包里的 `.item()/.tolist()` host 同步。
   - 工程要点：不能直接用 TE 的 `XteGroupedLinearFunction`——它在 backward 里两次读取 `ctx.saved_tensors`，在非重入 gradient checkpointing 下触发 `Unpack is being triggered for a tensor that was already unpacked once`；自定义 Function 只解包一次并复用同样的 kernel 调用。另外不要传 Parameter 作为 rhs（FSDP2 会重分配参数存储，TE 的 Proteus pinned operand 会报 storage reallocated），统一以 `rhs_is_parameter=False` 走非缓存路径，仍通过 autograd 正确回传到权重。
   - 数值：与 chunked XPU 行相比输出 maxdiff 3e-5、hidden grad maxdiff 9.8e-4、权重 grad maxdiff 4.9e-4（bf16 舍入级）；split fc1 路径同样一致；单层 GC 重算测试通过。
   - 微基准（S=4096 / E=128 / topk=4 / 倾斜路由 max_count=1228）：chunked XPU 0.0681 s → xpu_te **0.0243 s（2.80×）**；`bench_layer` layer 23 总时长 0.14→**0.09 s**，loss 0.7905 一致，peak 11.27→12.44 GB。
   - 2 节点 × 8 XPU / 16k 5 步实测（日志 `logs/ds41_xpu_moete3`）：两节点 exit=0、`non-finite=0`；step1 `loss=0.65, grad_norm=1.26, step_time=23.82 s, MFU=3.82%`，step2 `loss=0.83, grad_norm=3.55, 21.55 s, MFU=4.22%`，step3–5 `21.24–21.43 s / MFU 4.23–4.27%`（较上一版 `logs/ds41_xpu_mhc2` 的 28.81/26.60 s、MFU 3.16/3.41% 每步再快约 5.0–5.3 s，MFU 提升约 20%；loss/grad 与上一版一致）。
8. **TE RMSNorm kernel 接口** `veomni/ops/kernels/rms_norm/deepseek_v4/xte.py` + `xte_backend.py`（`rms_norm_implementation: xte`，e8d16 配置已启用；`unweighted` variant 注册为 eager 回退）
   - 使用 `transformer_engine_torch.rmsnorm_fwd(x2, w, eps, 0, False)` / `rmsnorm_bwd(dy, x2, rstd, w, 0, False)`（`x2` 为扁平化后的 2D 输入，`rstd` 为 fp32 `[N,1]`），按 `deepseek_v4` 语义（fp32 仿射缩放）输出 bf16；`x.numel()==0`、非 CUDA、`x`/`weight` dtype 不一致或非 bf16/fp16、以及 `group_size` 非空时回退 eager。
   - 数值（对比 `deepseek_v4` eager，D=3072/512/128）：输出与 `grad_x` 为 bf16 ulp 级（maxdiff 4.9e-4–3.9e-3），`grad_weight` maxdiff ≤7.6e-6（小维度为 0）；fp32 weight / 空输入 / group_size 回退路径与 eager 逐位一致。
   - 性能：单次 RMSNorm fwd+bwd（4096×3072 bf16）eager 1.0 ms → xte **0.2 ms（5.5×）**；`bench_layer` layer 23（`--rmsnorm-impl eager|xte`）总时长 0.10→**0.09 s**，loss 0.7905 一致，peak 12.44 GB 不变。
   - 2 节点 × 8 XPU / 16k 2 步（日志 `logs/ds41_xpu_rms1`）：两节点 exit=0、`non-finite=0`；step1 `loss=0.65, grad_norm=1.26, step_time=23.91 s, MFU=3.81%`，step2 `loss=0.83, grad_norm=3.54, 21.88 s, MFU=4.15%`，loss/grad 与上一版一致（步时差异处于运行间 ±0.3 s 波动范围内，预计实际收益约 0.3–0.5 s/step）。
9. **TE cross-entropy** `veomni/ops/kernels/loss/cross_entropy_loss/standard/xte.py` + `veomni/xpu/te_loss.py`（`cross_entropy_loss_implementation: xte`，e8d16 text_encoder 配置已启用）
   - XPU runtime 的 `native_autograd_ce` 在 `op.impl == 'xte'` 且为 bf16/fp16 hidden+weights 主路径时改为 `F.linear(hidden, weight)` + TE `parallel_cross_entropy(reduce_loss=False)`（`te_online_softmax` + `te_cross_entropy` 融合在线 softmax），逐 token 损失按原有 `ignore_index`/`num_items_in_batch`/CP 归约语义计算；DSpark `logits_bias`、logits-only 或非 bf16 等场景仍走原 fallback。
   - 同时注册通用 `cross_entropy_loss/standard/xte` op 行（forward 内用 `torch.autograd.grad` 预计算 hidden/weight 梯度并存入 `SavedState`，与 eager 合约一致；不支持布局回退 eager）。
   - 数值（对比当前 fp32 `log_softmax+gather` 路径）：loss 完全一致（diff 0.0），hidden/weight grad 为 bf16 舍入级（maxdiff 3.1e-5 / 4.8e-7），全部 ignore 的 batch 返回 0 且梯度有限；与 eager 的 `num_items_in_batch`、`ignore_index=0` 等组合一致。
   - 单卡 microbench（4096×129280×3072）：当前路径 0.0729 s / **8.70 GB** → TE CE 0.0715 s / **3.77 GB**（耗时基本持平，峰值显存 −57%）。
   - 2 节点 × 8 XPU / 16k 2 步（日志 `logs/ds41_xpu_cexte1`）：两节点 exit=0、`non-finite=0`；step1 `loss=0.65, grad_norm=1.26, step_time=23.19 s, MFU=3.92%`（peak 45.5 GB / reserved 56.7 GB），step2 `loss=0.83, grad_norm=3.54, 21.38 s, MFU=4.25%`（peak 64.3 GB / reserved 74.0 GB）；较上一版 `logs/ds41_xpu_moete3` 的 23.82/21.55 s、MFU 3.82/4.22%、reserved 79.5 GB，步时再快约 0.2–0.6 s 且 reserved 下降约 5 GB。
10. **通用入口与配置示例**
   - `tasks/omni/train_xpu.py`：对所有模型/配置通用。
   - `configs/seed_omni/DeepSeek/deepseek_v41_mini*_bf16_xpu/` 给出 P800 上 FSDP2 + CP、BF16 的可用配置；e8d16 示例已设置 `moe_implementation: xpu` 与 FSDP `reduce_dtype: bfloat16`（见下文显存原因）。
   - 独立 32k 配置目录 5 步回归（2026-12-26，日志 `logs/ds41_xpu_32k_cfg5`，入口 `DS41_CONFIG=configs/seed_omni/DeepSeek/deepseek_v41_mini_e8d16_bf16_xpu_32k/base.yaml`）：两节点 `exit=0`、`non-finite=0`；step1 `loss=0.65, grad_norm=1.39, 23.63 s, MFU=3.81%, peak=45.5 GB, reserved=57.1 GB`；step2–5 `step_time=21.60–22.18 s, MFU=4.00–4.14%, reserved=76.0–76.3 GB`，loss 0.70–0.89、grad_norm 1.63–4.13 全程有限，`cur_gb=34.5` 恒定。
   - 独立 32k 配置目录已固化：`configs/seed_omni/DeepSeek/deepseek_v41_mini_e8d16_bf16_xpu_32k/`（CP=8、dp=2、GBS=8、`max_seq_len: 32768`、vision `ulysses_size: 8`，同时启用 xpu_te MoE / okeanos mHC / XPU DSA+indexer / TE RMSNorm / TE CE），与 16k `..._e8d16_bf16_xpu/` 目录并存；启动脚本支持 `DS41_CONFIG` 覆盖配置路径。
   - mix_replay 语料 32k 配置：`configs/seed_omni/DeepSeek/deepseek_v41_mini_e8d16_bf16_xpu_32k_replay/`，数据 YAML 指向 `/opt/ml/input/data/data/mix_replay_mapagent_32k/train-000..095.parquet`（96 shards，含 tool_calls）；10 步冒烟日志 `logs/ds41_xpu_32k_replay10`：两节点 exit=0、non-finite=0，step_time 21.39–23.27 s、MFU 3.73–4.07%、peak 64.4 GB / reserved 78.2 GB；loss 0.61–2.35、clip 前 grad_norm 5.1–95.1（该语料包含多轮工具调用，loss/grad 波动显著高于 mix-instruct-v1.0，max_grad_norm=1.0 裁剪生效）。
   - mix_replay 32k 50 步长跑（日志 `logs/ds41_xpu_32k_replay50`）：两节点 exit=0、non-finite=0；step_time 均值 21.47 s（20.68–26.82，min 20.68），MFU 均值 4.04%（min 3.16 / max 4.23），step50 peak 64.4 GB / reserved 78.2 GB、cur 34.5 GB 恒定。loss 分块均值 0.819→0.543→0.402→0.407→0.304（前 10 步 0.46–1.36，末 10 步 0.15–0.55，末步 0.17）；clip 前 grad_norm 分块均值 16.42→6.23→3.99→3.44→3.02，早期 step5–9 峰值 23.95–29.34，step13 后不再超过 10（末 5 步 1.08–3.34）。loss 与 grad_norm 呈明显下降并趋于稳定，早期尖峰与工具调用长样本有关且 max_grad_norm=1 裁剪生效。
11. **XPU 梯度同步修复、32k checkpoint 保存/恢复与效果验证（2026-12-27）**
   - 修复 `veomni/xpu/runtime.py` 的 `xpu_module_clip_grad_norm`：原补丁遗漏 `dp_mode == "ddp" and sp_size > 1` 时的 `_allreduce_ddp_sp_grads`，导致 `deepseek_v41_text_encoder`（`embed_tokens` / `lm_head`，DDP 复制 + CP=8）各 rank 梯度未在 `fsdp_group` 上平均、副本分叉；DCP 保存/恢复时 replicated 优化器状态在不同 rank 间混用，恢复后 AdamW 的 `exp_avg` / `exp_avg_sq` 错配（最大比值 1.1e4，正常约 0.61），第一次 `optimizer.step()` 把模型打坏（loss ≈1.0 → 12.85）。修复后按 DTensor 分片梯度与普通 replicated 梯度分别计算/归约范数，并在 `veomni/models/checkpoint/manager.py` 中恢复 scheduler 后将当前 lr 写回 optimizer param_groups。
   - 效果评估脚本：`tasks/omni/eval_omni_loss.py`（前向 loss / perplexity / next-token accuracy；支持基座与 DCP checkpoint 同批对比；评估时保持 train 模式以沿用 `kv_round: none`，避免走 XPU 不支持的 fp8 eager 转换）。
   - 修复后 32k 50 步长跑（`logs/ds41_xpu_32k_fix50a`，`mix_replay_mapagent_32k`）：两节点 exit=0、non-finite=0；`step_time` 均值 **22.00 s**（21.44–22.77），MFU 均值 **3.94%**（3.85–4.05）；loss 0.15–1.36（10 步分块均值 0.824→0.530→0.396→0.401→0.303，末步 0.17），clip 前 grad_norm 0.81–26.18（分块均值 14.12→4.26→2.12→1.77→1.53，末步 1.35）；step25 / step50 checkpoint 均完整保存（每个约 421 GiB，含 model/optimizer DCP + rank loader/extra_state + manifest）。修复后因补做 text_encoder 跨 rank 梯度 all-reduce，步时较旧值（≈21.3 s）增加约 0.5–1 s。
   - 恢复一致性（`logs/ds41_xpu_32k_fix50b`）：从 `global_step_25` 恢复到 step50，两节点 exit=0；step26–50 的 `total_loss` / `grad_norm` 与不中断运行 **逐项完全一致（max |Δ| = 0.0）**。
   - held-out 效果验证（`train-090.parquet`，16 步 = 299 条对话 / 64,004 个监督 token，日志 `logs/ds41_xpu_32k_fix50_eval2`，结果 `outputs/ds_v4.1_mini_xpu_32k_fix50/eval_val16.json`）：基座 loss **0.8114** / ppl **2.251** / next-token acc **84.76%** → step50 loss **0.2927** / ppl **1.340** / acc **92.87%**（两阶段使用同一批 299 条样本，token 数一致；acc 正确 token 54,248 → 59,442）。
   - 注意：修复前保存的旧 checkpoint（含 16k / 32k 早期运行）可能带有未同步的 text_encoder 副本与错配优化器状态，不应再用于恢复训练；之前 16k/32k 历史损失与 MFU 数据均为修复前结果，后续对比请使用修复后的运行。


## 实测数据（DeepSeek-V4.1-mini e8d16，2 节点 × 8 XPU，16k 序列）

测试配置：`configs/seed_omni/DeepSeek/deepseek_v41_mini_e8d16_bf16_xpu/`（24 层 / 128 专家 / top-4，FSDP2 + CP=4，GBS=16，micro=4，BF16，mix-instruct-v1.0）。

### 逐步优化效果（16k 序列，16 XPU）

| 阶段 | step_time | fwd / bwd | tflops_per_gpu | 观察 |
|---|---:|---|---:|---|
| 初版：全 eager 算子 | ≈128–145 s | 20.4 s / 107.1 s | ≈2.0–2.3（MFU ≈0.25%） | 兼容性通过，但仅 step1–2 可跑 |
| + 向量化 MoE（`moe_implementation: xpu`） | ≈80 s | 20.1 s / 55.7 s | 2.32 | 仍有内存问题：16k 第 2 步 OOM 4.99 GiB |
| + FSDP `reduce_dtype: bfloat16` + 分桶 MoE | ≈46–52 s | 12 s / 34–41 s | 5.6–6.4 | 2 步通过；实测路由 `max_count` 达 1000+ |
| + 按 token 数分桶 chunked GEMM（自定义 backward） | **36 s** | **9.5 s / 26.3 s** | **8.2（MFU ≈2.5%）** | 5 步稳定通过 |

### 5 步长稳测试（16k 序列，16 XPU，分桶 MoE | bf16 reduce）

日志：`/opt/ml/input/data/logs/ds41_xpu_stab5e`（两节点 exit=0，全程 `non-finite=0`）：

| step | total_loss | grad_norm | step_time | tflops_per_gpu | flops_achieved(T) |
|---|---:|---:|---:|---:|---:|
| 1 | 0.65 | 1.28 | 37.90 s | 7.85 | 125.63 |
| 2 | 0.70 | 1.52 | 35.96 s | 8.23 | 131.62 |
| 3 | 0.75 | 2.14 | 36.34 s | 8.16 | 130.59 |
| 4 | 0.83 | 3.56 | 36.29 s | 8.18 | 130.95 |
| 5 | 0.86 | 3.78 | 36.40 s | 8.15 | 130.36 |

- 每步 profile：fwd ≈9.5–9.8 s，bwd ≈26.3–26.5 s，clip ≈0.07–0.08 s，other ≈0.18 s，micro=4。
- 内存：`cur_gb` 恒为 34.5（无泄漏），`peak_gb=80.8`，`reserved_gb≈96–101`（`*_gb` 为 `/1e9` 十进制 GB；缓存分配器接近 96 GiB 上限但可稳定复用）。
- 注：各步 loss/grad_norm 来自不同 batch（dyn_bsz 打包），数值有波动属正常。

### 最新算子栈 50 步长稳测试（16k 序列，16 XPU，2026-12-26）

配置：16k 默认目录 `deepseek_v41_mini_e8d16_bf16_xpu/`（CP=4/dp=4/GBS=16），启用 `moe_implementation: xpu_te`、`mhc_implementation: xpu`、`dsa_attention_implementation: xpu`、`dsa_indexer_implementation: xpu`、`rms_norm_implementation: xte`、`cross_entropy_loss_implementation: xte`；日志 `logs/ds41_xpu_16k_50step_v2`。

- 50/50 步完成，两节点 `exit=0`、全程 `non-finite=0`。
- loss 0.46–0.77（末步 0.60），grad_norm 0.70–2.39；step1 `loss=0.65 / grad_norm=1.26`（旧 50 步基线为 1.28，差异来自 mHC post/MoE 的 bf16 舍入）。
- `step_time` 均值 **21.255 s**（min 20.88 / max 23.36，总 1062.8 s），较旧 50 步（均值 28.822 s）**−26%**；MFU 均值 **4.274%**（min 3.90 / max 4.33，旧均值 3.151%，**+35.6%**）。
- 第 50 步 profile：`total=21.36 s = fwd 6.21 + bwd 14.96 + clip 0.05 + other 0.14`，`cur_gb=34.5` 恒定、`peak_gb=64.3`、`reserved_gb≈77.9`（旧 50 步 peak 63.5 / reserved 79.5）。
- 与旧 50 步（`logs/ds41_xpu_16k_50step`，仅 P0/P1/缓存优化前）同 seed 对比：loss 范围/末值一致（0.46–0.77 / 0.60），说明新算子栈未破坏收敛；步时大幅下降、显存峰值相当且 reserved 略降。

### bf16 reduce_dtype 数值对照（2k 序列，16 XPU，同 seed / 数据 / lr）

| reduce_dtype | step1 loss / grad_norm | step2 loss / grad_norm | step_time |
|---|---|---|---|
| bfloat16 | 0.54 / 2.08 | 0.85 / 3.88 | 23.5 s / 24.6 s |
| float32 | 0.54 / 2.08 | 0.85 / 3.89 | 29.2 s / 28.7 s |

- step1 完全一致；step2 `grad_norm` 相对差约 0.26%，loss 在两位小数内一致，可接受；小序列下 bf16 reduce 还快约 18%–20%。

### 显存说明

- 16k 序列下 FSDP `reduce_dtype: float32` 的梯度 reduce 缓冲约 4.99 GiB，在该 P800 分配器上会于 step2 稳定触发
  `CUDA out of memory. Tried to allocate 4.99 GiB`（即使当时仍有约 20–27 GiB 空闲：存在碎片/大块分配限制）。
  改为 `reduce_dtype: bfloat16` 后该分配消失，5 步稳定通过。
- FSDP2 checkpoint 体积约 421 GiB（含优化器状态，未合并）。

## 长序列支持与 MFU 说明

- **长度上限与数据策略**：`data.max_seq_len: 16384` 是 dyn_bsz 的 micro-batch token 预算（`batching_token_len = micro_batch_size * max_seq_len`）。
  超过该预算的单条样本在 `DynamicBatchingSizeDataset` 中默认被跳过并打 warning（`force_generate_long_sequence` 尚未实现，置 True 直接报错）；
  要训 >16k 需要同时提高 `max_seq_len` 并调整并行/显存策略。
- **CP 切分与 padding**：`sp_local_len()` 把任意 `valid_len` 向上取整到 `sp_size` 的倍数，再按 CP rank 切窗；`pad_sp_shard()` 把窗口补零，
  `split_sp_sharded_tensor()` 只把真实行写入 carrier，padding 行无标签、无梯度；attention 的 varlen 元数据（`cu_q`/`cu_k`）对 tail padding 取 max，
  所以长度不是 CP 倍数的样本也可正确训练。
- **16k 验证**：16k 序列 / CP=4 时每卡约 4089–4095 token，5 步长稳通过；显存 `peak_gb=80.8`、`reserved_gb≈96–101` 已接近 96 GiB 上限，
  32k 需要提高 CP/增加节点或开启激活 offload；DSA 稀疏注意力本身受 `index_topk=512` + `sliding_window=128` 限制，但 indexer 在 source 层仍是 S² 项。
- **MFU 口径与数值**：之前日志 `mfu(%): 0.00` 是假象——`get_device_flops()` 不认识 XPU 设备名（torch_xmlir 报 "GPU"），返回 inf 导致 `flops_achieved/inf = 0`；
  已在 `veomni/utils/count_flops.py` 增加昆仑 P800 条目（BF16 峰值按本地基准 ~327 TFLOPS）。
  按 `flops_achieved(T)` / `world_size` 计，5 步稳定态 `tflops_per_gpu=8.15–8.23`，对应 **MFU ≈2.5%**（FLOPs 口径含线性项、稀疏 attention 与 indexer 二次项）。
  与同机 P800 参考基线（Qwen 16B：6ND 口径 6.2%，含 attention ≈10.7%）相比偏低约 2.5–4 倍，瓶颈是全 eager 算子/CPU dispatch、
  FSDP2+CP 通信（单层 bench 理想值 24×(0.07+0.14)×4≈20s/step，实测 36s）以及路由倾斜带来的分桶 padding。

### 标准 attention 模型走 SDPA 实测（单卡 XPU，bf16，causal，VeOmni attention 行）

| 形状（S / q_heads / kv_heads / head_dim） | backend | fwd | bwd | 合计 | 峰值显存 | 输出 max diff |
|---|---|---:|---:|---:|---:|---|
| 4096 / 32 / 4 / 128（GQA，无 SP） | eager | 0.02 s | 0.02 s | 0.04 s | 9.4 GB | — |
| 4096 / 32 / 4 / 128 | sdpa | 0.00 s | 0.00 s | 0.01 s | 0.5 GB | 0.023（scale 3.2） |
| 16384 / 8 / 1 / 128（Ulysses-4 后） | eager | 0.08 s | 0.10 s | 0.18 s | 37.5 GB | — |
| 16384 / 8 / 1 / 128 | sdpa | 0.00 s | 0.01 s | 0.02 s | 0.6 GB | 0.031（scale 3.0） |

- 权重梯度与 eager 的最大差约 1e-7；输出差 ~1 ulp（bf16），可接受。
- 来源：`tools/xpu/bench_attention.py`（`--backend eager|sdpa`；`sdpa` 走 `veomni.ops.kernels.attention.lookup` + Transformers SDPA，在 P800 上映射到高效后端）。
- 配置方式：标准 attention 模型设置 `attn_implementation: veomni_sdpa`（或 `sdpa`）；V4.1 的 DSA 稀疏注意力不适用，仍走 eager。
- 结论：16k 下单层 attention eager→sdpa 快约 9×、峰值显存 37.5 GB→0.6 GB；4k GQA 快约 4×、9.4 GB→0.5 GB。

## 其他工程说明

- **加载耗时**：权重从 CFS 顺序读入很慢（冷缓存约 86 s/层，整模型 30+ 分钟；机器为 1 CPU 核）。并行预读到节点本地盘（`/tmp`，8 路并行）一次后耗时约 1–2 分钟；通过 `MODEL_PATH=/tmp/ds41_model` 可直接加载本地缓存。
- **调试工具**：`tools/xpu/bench_layer.py` 可单卡加载指定 layer，测 forward/backward、子模块耗时与显存，并支持 `--moe-impl xpu|eager`、`--profile`。
- **进程清理**：失败/中断运行会在 worker 残留 `python312` 进程，需要清理后再进行下一轮（可参考 `ps -eo args | grep '^/root/miniconda/envs/python312'`）。
- **启动脚本**：`/opt/ml/input/data/ds41_train/ds41_e8d16_node.sh` 已默认使用 `/root/miniconda/envs/python312_torch29_cuda/bin/python`，不再引用 venv_ds4.1/venv_qwen35；已加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（与 `PYTORCH_ALLOC_CONF` 同时设置）。
- 之前使用 `venv_ds4.1`（py3.10） + 借用 `xcudart` 的组合在 16k 第 1 步稳定复现 NaN；切换到自带 `torch_xmlir/xcudart` 的 python312 环境后同一配置、同一步变为全有限，说明根因是该临时环境的 XPU runtime/torch_xmlir 构建不匹配。`sqrtsoftplus` 与 mHC post 的数值加固保留作为防御性修复。

## 待办 / 未验证

- checkpoint 保存/恢复一致性已在 32k 多机配置验证（step25→50 逐项一致）；16k 配置可复用同一流程再跑一次确认。
- CP=4 vs CP=1 的 loss/梯度对照（尚未做）。
- 其他 V4.1 checkpoint（32 层 mini、e128t4 等）的加载与单步冒烟。
- 10+ 步长跑、以及更长时间下的路由倾斜与显存稳定性。
- 进一步性能优化：当前 backward ≈26 s/step 仍是主要成本（compute + FSDP reduce-scatter + CP 通信混合），可继续拆解并优化 attention/indexer 与通信；`reserved_gb` 接近 96 GiB 上限，需关注后续显存回收。
- DSA 后续（P2）：sliding window 与 compressed sparse 拆分方案已实测（K=128+K=512 ≈47.7 ms > 单次 K=640 46.4 ms，且 LSE merge 需补 LSE 梯度项），**不采用的原因与数据记录在此**，保持单次 K=640；剩余可做：同源 KV 的 CP all-gather 复用/重叠；32k 更长步数 / 50+ 步稳定性回归（已通过 2 步全链路回归，配置目录 `deepseek_v41_mini_e8d16_bf16_xpu_32k/`）。Triton 在 P800 上报 CUDA_ERROR_NOT_SUPPORTED，后续融合优先复用 TE/okeanos/xcudnn 原生 kernel。
