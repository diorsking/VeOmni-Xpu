# VeOmni-xpu

面向昆仑芯 P800（torch_xmlir / XPYTORCH）XPU 的 VeOmni 训练适配版本，支持通用多模态/语言模型训练，并针对 DeepSeek-V4.1 系列完成 XPU 算子与分布式适配。

> 本仓库基于 Apache-2.0 许可的 VeOmni 项目独立适配昆仑芯 P800；原始版权与许可声明见 [LICENSE](LICENSE) 及源文件版权头。

## XPU 支持（昆仑芯 P800 / torch_xmlir）

- **通用入口**：`tasks/omni/train_xpu.py`（设置 `VEOMNI_XPU_COMPAT=1` 自动启用 XPU 兼容层），默认环境为 Python 3.12 + torch 2.9 + torch_xmlir + 自带 `xcudart`。
- **已验证模型**：DeepSeek-V4.1-Mini（e8d16，24 层 / 128 专家）在 2 节点 × 8 卡 = 16 XPU、16k/32k 序列上完成稳定训练与 checkpoint 恢复验证。
- **关键适配**：原生 autograd CE 回退、显式 L2 梯度裁剪、`sqrtsoftplus` clamp、mHC post element-wise 实现、XPU 分桶 MoE 算子（`moe_implementation: xpu` / `xpu_te`）、XPU FlashMLA 稀疏注意力（`dsa_attention_implementation: xpu`）、XPU 原生 indexer（`dsa_indexer_implementation: xpu`）、融合 mHC（`mhc_implementation: xpu`）、TE RMSNorm（`rms_norm_implementation: xte`）、TE cross-entropy（`cross_entropy_loss_implementation: xte`）、FSDP `reduce_dtype: bfloat16`、进程组超时 60 分钟、分步耗时/显存剖析（`VEOMNI_XPU_PROFILE=1`）。
- **长序列与并行**：支持 CP=4（16k 序列）与 CP=8（32k 序列），含非对齐长度 padding 处理；路由倾斜场景使用按 token 数分桶 + 自定义 backward 的 grouped-GEMM MoE。
- **更多文档**：详见 [docs/xpu/README.md](docs/xpu/README.md)、[docs/xpu/REUSE.md](docs/xpu/REUSE.md)（环境复用/部署手册）与 [docs/xpu/requirements-xpu.txt](docs/xpu/requirements-xpu.txt)。

## 主要特性

- **FSDP2** 训练后端。
- **Sequence Parallelism**（DeepSpeed Ulysses），支持非异步/异步模式。
- **Experts Parallelism**，支持大规模 MoE 模型训练。
- 高效 **GroupGemm** MoE 内核。
- 兼容 HuggingFace Transformers 模型（Qwen3、Qwen3-VL、Qwen3-MoE 等）。
- 动态 batching 策略与 Omni 数据处理。
- **Torch Distributed Checkpoint (DCP)** checkpoint 保存与恢复。
- 支持 NVIDIA GPU、AMD ROCm、Ascend NPU、Cambricon MLU、Intel GPU 及 **昆仑芯 P800 XPU（VeOmni-xpu）**。
- 可选 **HyperParallel** 加速后端（Ascend SuperPoD）。
- WandB 实验跟踪。

## 快速开始

- 环境与部署：[docs/xpu/README.md](docs/xpu/README.md)
- 复用/部署手册：[docs/xpu/REUSE.md](docs/xpu/REUSE.md)
- 依赖清单：[docs/xpu/requirements-xpu.txt](docs/xpu/requirements-xpu.txt)
- 文档站点：[docs/index.md](docs/index.md)

## 支持的模型

| Model | Model size | Example config File |
| --- | --- | --- |
| [DeepSeek2.5/3/R1](https://huggingface.co/deepseek-ai) | 236B/671B | [deepseek.yaml](configs/text/deepseek.yaml) |
| [DeepSeek-V4](https://huggingface.co/deepseek-ai) | Checkpoint-dependent | [deepseek.yaml](configs/text/deepseek.yaml) |
| [Llama3-3.3](https://huggingface.co/meta-llama) | 1B/3B/8B/70B | [llama3.yaml](configs/text/llama3.yaml) |
| [Qwen2-3](https://huggingface.co/Qwen) | 0.5B-72B | [qwen2_5.yaml](configs/text/qwen2_5.yaml) |
| [Qwen2-3 VL/QVQ](https://huggingface.co/Qwen) | 2B-72B | [qwen3_vl_dense.yaml](configs/multimodal/qwen3_vl/qwen3_vl_dense.yaml) |
| [Qwen3-VL MoE](https://huggingface.co/Qwen) | 30BA3B/235BA22B | [qwen3_vl_moe.yaml](configs/multimodal/qwen3_vl/qwen3_vl_moe.yaml) |
| [Qwen3-MoE](https://huggingface.co/Qwen) | 30BA3B/235BA22B | [qwen3-moe.yaml](configs/text/qwen3-moe.yaml) |
| [GPT-OSS](https://huggingface.co/openai/gpt-oss-120b) | 120B | [gpt_oss_120b_lora_ep4.yaml](configs/text/gpt_oss_120b_lora_ep4.yaml) |
| [Qwen2-3 Omni](https://huggingface.co/Qwen) | 7B/30BA3B | [qwen25_omni.yaml](configs/multimodal/qwen25_omni/qwen25_omni.yaml) |
| [Kimi K3](docs/examples/kimi_k3.md) | Checkpoint-dependent | [kimi_k3_vl_ascendc.yaml](configs/multimodal/kimi_k3/kimi_k3_vl_ascendc.yaml) |
| [Wan](https://huggingface.co/Wan-AI) | Wan2.1-I2V-14B-480P | [wan_sft.yaml](configs/dit/wan_sft.yaml) |
| [MiniMax M3 VL](docs/examples/minimax_m3_vl.md) | Checkpoint-dependent | [minimax_m3_vl.yaml](configs/multimodal/minimax_m3_vl/minimax_m3_vl.yaml) |
| [MiniMax H3](docs/examples/minimax_h3.md) | Checkpoint-dependent | [FL2VA](configs/dit/minimax_h3_fl2va_offline.yaml) |
| [HunyuanVideo 1.5](docs/examples/hunyuanvideo15.md) | 480p T2V | [hunyuanvideo15_t2v.yaml](configs/dit/hunyuanvideo15_t2v.yaml) |
| [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) | Checkpoint-dependent | [ltx2_av_lora.yaml](configs/dit/ltx2_av_lora.yaml) |

新增模型见 [Adding New Models](docs/usage/adding_models.md)。

## 致谢

感谢上游 VeOmni 及以下开源项目的工作：

- [Liger-Kernel](https://github.com/linkedin/Liger-Kernel)
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
- [torchtitan](https://github.com/pytorch/torchtitan/)
- [torchtune](https://github.com/pytorch/torchtune)
