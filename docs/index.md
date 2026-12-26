# VeOmni-xpu

面向昆仑芯 P800（torch_xmlir / XPYTORCH）XPU 的 VeOmni 训练适配版本文档。

---

```{toctree}
:maxdepth: 1
:caption: Get Started

get_started/installation/install.md
```

```{toctree}
:maxdepth: 1
:caption: Usage

usage/arguments.md
usage/ops.md
usage/parallelism.md
usage/checkpoint.md
usage/trainer.md
usage/adding_models.md
usage/multimodal_data_processing.md
usage/data_packing_and_dyn_bsz.md
usage/dit_microbatching.md
usage/low_precision_training.md
usage/hdfs_fuse_patch.md
```

```{toctree}
:maxdepth: 1
:caption: Hardware Support

hardware_support/ascend_npu.md
hardware_support/rocm.md
hardware_support/mlu.md
hardware_support/xpu.md
```

```{toctree}
:maxdepth: 1
:caption: Examples

examples/qwen3.md
examples/qwen3_5.md
examples/qwen4_exp_frozen_ple.md
examples/qwen3_moe.md
examples/qwen3_vl.md
examples/qwen_image_edit.md
examples/qwen3_omni_moe.md
examples/qwen3_omni_offline_av.md
examples/minimax_h3.md
examples/minimax_h3_smoke_test.md
examples/minimax_m3_vl.md
examples/minimax_h3_image.md
examples/hunyuanvideo15.md
examples/wan2.1.md
examples/wan2.1_I2V_1.3B.md
examples/ltx-2.3.md
examples/qwen3_dpo.md
examples/seed_oss.md
examples/kimi_k3.md
```

```{toctree}
:maxdepth: 1
:caption: Key Features

key_features/model_loader.md
key_features/preprocessor_registry.md
key_features/ep_fsdp2.md
key_features/hyper_parallel.md
key_features/extra_parallel.md
key_features/sharded_embedding.md
key_features/ulysses.md
key_features/lora.md
key_features/activation_offload.md
key_features/torch_compile.md
key_features/moe_router_monitor.md
key_features/channel_loss.md
key_features/dcp_async_save.md
key_features/mtp.md
```

```{toctree}
:maxdepth: 1
:caption: SeedOmni

seed_omni/design/architecture.md
seed_omni/design/media.md
seed_omni/usage/training_and_inference.md
seed_omni/usage/data_format.md
seed_omni/usage/adding_a_model.md
seed_omni/usage/hf_layout.md
seed_omni/distributed/per_module_parallelism.md
seed_omni/distributed/sequence_parallel.md
seed_omni/mixins/module_preprocessor.md
seed_omni/mixins/metric_meter.md
seed_omni/mixins/loss_tokens.md
seed_omni/mixins/offline_encoding.md
seed_omni/mixins/configure_optimizer.md
seed_omni/mixins/module_rng_state.md
```

```{toctree}
:maxdepth: 1
:caption: SeedOmni Models

seed_omni/models/cosmos3.md
seed_omni/models/janus.md
seed_omni/models/qwen3.md
seed_omni/models/qwen3_moe.md
seed_omni/models/qwen3omni.md
seed_omni/models/qwen3vl.md
seed_omni/models/bagel.md
seed_omni/models/deepseek_v41_flash.md
```

---

## 许可与致谢

本仓库基于 Apache-2.0 许可的 VeOmni 项目独立适配昆仑芯 P800，原始许可与版权声明见仓库根目录 LICENSE 及源文件版权头。感谢 Liger-Kernel、LLaMA-Factory、torchtitan、torchtune 等开源项目。
