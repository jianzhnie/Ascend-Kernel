# 阶段一、二、四交付记录与验收标准

## 1. 交付边界

本文记录阶段一、二、四的实现、测试环境和未覆盖项。状态分为三类：

- **已验证**：在 Ascend910、CANN 9.1.0、torch/torch_npu 2.14.0、Triton-Ascend 3.2.0 上通过实际测试。
- **算法基线**：接口和数值结果已验证，但未开展设备端性能优化。
- **未验证或参考实现**：因后端缺失、硬件格式限制或尚未覆盖目标模型，不能标记为生产可用或性能达标。

候选路线图中的 CUDA、Ascend 950、DeepEP 和其他后端实现，不自动构成本仓库的能力声明。

## 2. 实现清单

### 2.1 阶段一：训练基础

已实现 L2Norm、RMSNorm、Add+RMSNorm、SwiGLU、Clipped SwiGLU、RoPE 和 Q/K RoPE 的前向与反向，覆盖 FP16、BF16、FP32、Partial RoPE 和旋转表梯度。

主要来源：

- [MindSpeed L2Norm](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/ops/triton/l2norm.py)
- [Liger RMSNorm](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/rms_norm.py)
- [Liger Add+RMSNorm](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/fused_add_rms_norm.py)
- [Liger SwiGLU](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/swiglu.py)
- [Liger RoPE](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/rope.py)
- [FSDPTurbo Clipped SwiGLU](https://gitcode.com/Ascend/FSDPTurbo/tree/main/fsdp_turbo/ops/clipped_swiglu)

### 2.2 阶段二：通用训练与本地 MoE

已实现 LayerNorm、Softmax、Dropout+Add+RMSNorm、Gated RMSNorm、CrossEntropy、词表分块 FLCE、MoE Permute/Unpermute、Causal Conv1D 和 Decode State Update。GEMM、Grouped GEMM、FlashAttention 已接入 autograd。

主要来源：

- [Liger Cross Entropy](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/cross_entropy.py)
- [Liger FLCE](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/fused_linear_cross_entropy.py)
- [FSDPTurbo CCE](https://gitcode.com/Ascend/FSDPTurbo/blob/main/fsdp_turbo/ops/triton/chunkloss_cce_kernels.py)
- [MindSpeed Token Permute](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/ops/npu_moe_token_permute.py)
- [FSDPTurbo Causal Conv1D](https://gitcode.com/Ascend/FSDPTurbo/blob/main/fsdp_turbo/ops/triton/causal_conv1d_kernel.py)
- [Triton Fused Attention](https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py)

MoE Gather 使用 NPU 原生 `index_select`。FlashAttention 的 dQ 已改为 Triton 分块反向，dK/dV 仍使用按 Batch/Head 的 FP32 重算；后者属于已验证的算法基线，不代表已完成全量设备端融合优化。

### 2.3 通用推理路径

已实现 Packed Varlen Prefill/Decode、Temperature、TopK/TopP、Multinomial、Argmax、Repetition Penalty、Contiguous/Masked Grouped GEMM、MoE Align Block Size、Q/K RoPE+KV Cache Update、Tree Attention、Speculative Verify、Grammar Bitmask 和 LoRA Gather/Scatter，并提供显式 Prefix Cache。

这些接口已在目标环境通过数值测试。Varlen 和 Prefix Cache 按序列组合现有 Attention 与 Cache，RoPE Cache Update 是公共算子的组合封装，均不是单 Kernel 融合实现；Prefix Cache 也不包含生产推理框架的显存池、调度和跨请求共享。

### 2.4 阶段四：专用模型与系统能力

| 类别 | 已实现接口 | 状态 |
| --- | --- | --- |
| Lightning Indexer | `lightning_indexer_score`、`build_sparse_indices` | 已验证 |
| Sparse Attention | `sparse_shared_kv_attention`、`sparse_mla`、`dsa_prefill`、`dsa_decode` | 已验证，支持有效/无效索引、逐 Query 调度及梯度 |
| Paged KV Cache | `read_paged_kv_cache`、`write_paged_kv_cache`、`paged_attention` | 已验证非连续页和有效长度 |
| Quantized KV Cache | `quantize_paged_kv_cache`、`dequantize_paged_kv_cache` | INT8 已验证 |
| GDN/KDA | `chunk_local_cumsum`、`solve_tril`、`chunk_gated_delta_rule`、`kda_recurrence` | 已验证的直接循环基线，未实现 Chunk 融合 |
| Linear Attention | `chunk_scaled_dot_kkt`、`wy_fast`、`chunk_delta_h`、`chunk_o`、`gla_recurrence`、`retention_recurrence`、`rwkv_time_mix` | 已验证的组件和循环基线 |
| mHC | `sinkhorn`、`mhc_pre_sinkhorn_premix`、`mhc_post` | 已验证 |
| Engram | `engram_gate` | 已验证，RMSNorm 和 signed-root gate |
| INT8 | `quantize_int8`、`int8_gemm` | 原生 NPU 量化矩阵乘已验证 |
| FP8/FP4 | `quantize_fp8`、`quantize_fp4`、`fp8_gemm`、`fp4_gemm`、`quantized_flash_attention` | 浮点量化—反量化参考路径，不声明低精度硬件加速 |
| HCCL | AllReduce、AllGather、ReduceScatter、AllToAll | 双卡已验证 |
| TileLang | 单行 FP32 RMSNorm | 代码已提供，当前环境缺少 TileLang，未编译验证 |
| CATLASS | FP32 GEMM 参考 Kernel | 代码已提供，当前环境缺少 CATLASS，未编译验证 |

专用算子参考：

- [FSDPTurbo Lightning Indexer](https://gitcode.com/Ascend/FSDPTurbo/blob/main/fsdp_turbo/ops/triton/lightning_indexer_score.py)
- [FSDPTurbo mHC](https://gitcode.com/Ascend/FSDPTurbo/tree/main/fsdp_turbo/ops/mhc)
- [DeepSeek TileKernels Engram](https://github.com/deepseek-ai/TileKernels/tree/main/tile_kernels/engram)
- [Flash Linear Attention Gated Delta Rule](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py)
- [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend)
- [DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend)

## 3. 验证环境与结果

运行环境：

- 节点：`10.1.0.14`
- 容器：`hyper-parallel-npu:cann9.1.0-torch29`
- 硬件：8×Ascend910
- CANN：9.1.0
- torch / torch_npu：2.14.0
- Triton-Ascend：3.2.0

实际结果：

| 范围 | 结果 |
| --- | --- |
| 全量单卡测试 | **107 项通过** |
| HCCL | 2 个 Rank 的 AllReduce、AllGather、ReduceScatter、AllToAll 全部通过 |
| 示例 | 基础、阶段一、阶段二、阶段四示例可执行；分布式示例可执行 |

运行命令：

```bash
export CC="$PWD/scripts/triton_cxx20_compiler.sh"
python -m pytest -q
python examples/core_kernels.py
python examples/normalization_activation.py
python examples/loss_moe_attention.py
python examples/sparse_specialized.py
torchrun --standalone --nnodes=1 --nproc-per-node=2 examples/hccl_collectives.py
```

## 4. 交付标准核对

| 标准 | 当前证据 | 状态 |
| --- | --- | --- |
| 来源可追溯 | 路线图和本文包含上游文件链接；实现时仍需在 PR 中固定 Commit | 部分完成 |
| 接口可审查 | 公共函数明确 Shape、Dtype、Layout、设备和原位约束 | 已完成当前接口 |
| 正确性可复现 | 独立 PyTorch 参考、107 项单卡测试、双卡测试和示例命令 | 已完成当前范围 |
| 性能可比较 | 六个基础算子提供带预热、同步和中位数统计的基准脚本 | 阶段四性能尚未验收 |
| 集成可使用 | 统一公开导入、四个单卡示例和一个分布式示例 | 已完成 |
| 状态不夸大 | FP8/FP4、TileLang、CATLASS、Chunk 融合分别标明参考或未验证 | 已完成 |
| 许可证 | 保留源文件版权要求，复制代码前需复核具体文件许可证和 NOTICE | 合入前必查 |

## 5. 未覆盖项与后续工作

1. **性能**：阶段四多数专用算子采用直接循环或原生张量组合，尚未完成 Triton/TileLang/CATLASS 融合、自动调优和性能对比。
2. **量化**：当前 FP8/FP4 为浮点参考语义，不是 DeepGEMM 级别的低精度 Cube 计算；INT8 路径已使用原生量化矩阵乘。
3. **稀疏 Attention**：已支持无效索引、Paged/INT8 Cache 和 DSA 基础调度，但尚未实现 DeepSeek 完整 DSA 元数据流水线、量化稀疏 Cache 或生产级调度优化。
4. **GDN/KDA**：直接循环和组件用于验证数学定义，未实现 FLA 的 Chunk 融合反向或上下文并行。
5. **后端**：TileLang 和 CATLASS 当前未安装，相关代码未编译、未运行，不计入 107 项通过结果。
6. **多卡**：当前验证为 HCCL 原生集合通信，不是 DeepEP-Ascend 的 UBMEM/URMA 实现，也未覆盖多节点和大规模 MoE。
7. **模型回归**：尚未把专用算子接入完整 DeepSeek、GDN 或 KDA 模型，不能由单算子通过推导端到端模型可用。
8. **交付元数据**：后续 PR 应补充固定上游 Commit、许可证复核、代表性 Shape 的性能数据、显存峰值和波动统计。

## 6. 阶段完成判定

阶段一、二的当前范围已满足正确性和集成验收。阶段四已完成算法基线、专用接口、量化参考和 HCCL 验证，但**尚不满足高性能后端、完整模型和量化硬件加速的最终验收**。后续应优先完成性能基准、完整模型接入和 TileLang/CATLASS 编译验证，再评估是否将阶段四标记为生产可用。
