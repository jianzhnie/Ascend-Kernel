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

已实现 LayerNorm、Softmax、RMSNorm、无权重 RMSNorm、Dropout+Add+RMSNorm、Gated RMSNorm、CrossEntropy、词表分块 FLCE、行×词表二级分块 CCE、MoE Permute/Unpermute、Causal Conv1D、Decode State Update 和融合 AdamW 状态更新。RoPE 同时提供 Out-of-place 与 Inplace 接口。GEMM、Grouped GEMM、FlashAttention 已接入 autograd。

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
| Lightning Indexer | `lightning_indexer_score`、`build_sparse_indices` | Triton 前向及 dQ/dK/dWeight 已验证 |
| Sparse Attention | `sparse_shared_kv_attention`、`sparse_mla`、`varlen_sparse_attention`、`dsa_prefill`、`dsa_decode`、`quantized_dsa_decode` | 已验证局部变长索引、无效索引、逐 Query 调度、梯度及 INT8 Paged Decode |
| Paged KV Cache | `read_paged_kv_cache`、`write_paged_kv_cache`、`paged_attention` | 已验证非连续页和有效长度 |
| Quantized KV Cache | `quantize_paged_kv_cache`、`dequantize_paged_kv_cache` | INT8 已验证 |
| GDN/KDA | `chunk_local_cumsum`、`solve_tril`、`chunk_gated_delta_rule`、`kda_recurrence`、`varlen_gated_delta_rule` | 向量化分块 State 更新、空序列和跨调用初始/最终 State 已验证，未实现 FLA 单 Kernel 融合 |
| Linear Attention | `chunk_scaled_dot_kkt`、`wy_fast`、`chunk_delta_h`、`chunk_o`、`gla_recurrence`、`retention_recurrence`、`rwkv_time_mix` | 已验证的组件和循环基线 |
| mHC | `sinkhorn`、`mhc_pre_sinkhorn_premix`、`mhc_post` | Sinkhorn 小矩阵和 mHC Post 使用 Triton 前向，反向及全部输入梯度已验证 |
| Engram | `engram_gate` | 已验证，RMSNorm 和 signed-root gate |
| INT8 | `quantize_int8`、`int8_gemm` | 原生 NPU 量化矩阵乘已验证 |
| FP8/FP4 | `quantize_fp8`、`quantize_fp4`、`fp8_gemm`、`fp4_gemm`、`quantized_flash_attention` | 浮点量化—反量化参考路径，不声明低精度硬件加速 |
| HCCL | AllReduce、AllGather、ReduceScatter、AllToAll | 双卡已验证 |
| 通信与 GEMM | `all_reduce_gemm_overlap` | 独立 HCCL Stream 分块重叠前向已实现；当前设备被其他任务占满，尚未完成运行验证 |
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
| 全量单卡测试 | **120 项通过** |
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

全部公共基准使用同一入口进行预热 10 次、迭代 30 次的前向测量，每次迭代后同步 NPU。结果为 BF16 中位耗时，Shape 与优化前保持一致，仅用于记录当前设备和软件栈的相对变化。

| 接口 | 优化前 | 优化后 | PyTorch eager 参考 |
| --- | ---: | ---: | ---: |
| GEMM：M=N=K=1024 | 0.217 ms | 0.127 ms | 0.044 ms |
| Grouped GEMM：8 组，总行数 1024、K=N=512 | 0.619 ms | 0.507 ms | 0.234 ms |
| FlashAttention：B=4、S=512、H=16、D=64 | 3.122 ms | 0.372 ms | 0.221 ms |
| RMSNorm：4096×1024 | 0.431 ms | 0.138 ms | 0.160 ms |
| SwiGLU：4096×2048 | 0.251 ms | 0.113 ms | 0.084 ms |
| RoPE：B=4、S=512、H=16、D=64 | 2.550 ms | 0.258 ms | 0.131 ms |
| CCE：1024×512，词表 16384，行块 256、词表块 4096 | 5.333 ms | 5.360 ms | 0.434 ms |
| Lightning Indexer：B=4、S=512、H=16、P=2048、D=64 | 19.901 ms | 1.116 ms | 1.973 ms |
| Sinkhorn：1024 个 16×16 矩阵、20 次迭代 | 0.379 ms | 0.387 ms | 1.637 ms |
| mHC Post：B=64、N=16、H=4、D=256 | 0.419 ms | 0.137 ms | 0.155 ms |
| Sparse MLA：B=4、S=128、H=8、K=512、P=64、D=64 | 3.464 ms | 1.768 ms | 0.521 ms |

FlashAttention 使用 256×64 长序列分块和 64×64 短序列分块，并跳过无效 causal Block；Indexer 使用 128×128 分块；RMSNorm 每 Program 处理 16 行；SwiGLU 使用 32×256 行列分块；RoPE 使用 Batch×Sequence 调度；mHC Post 每 Program 处理四个外层输入的全部 Stream；Sparse MLA 合并全 Batch、全 Head 的 Gather 和 Attention 调用。超过 UB 容量的配置、编译不稳定路径和性能回退配置均未保留。

Indexer、RMSNorm、Sinkhorn、mHC Post 在当前 Shape 下快于 eager；FlashAttention、GEMM、Grouped GEMM、SwiGLU、RoPE、CCE 和 Sparse MLA 仍慢于 eager，尚未实现全面超越。CCE 的当前目标是限制 Logits 显存，性能对比不代表整词表物化方案具有相同显存约束。

## 4. 交付标准核对

| 标准 | 当前证据 | 状态 |
| --- | --- | --- |
| 来源可追溯 | 路线图和本文包含上游文件链接；实现时仍需在 PR 中固定 Commit | 部分完成 |
| 接口可审查 | 公共函数明确 Shape、Dtype、Layout、设备和原位约束 | 已完成当前接口 |
| 正确性可复现 | 独立 PyTorch 参考、120 项单卡测试、双卡测试和示例命令 | 已完成当前范围 |
| 性能可比较 | 十一个公共接口均有同 Shape 的优化前后与 eager 对照，预热 10 次、迭代 30 次并同步 | Indexer、RMSNorm、Sinkhorn、mHC Post 当前 Shape 超过 eager，其余路径待优化 |
| 集成可使用 | 统一公开导入、四个单卡示例和一个分布式示例 | 已完成 |
| 状态不夸大 | FP8/FP4、TileLang、CATLASS、Chunk 融合分别标明参考或未验证 | 已完成 |
| 许可证 | 保留源文件版权要求，复制代码前需复核具体文件许可证和 NOTICE | 合入前必查 |

## 5. 未覆盖项与后续工作

1. **性能**：主要 Triton Kernel 已完成一轮分块和内存访问优化，但多数接口仍慢于 eager；RoPE、CCE、Grouped GEMM 和 Sparse MLA 是后续重点，尚未建立覆盖多 Shape 的自动调优和性能回归门禁。
2. **量化**：当前 FP8/FP4 为浮点参考语义，不是 DeepGEMM 级别的低精度 Cube 计算；INT8 路径已使用原生量化矩阵乘。
3. **稀疏 Attention**：已支持无效索引、Packed Varlen、Paged/INT8 Cache 和 DSA 基础调度，但尚未实现 DeepSeek 完整 DSA 元数据流水线、融合量化稀疏 Decode 或生产级调度优化。
4. **GDN/KDA**：已完成向量化分块和 Packed Varlen State，但仍有时间步循环，未实现 FLA 的单 Kernel Chunk 融合反向或上下文并行。
5. **后端**：TileLang 和 CATLASS 当前未安装，相关代码未编译、未运行，不计入 120 项通过结果。
6. **多卡**：此前已验证 HCCL 原生集合通信；新增 AllReduce+GEMM 分块重叠因其他 Python 进程占满 8 卡而未能运行。当前不包含 DeepEP-Ascend 的 UBMEM/URMA、多节点或大规模 MoE 验证。
7. **模型回归**：尚未把专用算子接入完整 DeepSeek、GDN 或 KDA 模型，不能由单算子通过推导端到端模型可用。
8. **交付元数据**：后续 PR 应补充固定上游 Commit、许可证复核、代表性 Shape 的性能数据、显存峰值和波动统计。

## 6. 阶段完成判定

阶段一、二的当前范围已满足正确性和集成验收。阶段四已完成算法基线、专用接口、量化参考和 HCCL 验证，但**尚不满足高性能后端、完整模型和量化硬件加速的最终验收**。后续应优先完成性能基准、完整模型接入和 TileLang/CATLASS 编译验证，再评估是否将阶段四标记为生产可用。
