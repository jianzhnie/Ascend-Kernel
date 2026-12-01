# LLM 核心算子与参考实现

本仓库在 `ascendkernel/triton/` 提供矩阵计算、Attention、归一化、GLU 激活、RoPE、Loss、MoE 和 Causal Conv1D 的 Ascend 实现，公开训练接口均支持自动微分。实现以 Triton-Ascend 为主，MoE 使用 NPU 原生 Gather，FlashAttention dQ 采用 Triton 分块反向，dK/dV 采用按 Head 的 FP32 重算基线。它们用于学习、数值验证和后续调优，不等同于官方融合算子的全部功能或性能。

## 本仓库接口

| 算子 | 公共函数 | 输入契约 |
| --- | --- | --- |
| GEMM | `ascendkernel.triton.gemm(left, right)` | 连续 `[M,K] @ [K,N]`，FP32 累加 |
| Grouped GEMM | `grouped_gemm(left, right, group_row_counts)` | 打包 `[sum(M),K]`、`[G,K,N]` 和 int64 每组行数，支持空分组 |
| FlashAttention | `flash_attention(query, key, value, scale, is_causal)` | BSHD，FP32 在线 Softmax，支持 MHA/GQA/MQA、独立 V 维度和右对齐 Decode 因果掩码 |
| RMSNorm | `rms_norm(hidden_states, weight, epsilon)` | 对最后一维归一化，FP32 中间计算，支持输入和权重梯度 |
| 无权重 RMSNorm | `rms_norm_without_weight(hidden_states, epsilon)` | 无学习缩放的前向与输入梯度 |
| Add+RMSNorm | `add_rms_norm(hidden_states, residual, weight, epsilon)` | 返回归一化结果和新 Residual，支持双输出梯度 |
| L2Norm | `l2_norm(hidden_states, epsilon)` | 按最后一维 L2 范数归一化，支持反向 |
| SwiGLU | `swiglu(hidden_states)` | 最后一维依次存放 value、gate，计算 `value * silu(gate)`，支持反向 |
| Clipped SwiGLU | `clipped_swiglu(hidden_states, limit, alpha, bias)` | Gate 上界截断、Value 双侧截断，支持反向 |
| RoPE | `rotary_position_embedding(hidden_states, cosine, sine, interleaved, rotary_dimension)` | BSHD 和 `[S, rotary_dimension]` 旋转表，支持 half-split、interleaved、Partial RoPE 和反向 |
| Q/K RoPE | `rotary_position_embedding_qk(query, key, cosine, sine, interleaved, rotary_dimension)` | 对 Q/K 应用同一旋转表，保留两者梯度 |
| Inplace RoPE | `rotary_position_embedding_inplace(...)`、`rotary_position_embedding_qk_inplace(...)` | 原位修改并返回同一输入；训练输入须符合 PyTorch 原位自动微分约束 |
| AdamW | `adamw_update(parameters, gradients, first_moments, second_moments, step, ...)` | 单 Kernel 原位更新参数和 FP32 状态，支持解耦权重衰减与 Maximize |

| Dropout+Add+RMSNorm | `dropout_add_rms_norm(hidden_states, residual, weight, dropout_probability, epsilon)` | Dropout、Residual 和 RMSNorm 融合，保存 Mask 用于反向 |
| Gated RMSNorm | `gated_rms_norm(hidden_states, gate, weight, epsilon)` | RMSNorm 后乘 SiLU Gate，支持反向 |
| LayerNorm | `layer_norm(hidden_states, weight, bias, epsilon)` | FP32 均值和方差，支持输入、权重和 Bias 梯度 |
| Softmax | `softmax(hidden_states)` | 最后一维 Softmax，支持反向 |
| CrossEntropy | `cross_entropy(logits, labels, ignore_index, reduction)` | 支持 Ignore Index 及 none/mean/sum |
| FLCE | `fused_linear_cross_entropy(hidden_states, weight, labels, vocabulary_tile_size, ignore_index, reduction)` | 词表分块计算，避免完整 Logits 常驻 |
| CCE | `chunk_cross_entropy(hidden_states, weight, labels, row_chunk_size, vocabulary_tile_size, ignore_index, reduction)` | 行与词表二级分块，前后向共享 FLCE 数值路径 |
| MoE Permute | `moe_token_permute(hidden_states, topk_indices, num_experts)` | 返回专家重排、排序索引和每组行数 |
| MoE Unpermute | `moe_token_unpermute(permuted_states, sorted_indices, topk, topk_weights)` | 恢复 Token 顺序并按路由权重合并 |
| Causal Conv1D | `causal_conv1d(hidden_states, weight, bias, residual, activate)` | BTD 深度因果卷积，支持输入、权重、Bias 和 Residual 梯度 |
| Conv1D Update | `causal_conv1d_update(hidden_states, conv_state, weight, bias, activate)` | BDT 单步 Decode，返回输出和新状态 |

上述接口均要求输入位于同一 Ascend NPU，数据类型为 FP16、BF16 或 FP32，主要张量连续；输出为新分配张量，不修改输入。另已提供量化、Packed Varlen、Paged KV Cache 和推理辅助接口，但其融合程度与性能边界不同，详见交付记录。当前未提供自动调优。

## 昇腾官方资料

- [TorchNPU 自定义 API 总览](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu.md)：查询各 CANN/TorchNPU 版本的接口约束。
- [torch_npu.npu_grouped_matmul](https://www.hiascend.com/document/detail/en/Pytorch/2600/apiref/torchnpuCustomapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_grouped_matmul.md)：M 轴和 K 轴分组、累积分组列表及量化语义。
- [torch_npu.npu_incre_flash_attention](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_incre_flash_attention.md)：增量 Attention、GQA、Mask 和 Paged KV Cache。
- [torch_npu.npu_fusion_attention](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_fused_attention_score.md)：训练与 Prefill 场景的融合 Attention。
- [torch_npu.npu_rms_norm](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/(beta)torch_npu-npu_rms_norm.md)：官方 RMSNorm 数学定义及 rstd 返回值。
- [torch_npu.npu_rotary_mul](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_rotary_mul.md)：half、interleave 等 RoPE 布局定义。
- [torch_npu.npu_swiglu](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_swiglu.md)：官方 SwiGLU 接口。
- [Ascend C Matmul 示例](https://gitee.com/ascend/samples/tree/master/operator/ascendc/0_introduction/11_matmul_kernellaunch)：Cube 计算、Tiling 和 Kernel Launch。
- [Ascend C Group Matmul 最佳实践](https://gitee.com/ascend/samples/tree/master/operator/ascendc/4_best_practices/6_group_matmul)：M 轴分组与 per-token 量化实现。

## DeepSeek 与通用开源实现

- [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend)：DeepSeek 面向昇腾 NPU 的矩阵乘库，可作为 GEMM、Grouped GEMM 和 Ascend 950 优化的直接参考。
- [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)：说明 contiguous 和 masked 两种 Grouped GEMM 布局，以及 FP8 细粒度缩放设计；原始 CUDA 实现不能直接运行于昇腾。
- [FlashMLA](https://github.com/deepseek-ai/FlashMLA)：DeepSeek 的 MLA/稀疏 Attention，包含 Ascend 950 实现及 Norm、RoPE、Attention 融合案例；其接口和数据布局不同于本仓库的通用 BSHD Attention。
- [Triton Fused Attention 教程](https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py)：FlashAttention 2 的在线 Softmax 和分块计算参考。
- [Triton-Ascend](https://github.com/triton-lang/triton-ascend)：昇腾 Triton 编译器及环境配置。
- [FlashAttention](https://github.com/Dao-AILab/flash-attention)：FlashAttention 系列算法与 CUDA 实现。
- [vLLM Ascend](https://github.com/vllm-project/vllm-ascend)：生产推理中昇腾融合算子和模型接入方式。

## 数值与性能验证

NPU 测试使用独立的 PyTorch FP32 参考计算，覆盖 FP16/BF16/FP32、非整块维度、空分组、GQA/MQA、单 Token Decode 和两种 RoPE 布局。Triton-Ascend 3.2 与 ATen 2.14 组合需要通过仓库脚本让启动器使用 C++20：

```bash
export CC="$PWD/scripts/triton_cxx20_compiler.sh"
pytest -m npu
python examples/core_kernels.py
python examples/normalization_activation.py
python examples/loss_moe_attention.py
```

基准脚本通过公共包装函数测量，先预热，再在每次计时后同步 NPU，报告中位耗时：

```bash
python benchmarks/triton_kernels.py gemm --dtype bfloat16 --warmup 10 --iterations 30
python benchmarks/triton_kernels.py grouped_gemm --dtype bfloat16
python benchmarks/triton_kernels.py flash_attention --dtype bfloat16
python benchmarks/triton_kernels.py rms_norm --dtype bfloat16
python benchmarks/triton_kernels.py swiglu --dtype bfloat16
python benchmarks/triton_kernels.py rope --dtype bfloat16
```

不同 TorchNPU、CANN 和 Triton-Ascend 版本支持的指令及最优块大小可能不同。在目标设备上完成数值验证后，再针对设备调整块大小、流水级数和调度参数。


## 阶段四接口

阶段四新增 Lightning Indexer 前向及梯度、Sparse Shared-KV/MLA、Packed Varlen Sparse Attention、INT8 Paged DSA Decode、GDN/KDA、Sinkhorn/mHC、Engram、INT8/FP8/FP4 和 HCCL 接口。FP8/FP4 当前为浮点量化参考路径；TileLang 与 CATLASS 后端尚未编译验证。接口、验证结果和限制见[阶段交付记录](stage_four_delivery.md)。
