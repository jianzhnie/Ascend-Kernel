# 算子接口与布局

[矩阵布局](#gemm-的权重布局) · [后端选择](#选择后端) · [训练与通信](#训练与通信) · [Triton 接口](#triton-接口)

## GEMM 的权重布局

同样是矩阵乘法，调用前先确认右侧矩阵的布局。以下三种接口均返回 `[M,N]`。

| 接口 | 左侧输入 | 右侧输入 | 计算 |
| --- | --- | --- | --- |
| [ascendkernel.api.gemm](../../ascendkernel/api/gemm.py) | `[M,K]` | 权重 `[N,K]` | `input @ weight.T` |
| [ascendkernel.raw_torch.gemm](../../ascendkernel/raw_torch/) | `[M,K]` | 矩阵 `[K,N]` | `left @ right` |
| [ascendkernel.triton.gemm](../../ascendkernel/triton/matmul.py) | `[M,K]` | 矩阵 `[K,N]` | `left @ right` |

统一 GEMM 接口要求两个输入为同一设备上的连续 BF16 张量。以下示例用非方阵在 CPU 上验证布局和输出形状。

```python
import torch
from ascendkernel import raw_torch
from ascendkernel.api import gemm

states = torch.randn(3, 8, dtype=torch.bfloat16)
weight = torch.randn(5, 8, dtype=torch.bfloat16)
output = gemm(states, weight, backend="reference")
baseline = raw_torch.gemm(states, weight.T.contiguous())
assert output.shape == (3, 5)
torch.testing.assert_close(output, baseline)
```

## 选择后端

[后端选择逻辑](../../ascendkernel/core/dispatch/gemm.py) 在 CPU 上默认使用高精度 Reference，在 NPU 上优先使用 CANN。显式指定 `backend="native", strict=True` 时，Native 不可用会直接报错。允许回退到 CANN 时才使用 `strict=False`。

| 统一接口 | 适用场景 |
| --- | --- |
| [gemm](../../ascendkernel/api/gemm.py) | 单个稠密矩阵乘法 |
| [grouped_gemm](../../ascendkernel/api/grouped_gemm.py) | 在 M 维按专家分组，允许空组 |
| [k_grouped_gemm](../../ascendkernel/api/k_grouped_gemm.py) | 权重为 `[experts,max_K,N]`，仅前 `K_e` 行有效，剩余位置的权重梯度为零 |
| [masked_grouped_gemm](../../ascendkernel/api/masked_grouped_gemm.py) | 每组指定有效行数，填充行不参与计算和梯度 |

这四个接口均覆盖 BF16 前向、输入梯度和权重梯度。直接使用后端接口时，请对照[Triton 接口表](#triton-接口)检查布局、精度与原位修改约定。

## 训练与通信

- [DSA](../../ascendkernel/api/dsa.py) 提供 Score-TopK 和 Sparse MLA 的组合，在固定索引下支持 Q、K 和权重梯度。
- [HCCL 通算重叠](../../ascendkernel/core/distributed/collectives.py) 通过 `all_reduce_gemm_overlap_train` 支持前向、局部输入梯度及跨 Rank 的权重梯度归约。
- [910C 实施记录](../plans/ascend_910c.md) 说明 ND 连续布局、NZ 限制、INT8 QuantMatmul 和 FP8/FP4 量化再反量化参考路径的验证范围。不同形状的后端性能需分别测量。

## Triton 接口

从 [ascendkernel.triton](../../ascendkernel/triton/__init__.py) 导入以下函数。浮点数据、离散索引与量化码有各自的类型约束。需要原位更新时，先确认接口是否允许修改输入，以及反向传播是否需要保留原值。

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
| Inplace RoPE | `rotary_position_embedding_inplace(...)`、`rotary_position_embedding_qk_inplace(...)` | 原位修改并返回同一输入。训练输入须符合 PyTorch 原位自动微分约束 |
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

[注意力与缓存](../../ascendkernel/triton/kv_cache.py)、[稀疏注意力](../../ascendkernel/triton/sparse_attention.py)和[线性注意力](../../ascendkernel/triton/linear_attention.py)还有针对不同布局的专用入口。查阅[测试目录](../../tests/triton/)可核对每个入口支持的形状、反向与异常分支。

## 昇腾接口资料

- [TorchNPU 自定义 API 总览](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu.md)
- [torch_npu.npu_grouped_matmul](https://www.hiascend.com/document/detail/en/Pytorch/2600/apiref/torchnpuCustomapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_grouped_matmul.md)
- [torch_npu.npu_incre_flash_attention](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_incre_flash_attention.md)
- [torch_npu.npu_fusion_attention](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_fused_attention_score.md)
- [torch_npu.npu_rms_norm](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/%28beta%29torch_npu-npu_rms_norm.md)
- [torch_npu.npu_rotary_mul](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_rotary_mul.md)
- [torch_npu.npu_swiglu](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_swiglu.md)
- [Ascend C Matmul 示例](https://gitee.com/ascend/samples/tree/master/operator/ascendc/0_introduction/11_matmul_kernellaunch)
- [Ascend C Group Matmul 最佳实践](https://gitee.com/ascend/samples/tree/master/operator/ascendc/4_best_practices/6_group_matmul)

## DeepSeek 与通用开源实现

- [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend)
- [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)
- [FlashMLA](https://github.com/deepseek-ai/FlashMLA)
- [Triton Fused Attention 教程](https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py)
- [Triton-Ascend](https://github.com/triton-lang/triton-ascend)
- [FlashAttention](https://github.com/Dao-AILab/flash-attention)
- [vLLM Ascend](https://github.com/vllm-project/vllm-ascend)

历史资料可查[接口原表与示例](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/developer_reference/operator_references.md)和 [910C 移植记录](../plans/ascend_910c.md)。
