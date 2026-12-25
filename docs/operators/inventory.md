# LLM 算子清单

按[原始清单](https://chatgpt.com/share/6b2dca5a-e5f0-83ea-96c4-ae28025d959e)保留 19 个类别与 61 个融合编号。先用类别找到测试组，再按编号查找场景名。场景名可以直接传给 `benchmarks.raw_torch --operator`。

[基线契约和全部场景](raw_torch.md) · [统一接口](api.md) · [五方配对范围](backends.md)

## 按类别定位

“范围”列保留原清单的候选变体。末列给出最相关的 `--suite`，具体已实现的场景以[可运行索引](raw_torch.md#场景索引)为准。数学等价的 PyTorch 组合也能作为参考，是否有独立设备内核需按后端核对。

| 类别与原文章节 | 范围 | 测试组 |
| --- | --- | --- |
| 矩阵 §3 | GEMM、Linear、GEMV、Small-M、BMM、Strided Batched GEMM、Grouped GEMM、Split-K、Sparse / Block Sparse GEMM、Scaled、Weight-only、Epilogue、Matrix Transpose | core · fusion |
| 归一化 §4 | LayerNorm、RMSNorm、L2 Norm、QK Norm、GroupNorm、Gemma RMSNorm、残差与量化变体 | core · tensor |
| 激活 §5 | ReLU、Squared ReLU、精确及近似 GELU、SiLU/Swish、Sigmoid、Tanh、SwiGLU、GeGLU | core · tensor |
| 逐元素 §5.3 | Add、Sub、Mul、Div、Pow、Exp、Log、Sqrt、Rsqrt、Sin、Cos、Equal、Greater、Less、Where、MaskedFill、Clamp、Cast、Bitcast、Pack、Unpack、Uniform、Normal、Bernoulli、Dropout | tensor |
| 归约 §5.3 | Sum、Mean、Max、Min、Prod、Norm、ArgMax、ArgMin、TopK、CumSum、CumProd、Scan | tensor |
| 概率 §6 | Softmax、Online Softmax、LogSoftmax、LogSumExp | tensor · core |
| 位置 §6 | RoPE、Partial、Interleaved、Non-interleaved、Q/K RoPE、ALiBi、Relative Position Bias | core · fusion |
| 注意力 §7.1–7.4 | SDPA、Scale、Causal/显式 Mask、QKᵀ、PV、MHA、MQA、GQA、MLA、FlashAttention 1–4、FlashMLA、Flash-Decoding、PagedAttention、Prefill、Decode | core · sparse |
| 稀疏与状态 §7.5–7.6 | Sliding Window、Block Sparse、Global + Local、Native Sparse Attention、DSA/SMLA、Lightning Indexer、TopK、Sparse KV Gather、Sparse MLA、Chunk Linear Attention、Fused Recurrent、GLA、Delta Rule、Gated DeltaNet、KDA、Mamba Selective Scan、Causal Conv1D、State Cache Update | sparse · sequence |
| 查表与新架构 §9 | Embedding、EmbeddingBag、Gather、ScatterAdd 反向。Engram 的 N-gram Hash、Hash Lookup、Dedup/Unique、Distributed Lookup、Projection GEMM、Gating、Depthwise Causal Conv。mHC 的 Prenorm GEMM、Mixing Matrix Generation、Sinkhorn、Pre/Post Mix、Residual Mix 及反向 | core · sequence |
| 布局 §1、5、9 | Reshape、Transpose、Contiguous、Concat、Split、Permute、Scatter、ScatterUpdate、ScatterAdd | tensor · core |
| MoE §8 | Router GEMM、Softmax/Sigmoid、TopK、Grouped TopK、Expert Bias Add、Routing Weight Normalize、Histogram/Bincount、Prefix Sum、Auxiliary Loss、Token Permute/Unpermute、Dispatch、Grouped GEMM 1、SwiGLU、Grouped GEMM 2、Combine、Weighted Reduce、动态负载均衡、MegaMoE | expert · distributed |
| 量化 §10 | Amax、Scale Compute、Static/Dynamic Quant、Dequantize、Per-Tensor/Channel/Token/Block Quant、Pack/Unpack、Scaled / Quantized Grouped GEMM、Weight-only、Quantized Attention、KV Cache Quant、Quantize + Transpose | quantization |
| 缓存 §12.1–12.2 | Reshape and Cache、KV Write、Append、Block Table Lookup、Paged KV Gather、Quantize/Dequantize、Cache Copy/Block Copy/Swap、Prefix Cache、MLA Cache、State Cache | cache |
| 采样 §12.3 | Temperature、ArgMax、TopK、TopP、MinP、Softmax/Renormalize、Multinomial、Gumbel Max、Repetition Penalty、Logit Bias、Grammar Mask、Rejection Sampling、Tree Attention、Speculative Verify | sampling |
| 损失与反向 §11.1–11.4 | CrossEntropy、NLL、Fused Linear CE、Cut Cross Entropy、Vocab Parallel CE、LogSoftmax、Selective LogSoftmax、Linear LogProb、KL/JS Divergence、DPO、PPO Clipped、GRPO、Entropy、Masked Reduction、MTP、Distillation | objective · core |
| 优化器 §11.5 | Adam/AdamW、SGD、Momentum、Weight Decay、Adafactor、Muon、Newton-Schulz、Multi-tensor Apply、Gradient Norm、Clipping、Unscale、Check Inf/NaN | optimizer |
| 通信 §13 | AllReduce、AllGather、ReduceScatter、AllToAll、Broadcast、Reduce、Send、Recv、Barrier。组合包括 AllGather→GEMM、GEMM→ReduceScatter/AllReduce、AllToAll→Grouped GEMM、Grouped GEMM→Combine、Dispatch→Expert FFN→Combine、KV Exchange→Attention、Gradient GEMM→Reduction、Quantize→Communication | distributed |
| 融合 §14 | 向量、矩阵后处理、复合算子、通算融合、Megakernel | fusion · 见下表 |

## 融合编号与实测

例如 A08 对应 `qk_norm_rope`。先在 CPU 上检查边界输入，再按[基准说明](../../benchmarks/README.md)选择可配对的 NPU 后端。

```bash
python -m benchmarks.raw_torch --device cpu --profile boundary --operator qk_norm_rope --dtype float32
```

以下数字来自 PyTorch 基线在 Ascend910_9392 上的历史测量，单位为微秒。每项采用 standard 输入、种子 2026、预热 10 次、测量 50 次。不同场景的形状和运算量可能不同，请在同一行内对照。

同一编号下的空白行表示另一种实现。† 表示取两个 Rank 各自 P50 中的较大值。E03 同时给出本地模拟和真实分片。C02、D12 等场景测量 eager 组合，不能由表中延迟推断单内核融合性能。

### A 组 · 向量与归一化

| 编号 | 目标 | 场景 | FP16 P50 | BF16 P50 | FP32 P50 |
| --- | --- | --- | ---: | ---: | ---: |
| A01 | Fused Add RMSNorm | `add_rms_norm` | 263.44 | 249.18 | 163.26 |
| A02 | Fused Add LayerNorm | `add_layer_norm` | 313.97 | 305.39 | 209.00 |
| A03 | Bias Dropout Add | `bias_dropout_add` | 186.46 | 185.12 | 149.83 |
| A04 | Dropout Add Norm | `dropout_add_norm` | 440.44 | 446.43 | 307.49 |
| A05 | RMSNorm Quant | `rms_norm_quant` | 584.66 | 576.44 | 527.12 |
| A06 | Add RMSNorm Quant | `add_rms_norm_quant` | 650.24 | 636.31 | 556.76 |
| A07 | QK Norm | `qk_norm` | 361.29 | 360.26 | 256.21 |
| A08 | QK Norm RoPE | `qk_norm_rope` | 765.09 | 746.11 | 531.52 |
| A09 | Fused RoPE | `qk_rope` | 431.90 | 430.95 | 294.28 |
| A10 | Fused SwiGLU | `swiglu` | 135.05 | 126.55 | 95.61 |
| A11 | Fused GeGLU | `geglu` | 197.31 | 187.58 | 144.55 |
| A12 | SwiGLU Quant | `swiglu_quant` | 558.26 | 553.95 | 515.85 |
| A13 | SwiGLU Backward | `swiglu_backward` | 419.61 | 417.42 | 313.07 |

### B 组 · 矩阵与后处理

| 编号 | 目标 | 场景 | FP16 P50 | BF16 P50 | FP32 P50 |
| --- | --- | --- | ---: | ---: | ---: |
| B01 | GEMM Bias | `gemm_bias` | 102.59 | 100.49 | 61.85 |
| B02 | GEMM GELU | `gemm_gelu` | 171.05 | 166.17 | 134.02 |
| B03 | GEMM SiLU | `gemm_silu` | 88.86 | 81.92 | 65.34 |
| B04 | GEMM SwiGLU | `gemm_swiglu` | 144.44 | 145.71 | 118.82 |
| B05 | QKV Projection | `qkv_projection` | 87.01 | 85.25 | 85.88 |
| B06 | Gate-Up Projection | `gate_up_projection` | 82.33 | 82.09 | 82.48 |
| B07 | GEMM Residual | `gemm_residual` | 106.19 | 99.73 | 60.49 |
| B08 | GEMM Quant | `gemm_quant` | 455.88 | 455.52 | 428.75 |
| B09 | Dequant GEMM | `w4a16` | 319.52 | 315.80 | 298.29 |
|  |  | `w8a16` | 129.50 | 127.76 | 108.92 |
| B10 | Scaled GEMM | `w4a8` | 156.86 | 155.83 | 156.42 |
|  |  | `w8a8` | 157.16 | 156.22 | 156.20 |
| B11 | Cast Transpose | `cast_transpose` | 76.67 | 80.24 | 73.83 |
| B12 | Quant Transpose | `quant_transpose` | 463.68 | 445.69 | 433.13 |
| B13 | Norm GEMM | `norm_gemm` | 167.52 | 166.82 | 128.72 |

### C 组 · 注意力与缓存

| 编号 | 目标 | 场景 | FP16 P50 | BF16 P50 | FP32 P50 |
| --- | --- | --- | ---: | ---: | ---: |
| C01 | Fused Scale Mask Softmax | `scaled_masked_softmax` | 262.95 | 261.01 | 222.76 |
| C02 | FlashAttention | `mha` | 455.86 | 458.84 | 398.50 |
|  |  | `gqa` | 489.41 | 490.26 | 434.57 |
| C03 | FlashAttention Backward | `attention_backward` | 655.95 | 655.77 | 470.17 |
| C04 | Fused MLA | `mla` | 728.50 | 725.81 | 593.10 |
|  |  | `sparse_mla` | 997.21 | 989.82 | 957.15 |
| C05 | Fused Sparse Attention | `sparse_attention` | 803.95 | 788.76 | 721.00 |
|  |  | `dsa` | 996.42 | 975.49 | 878.51 |
| C06 | Flash Decode | `split_kv_decode` | 3539.45 | 3401.22 | 2894.25 |
| C07 | Fused Paged Attention | `paged_attention` | 968.08 | 950.41 | 885.75 |
| C08 | RoPE Cache | `rope_cache` | 636.11 | 626.67 | 496.34 |
| C09 | QK Norm RoPE Cache | `qk_norm_rope_cache` | 996.19 | 976.24 | 746.33 |
| C10 | Quantized Attention | `quantized_attention` | 1487.91 | 1457.88 | 1385.12 |
| C11 | Fused Recurrent Attention | `gla` | 6853.41 | 6709.11 | 4365.90 |
|  |  | `gated_delta` | 9511.18 | 9267.34 | 6654.82 |
|  |  | `kda` | 9439.24 | 9107.30 | 6673.52 |
| C12 | Ring Attention | `ring_attention` † | 1006.32 | 1038.40 | 919.02 |

### D 组 · 专家路由与通信

| 编号 | 目标 | 场景 | FP16 P50 | BF16 P50 | FP32 P50 |
| --- | --- | --- | ---: | ---: | ---: |
| D01 | Fused Router | `router` | 170.27 | 164.03 | 140.27 |
| D02 | Fused Grouped TopK | `grouped_topk` | 503.53 | 497.60 | 444.38 |
| D03 | Router TopK Normalize | `topk_normalize` | 156.50 | 143.94 | 113.67 |
| D04 | TopK Permute | `topk_permute` | 278.84 | 268.40 | 235.90 |
| D05 | Permute Quant | `permute_quant` | 544.42 | 539.65 | 523.20 |
| D06 | Quant Dispatch | `quant_dispatch` † | 575.02 | 577.21 | 560.29 |
| D07 | Grouped GEMM SwiGLU | `grouped_gemm_swiglu` | 317.05 | 311.49 | 279.65 |
| D08 | SwiGLU Quant Grouped GEMM | `quantized_expert_ffn` | 1554.10 | 1454.91 | 1387.70 |
| D09 | Unpermute Reduce | `unpermute_reduce` | 199.08 | 188.91 | 140.77 |
| D10 | Grouped GEMM Combine | `grouped_gemm_combine` | 260.13 | 253.95 | 217.62 |
| D11 | Fused MoE FFN | `moe_ffn` | 544.35 | 538.33 | 443.40 |
| D12 | MegaMoE | `distributed_moe` † | 696.21 | 697.37 | 638.14 |

### E 组 · 训练与采样

| 编号 | 目标 | 场景 | FP16 P50 | BF16 P50 | FP32 P50 |
| --- | --- | --- | ---: | ---: | ---: |
| E01 | Fused CrossEntropy | `cross_entropy` | 299.75 | 302.70 | 276.24 |
| E02 | Fused Linear CrossEntropy | `linear_cross_entropy` | 351.80 | 351.37 | 305.87 |
|  |  | `cut_cross_entropy` | 1735.62 | 1724.93 | 1335.42 |
| E03 | Fused Vocab Parallel CE | `vocab_parallel_ce` | 1056.76 | 1002.15 | 893.22 |
|  |  | `distributed_ce` † | 683.00 | 668.43 | 627.26 |
| E04 | Fused Linear LogProb | `linear_logprob` | 139.45 | 138.28 | 107.88 |
| E05 | Fused GRPO/PPO Loss | `grpo` | 680.61 | 649.96 | 573.31 |
|  |  | `ppo` | 358.48 | 347.38 | 298.16 |
| E06 | Fused AdamW | `adamw` | 342.35 | 322.05 | 283.53 |
| E07 | Fused Gradient Clip | `clip_gradients` | 329.68 | 312.14 | 230.66 |
| E08 | Fused Unscale Check | `unscale_check` | 200.83 | 185.64 | 156.43 |
| E09 | Fused TopK TopP | `topk_topp` | 698.63 | 696.60 | 678.61 |
| E10 | Fused Sampling | `sampling` | 803.77 | 795.15 | 781.09 |
| E11 | Fused Speculative Verify | `speculative_verify` | 570.37 | 568.34 | 567.78 |

原始资料包括[开发前的覆盖差距](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/developer_reference/llm_operator_inventory.md)和[基线测量记录](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/developer_reference/raw_torch_extended.md)。
