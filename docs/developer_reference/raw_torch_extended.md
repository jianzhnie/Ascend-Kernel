# 阶段 1B · Raw PyTorch 算子与实测

[完整清单](llm_operator_inventory.md) 中 19 类算子的参考路径涵盖 218 个单设备场景（原有 27 个，新加 191 个）和 18 个分布式场景。单设备公开入口见 [raw_torch](../../ascendkernel/raw_torch/__init__.py)，多进程入口见 [communication](../../ascendkernel/raw_torch/communication.py)。原生张量操作直接调用 PyTorch。以下场景名可传给 [Benchmark](../../benchmarks/raw_torch.py) 的 `--operator`。

## 运行与比较

在已按 [AGENTS.md](../../AGENTS.md) 获准的环境中执行。NPU 需要可用的 torch_npu，双卡使用单机两进程。分布式测试文件单独启动，整个模块共用一个通信组。每条设备启动命令都应遵守当次资源核验流程。

```bash
python -m pytest -q tests/test_raw_torch.py tests/test_raw_extended.py
torchrun --standalone --nproc-per-node=2 -m pytest -q tests/test_raw_distributed.py
OMP_NUM_THREADS=2 python -m benchmarks.raw_torch --device cpu --profile boundary --suite extended
OMP_NUM_THREADS=2 python -m benchmarks.raw_torch --device npu --suite all --output npu.jsonl
OMP_NUM_THREADS=2 python -m benchmarks.raw_torch --device npu --suite sparse --operator mla --dtype bfloat16
OMP_NUM_THREADS=2 torchrun --standalone --nproc-per-node=2 -m benchmarks.raw_torch --device npu --suite distributed --output hccl.jsonl
```

默认 `all` 包含 `core` 和 `extended`，不会自动创建通信组。使用 `distributed` 时 CPU 走 Gloo，NPU 走 HCCL。指定输出文件会覆盖同名结果，多进程时保留独立的 `hccl-rank0.jsonl`、`hccl-rank1.jsonl`。不指定文件时由 Rank 0 向标准输出写 JSONL。多卡计时包含通信等待，各 Rank 独立统计。

输入由 CPU 固定种子产生，再传入目标设备。输出按各自的 shape、dtype 和 device 检查。整数、布尔和索引结果要求完全一致。浮点以 CPU FP64 数学结果或指定的 FP32 中间舍入作对照，相对 L2 上限为 max(输出类型的 epsilon, 2e-5)。参考计算使用 SDPA、复数旋转、显式枚举、SVD、torch.optim 和独立格式转换。量化行按未舍入的最大值比率计算整数码，半步按偶数舍入。计时排除造数、校验和传输，包含中间分配、Python 循环与设备同步。标为 backward 的 SwiGLU 和 Attention 包含重建前向图的时间，gradient_gemm_reduce 计权重梯度乘法与归约。

## 接口约定

输入默认是同设备的非空 FP16、BF16、FP32 稠密张量。索引与标签用 int64，掩码用 bool。复合基线不改写调用方输入，更新类操作返回新值。切分、转置和原生布局操作可返回视图。单测覆盖边界与标准形状，包含非连续视图、奇数尾块、重复或空路由、无效掩码和状态续算。每条记录的 `dtype` 表示该轮输入设置。固定精度的状态、随机数、索引、量化码及缩放张量以 `inputs` 中的实际类型为准。

| 分组 | 主要约定与实现范围 |
| --- | --- |
| [tensor](../../validation/raw_primitives.py) | 行向量基准取 7×19 或 128×256。归约、在线 Softmax 和 GroupNorm 用 FP32。ALiBi 与相对偏置按 KV 末尾对齐。随机算子复用显式均匀样本，计时包含分布变换，排除随机源生成 |
| [fusion](../../ascendkernel/raw_torch/fusions.py) | [M,K] × [K,N] 的 Bias、Residual 和激活后处理用 FP32。多路投影权重按 [N,K] 拼接。分块稀疏乘在逻辑上屏蔽块后使用稠密 GEMM。GELU 精确路径用 erf |
| [quantization](../../ascendkernel/raw_torch/quantization.py) | INT8/4 为对称 ±127/±7，静态 Scale 必须为正且可广播。全零动态组 Scale 为 1。INT4 用低位在前的 uint8，尾部补零。FP4、FP8、TF32 和微缩放在 FP32 中模拟有限数网格。MX 用 32 元素块和二次幂 Scale，NVFP4 用 16 元素块、E4M3 Scale 和全局乘数。量化路径不承诺直通梯度 |
| [sampling](../../ascendkernel/raw_torch/sampling.py) | [B,V] 依次施加偏置、去重惩罚、语法约束、温度、TopK、TopP 与 MinP。空集合输出零质量，逆 CDF 返回 −1。推测验证接受连续前缀，再从正差分布或奖励位置采样。树以 −1 标根、父节点在前 |
| [sparse](../../ascendkernel/raw_torch/sparse.py) | BSHD 布局。负选择 ID 为填充，整行无选中项输出零。MLA 显式展开共享潜变量，位置 Key 已旋转。NSA 单步解码混合完整块均值、选中 Token 和局部窗口。FlashAttention 各代共用注意力数学参考。Split-KV 用在线最大值和分母合并 |
| [cache](../../ascendkernel/raw_torch/cache.py) | 页张量为 [页数,页长,...]。有效页号及位置需在范围内，写槽唯一，交换两侧互斥。追加由调用方提供已分配的页表。复用只计完整前缀页。分页解码按各序列有效长度生成因果掩码 |
| [sequence](../../ascendkernel/raw_torch/sequence.py) | 无归一化线性注意力、GLA、Delta、Gated Delta 和逐通道 KDA 返回结果及 FP32 末状态。Selective Scan 使用对角转移，卷积保留最近 W−1 步。Engram 采用多项式 N-gram、去重查表、RMS 点积门和深度卷积。mHC 通过扁平化预归一化投影生成门，使用 10 次 Sinkhorn 迭代 |
| [expert](../../ascendkernel/raw_torch/experts.py) | 分组选择按组内前若干项求和，偏置只影响排名，同分时小 ID 优先。按专家稳定展开，再按路由序号还原和加权。上下投影分别为 [E,D,2F]、[E,F,D]。低精度 FFN 对输入和中间激活量化再反量化 |
| [objective](../../ascendkernel/raw_torch/objectives.py) | 损失为 FP32。词表允许不等长本地分片模拟，Cut CE 在前向逐块处理，忽略 −100。GRPO 用组内总体标准差、逐 Token 裁剪、参考策略惩罚和有效 Token 均值。DPO 输入成对序列对数似然 |
| [optimizer](../../ascendkernel/raw_torch/optimizers.py) | FP32 累积更新，参数转回输入精度。Adam 步号从 1 起。Adafactor 用固定衰减、单位 RMS 裁剪和绝对步长。Muon 用 Nesterov 和五次五阶 Newton–Schulz，不做矩阵尺寸学习率调整 |
| [distributed](../../validation/raw_distributed.py) | 等长分片。分片词表 CE 用最大值、分母及目标项归约，反向取本地分片。Ring 以点对点传递 KV 后合并。MoE 每 Rank 一个专家，填充后进行两次 AllToAll，验证本地输入、路由权重和跨卡专家梯度。Barrier 无数值输出，Reduce 只校验目标 Rank |

这些实现用于验证数学语义。分页分配策略、特定模型 checkpoint 的哈希参数、通信与计算重叠、低精度硬件指令和单 Kernel 融合性能均不在这组数据中。测试入口包括[单设备](../../tests/test_raw_extended.py)与[双卡](../../tests/test_raw_distributed.py)。

## 实测与融合清单对应

Ascend910_9392，CANN 9.1.0，torch 2.14.0+cpu，torch_npu 2.14.0，OMP_NUM_THREADS=2，standard，种子 2026。每个场景先校验再预热 10 次，计时 50 次。单卡 654 条，双卡每 Rank 54 条。下表单位为微秒，组合场景各自的形状不同，不能据此计算跨算子加速比。整数排序在这版运行时由 AiCPU 执行。两项分布式 API 在当前 PyTorch 版本提示弃用，当前仍通过校验。

| 输出最大相对 L2 | FP16 设置 | BF16 设置 | FP32 设置 |
| --- | ---: | ---: | ---: |
| 单卡 | 3.199e-4 | 2.401e-3 | 3.267e-6 |
| 双卡取两端最大值 | 2.283e-4 | 1.816e-3 | 1.484e-7 |

下表按原文编号列出 61 个融合目标。一个目标可对应多个基准。带 * 的条目用双卡每端 P50 中较大的一项，其他为单卡。E03 同时覆盖本地模拟与实际分片。C02、D12 等条目测量的是 eager 等价计算。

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
| C12 | Ring Attention | `ring_attention` * | 1006.32 | 1038.40 | 919.02 |
| D01 | Fused Router | `router` | 170.27 | 164.03 | 140.27 |
| D02 | Fused Grouped TopK | `grouped_topk` | 503.53 | 497.60 | 444.38 |
| D03 | Router TopK Normalize | `topk_normalize` | 156.50 | 143.94 | 113.67 |
| D04 | TopK Permute | `topk_permute` | 278.84 | 268.40 | 235.90 |
| D05 | Permute Quant | `permute_quant` | 544.42 | 539.65 | 523.20 |
| D06 | Quant Dispatch | `quant_dispatch` * | 575.02 | 577.21 | 560.29 |
| D07 | Grouped GEMM SwiGLU | `grouped_gemm_swiglu` | 317.05 | 311.49 | 279.65 |
| D08 | SwiGLU Quant Grouped GEMM | `quantized_expert_ffn` | 1554.10 | 1454.91 | 1387.70 |
| D09 | Unpermute Reduce | `unpermute_reduce` | 199.08 | 188.91 | 140.77 |
| D10 | Grouped GEMM Combine | `grouped_gemm_combine` | 260.13 | 253.95 | 217.62 |
| D11 | Fused MoE FFN | `moe_ffn` | 544.35 | 538.33 | 443.40 |
| D12 | MegaMoE | `distributed_moe` * | 696.21 | 697.37 | 638.14 |
| E01 | Fused CrossEntropy | `cross_entropy` | 299.75 | 302.70 | 276.24 |
| E02 | Fused Linear CrossEntropy | `linear_cross_entropy` | 351.80 | 351.37 | 305.87 |
|  |  | `cut_cross_entropy` | 1735.62 | 1724.93 | 1335.42 |
| E03 | Fused Vocab Parallel CE | `vocab_parallel_ce` | 1056.76 | 1002.15 | 893.22 |
|  |  | `distributed_ce` * | 683.00 | 668.43 | 627.26 |
| E04 | Fused Linear LogProb | `linear_logprob` | 139.45 | 138.28 | 107.88 |
| E05 | Fused GRPO/PPO Loss | `grpo` | 680.61 | 649.96 | 573.31 |
|  |  | `ppo` | 358.48 | 347.38 | 298.16 |
| E06 | Fused AdamW | `adamw` | 342.35 | 322.05 | 283.53 |
| E07 | Fused Gradient Clip | `clip_gradients` | 329.68 | 312.14 | 230.66 |
| E08 | Fused Unscale Check | `unscale_check` | 200.83 | 185.64 | 156.43 |
| E09 | Fused TopK TopP | `topk_topp` | 698.63 | 696.60 | 678.61 |
| E10 | Fused Sampling | `sampling` | 803.77 | 795.15 | 781.09 |
| E11 | Fused Speculative Verify | `speculative_verify` | 570.37 | 568.34 | 567.78 |

## 场景索引

以分组名选择 `--suite`，再按场景名选择 `--operator`。

| 分组 | 数量 | 场景 |
| --- | ---: | --- |
| core | 27 | `gemm`、`gemv`、`linear`、`bmm`、`grouped_gemm`、`rms_norm`、`add_rms_norm`、`l2_norm`、`layer_norm`、`swiglu`、`geglu`、`softmax`、`scaled_masked_softmax`、`sum`、`transpose_copy`、`embedding`、`gather`、`scatter`、`selective_log_softmax`、`cross_entropy`、`linear_cross_entropy`、`moe_topk_route`、`rope`、`qk_norm_rope`、`mha`、`gqa`、`mqa_decode` |
| tensor | 59 | `relu`、`squared_relu`、`gelu`、`gelu_tanh`、`silu`、`sigmoid`、`tanh`、`exp`、`sin`、`cos`、`pow`、`clamp`、`cast`、`log_softmax`、`logsumexp`、`online_softmax`、`mean`、`norm`、`max`、`min`、`argmax`、`argmin`、`topk`、`cumsum`、`scan_exclusive`、`reshape`、`transpose`、`contiguous`、`split`、`log`、`sqrt`、`rsqrt`、`add`、`sub`、`mul`、`equal`、`greater`、`less`、`concat`、`div`、`where`、`masked_fill`、`bitcast`、`prod`、`cumprod`、`permute`、`group_norm`、`scatter_add`、`embedding_bag`、`uniform`、`normal`、`bernoulli`、`dropout`、`gemma_rms_norm`、`add_layer_norm`、`bias_dropout_add`、`dropout_add_norm`、`alibi`、`relative_position_bias` |
| fusion | 18 | `small_m_gemm`、`split_k_gemm`、`strided_bmm`、`sparse_gemm`、`block_sparse_gemm`、`gemm_bias`、`gemm_gelu`、`gemm_silu`、`gemm_residual`、`norm_gemm`、`cast_transpose`、`qkv_projection`、`gate_up_projection`、`gemm_swiglu`、`swiglu_backward`、`qk_norm`、`qk_rope`、`attention_backward` |
| quantization | 28 | `amax`、`dynamic_quant`、`static_quant`、`per_tensor_quant`、`per_channel_quant`、`block_quant`、`block_dequant`、`dequantize`、`quant_transpose`、`int4`、`pack_int4`、`unpack_int4`、`w4a16`、`w8a16`、`w8a8`、`w4a8`、`quantized_grouped_gemm`、`e2m1`、`e4m3`、`e5m2`、`tf32`、`mxfp8`、`mxfp4`、`nvfp4`、`rms_norm_quant`、`add_rms_norm_quant`、`swiglu_quant`、`gemm_quant` |
| sampling | 10 | `temperature`、`repetition_bias_grammar`、`topk_topp`、`min_p`、`top_p`、`multinomial`、`sampling`、`gumbel_max`、`speculative_verify`、`tree_mask` |
| sparse | 13 | `sliding_window`、`global_local`、`block_sparse_attention`、`tree_attention`、`lightning_indexer`、`sparse_kv_gather`、`sparse_attention`、`dsa`、`mla`、`sparse_mla`、`native_sparse_attention`、`split_kv_decode`、`quantized_attention` |
| cache | 11 | `block_table_lookup`、`paged_gather`、`paged_attention`、`block_copy`、`block_swap`、`prefix_cache`、`cache_write`、`cache_append`、`mla_cache`、`rope_cache`、`qk_norm_rope_cache` |
| sequence | 14 | `chunk_linear_attention`、`linear_attention`、`gla`、`delta_rule`、`gated_delta`、`kda`、`selective_scan`、`causal_conv`、`ngram_hash`、`unique_lookup`、`engram`、`sinkhorn`、`mhc_pre`、`mhc_post` |
| expert | 14 | `router`、`grouped_topk`、`topk_normalize`、`expert_load`、`balance_loss`、`balance_bias`、`permute_tokens`、`topk_permute`、`permute_quant`、`unpermute_reduce`、`moe_ffn`、`grouped_gemm_swiglu`、`grouped_gemm_combine`、`quantized_expert_ffn` |
| objective | 14 | `linear_logprob`、`nll`、`cut_cross_entropy`、`vocab_parallel_ce`、`entropy`、`kl_divergence`、`js_divergence`、`distillation`、`mtp`、`masked_mean`、`dpo`、`group_advantages`、`ppo`、`grpo` |
| optimizer | 10 | `gradient_norm`、`clip_gradients`、`unscale_check`、`sgd`、`adam`、`adamw`、`adafactor`、`newton_schulz`、`muon`、`multi_tensor_apply` |
| distributed | 18 | `all_reduce`、`all_gather`、`reduce_scatter`、`all_to_all`、`broadcast`、`reduce`、`barrier`、`send_recv`、`quant_dispatch`、`all_gather_gemm`、`gemm_all_reduce`、`gemm_reduce_scatter`、`gradient_gemm_reduce`、`all_to_all_grouped_gemm`、`distributed_embedding`、`distributed_ce`、`ring_attention`、`distributed_moe` |
