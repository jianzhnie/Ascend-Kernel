# LLM 算子清单与分阶段实施计划

依据[分享原文](https://chatgpt.com/share/6b2dca5a-e5f0-83ea-96c4-ae28025d959e)第 1.2、3–14、17.3、19–20、22.1 节，对照仓库 `109ef81`。下表归并同义名称，在融合表中保留原文的 61 个独立条目。算法变体、精度格式和运行时机制随对应算子列出。编译器、算子库和硬件调优技术分别作为实现工具与策略。

[阶段 1B 实现与实测](raw_torch_extended.md) 给出完整基准入口、A01–E11 对应关系、精度约定和多进程运行步骤。[阶段 2](torch_npu.md) 核对 29 个接口族。[阶段 3](triton_ascend.md) 对照全部可配对的 torch-npu 场景，列出 Triton 的实际分块、精度、延迟、吞吐及仍需组合执行的步骤。[阶段 4](tilelang_ascend.md) 复用相同的 76 个场景，给出 [413 条四方实测](tilelang_ascend.md) 和 TileLang 组合算子的执行边界。[阶段 5](ascendc.md) 补充手写 Ascend C 设备代码、主机分块与绑定，给出[五方实测](ascendc.md)。下方缺口保留为开发前的仓库快照。

## 已有实现与缺口

路径均相对 [ascendkernel](../../ascendkernel/)。表中“组合”指调用多项 PyTorch、通信或设备操作，“待补”指未找到具备该语义的独立公开入口。实现状态来自代码审阅，历史验证环境见[交付记录](stage_four_delivery.md)。本轮新增的基线单列在文末。

按 §1.1 的模型顺序，输入 ID 经 Embedding、RMSNorm、Q/K/V 投影、QK Norm 和 RoPE 进入 Attention，接输出投影与残差。Dense FFN 包含 Gate/Up 投影、SwiGLU 和 Down 投影，MoE FFN 再加入路由及分发合并。最后由 Final RMSNorm 和 LM Head 投影产生词表分数，训练接损失，推理接采样。投影共用 Linear 语义，各自的批量、权重方向和输出切分单独核对。

| 类别与章节 | 分享中的算子与变体 | 仓库已有入口 | 待补或需明确的边界 |
| --- | --- | --- | --- |
| 矩阵 §3 | GEMM、Linear、GEMV、Small-M、BMM、Strided Batched GEMM、Grouped GEMM、Split-K、Sparse / Block Sparse GEMM、Scaled、Weight-only、Epilogue、Matrix Transpose | [api](../../ascendkernel/api/__init__.py) 提供 BF16 Dense、M/K 分组、Masked 的 Reference/CANN/Native 和 dX/dW，[triton/matmul](../../ascendkernel/triton/matmul.py) 提供普通与 M 分组 | GEMV、BMM、稀疏、Split-K、通用后处理。Small-M 作为 GEMM 形状单测，量化见 §10 |
| 归一化 §4 | LayerNorm、RMSNorm、L2 Norm、QK Norm、GroupNorm、Gemma RMSNorm、残差与量化变体 | triton/normalization、regularization、fused_normalization 有 L2、RMS、无权重、Layer、Add、Dropout、Gated | Q/K 独立权重、Gemma 的 1+weight、GroupNorm、量化输出 |
| 激活 §5 | ReLU、Squared ReLU、精确及近似 GELU、SiLU/Swish、Sigmoid、Tanh、SwiGLU、GeGLU | [triton/activation](../../ascendkernel/triton/activation.py) 有 SwiGLU、Clipped SwiGLU 及反向 | 单激活、GeGLU、门控顺序和精度统一 |
| 逐元素 §5.3 | Add、Sub、Mul、Div、Pow、Exp、Log、Sqrt、Rsqrt、Sin、Cos、Equal、Greater、Less、Where、MaskedFill、Clamp、Cast、Bitcast、Pack、Unpack、Uniform、Normal、Bernoulli、Dropout | 分散在归一化、量化、掩码、采样内部 | 直接使用 PyTorch 原语，核对广播、舍入、随机性及位布局 |
| 归约 §5.3 | Sum、Mean、Max、Min、Prod、Norm、ArgMax、ArgMin、TopK、CumSum、CumProd、Scan | api/deep_select、triton/inference、specialized 有 TopK、ArgMax、分块前缀和 | 通用归约、累乘和扫描，区分并列值与索引顺序 |
| 概率 §6 | Softmax、Online Softmax、LogSoftmax、LogSumExp | triton/regularization 有 Softmax，attention、loss 内有在线统计 | 独立在线归约、对数输出、全遮蔽行 |
| 位置 §6 | RoPE、Partial、Interleaved、Non-interleaved、Q/K RoPE、ALiBi、Relative Position Bias | [triton/rope](../../ascendkernel/triton/rope.py) 支持单双输入、原位及旋转表反向 | ALiBi、相对偏置、Norm 和缓存联动 |
| 注意力 §7.1–7.4 | SDPA、Scale、Causal/显式 Mask、QKᵀ、PV、MHA、MQA、GQA、MLA、FlashAttention 1–4、FlashMLA、Flash-Decoding、PagedAttention、Prefill、Decode | triton/attention 有 BSHD 分块前向和反向，inference 有变长组合，kv_cache 有分页组合 | 多代 Flash 共享数学参考。补 MLA 压缩投影及 Prolog、Split-KV 归约、直接分页读取 |
| 稀疏与状态 §7.5–7.6 | Sliding Window、Block Sparse、Global + Local、Native Sparse Attention、DSA/SMLA、Lightning Indexer、TopK、Sparse KV Gather、Sparse MLA、Chunk Linear Attention、Fused Recurrent、GLA、Delta Rule、Gated DeltaNet、KDA、Mamba Selective Scan、Causal Conv1D、State Cache Update | api/dsa、triton/sparse_attention 有打分、筛选及共享 KV 组合，linear_attention、specialized 有分块和递推组件，convolution 有卷积及更新 | 补窗口、块、全局、压缩选择、独立无门控 Delta、Selective Scan、跨步状态基线 |
| 查表与新架构 §9 | Embedding、EmbeddingBag、Gather、ScatterAdd 反向。Engram 的 N-gram Hash、Hash Lookup、Dedup/Unique、Distributed Lookup、Projection GEMM、Gating、Depthwise Causal Conv。mHC 的 Prenorm GEMM、Mixing Matrix Generation、Sinkhorn、Pre/Post Mix、Residual Mix 及反向 | api/engram 和 triton/engram_lookup 支持重复索引梯度，specialized 有门控，triton/mhc 有 pre、Sinkhorn、post 及组合 | EmbeddingBag、哈希构造、去重、分片访存、完整记忆链和 mHC 反向融合 |
| 布局 §1、5、9 | Reshape、Transpose、Contiguous、Concat、Split、Permute、Scatter、ScatterUpdate、ScatterAdd | triton/moe、inference_moe、kv_cache 有场景专用重排和写入 | 通用布局的视图与物化、冲突写入规则 |
| MoE §8 | Router GEMM、Softmax/Sigmoid、TopK、Grouped TopK、Expert Bias Add、Routing Weight Normalize、Histogram/Bincount、Prefix Sum、Auxiliary Loss、Token Permute/Unpermute、Dispatch、Grouped GEMM 1、SwiGLU、Grouped GEMM 2、Combine、Weighted Reduce、动态负载均衡、MegaMoE | api/routing 有稳定 Softmax TopK，api/expert_parallel 有本地参考，distributed/expert_parallel 有跨卡交换，api/mini_moe 有单机组合，triton/moe 有排序与恢复 | 分组选择、偏置、归一化、负载损失、动态调度和跨通信融合 |
| 量化 §10 | Amax、Scale Compute、Static/Dynamic Quant、Dequantize、Per-Tensor/Channel/Token/Block Quant、Pack/Unpack、Scaled / Quantized Grouped GEMM、Weight-only、Quantized Attention、KV Cache Quant、Quantize + Transpose | [triton/quantization](../../ascendkernel/triton/quantization.py) 有逐行 INT8、原生 QuantMatmul 和 FP8/FP4 模拟，kv_cache 有 INT8 读写 | 逐格式固定舍入、饱和及 Scale。覆盖 FP32/TF32/FP16/BF16、E4M3/E5M2、MXFP8、INT8/4、MXFP4/NVFP4、W4A16/W8A16/W8A8/W4A8。现有 FP4 路径用有符号整数刻度模拟 |
| 缓存 §12.1–12.2 | Reshape and Cache、KV Write、Append、Block Table Lookup、Paged KV Gather、Quantize/Dequantize、Cache Copy/Block Copy/Swap、Prefix Cache、MLA Cache、State Cache | triton/kv_cache、prefix_cache、inference_moe 有页表读写、前缀复用和 RoPE 联动，convolution 有状态更新 | 追加分配、迁移、压缩潜变量与状态生命周期 |
| 采样 §12.3 | Temperature、ArgMax、TopK、TopP、MinP、Softmax/Renormalize、Multinomial、Gumbel Max、Repetition Penalty、Logit Bias、Grammar Mask、Rejection Sampling、Tree Attention、Speculative Verify | triton/inference、inference_special 有温度、惩罚、TopK 或 TopP、随机采样、语法、树和前缀匹配 | MinP、Gumbel、偏置、联合过滤、按概率拒绝及修正采样 |
| 损失与反向 §11.1–11.4 | CrossEntropy、NLL、Fused Linear CE、Cut Cross Entropy、Vocab Parallel CE、LogSoftmax、Selective LogSoftmax、Linear LogProb、KL/JS Divergence、DPO、PPO Clipped、GRPO、Entropy、Masked Reduction、MTP、Distillation | [triton/loss](../../ascendkernel/triton/loss.py) 有 CE、词表分块 FLCE、行和词表分块 CCE | 补目标概率、并行词表、策略与蒸馏损失。逐项验证 Linear dX/dW、RMSNorm、LayerNorm、SwiGLU、Softmax、RoPE、Attention、Embedding、Dispatch 反向，量化另定 STE |
| 优化器 §11.5 | Adam/AdamW、SGD、Momentum、Weight Decay、Adafactor、Muon、Newton-Schulz、Multi-tensor Apply、Gradient Norm、Clipping、Unscale、Check Inf/NaN | triton/optimizer 有 AdamW 更新 | 其他优化器、全局梯度、溢出跳步、状态及多张量更新 |
| 通信 §13 | AllReduce、AllGather、ReduceScatter、AllToAll、Broadcast、Reduce、Send、Recv、Barrier。组合包括 AllGather→GEMM、GEMM→ReduceScatter/AllReduce、AllToAll→Grouped GEMM、Grouped GEMM→Combine、Dispatch→Expert FFN→Combine、KV Exchange→Attention、Gradient GEMM→Reduction、Quantize→Communication | [distributed/communication](../../ascendkernel/distributed/communication.py) 有前四项和 AllReduce→GEMM 分块重叠、dW 归约，distributed/buffer 有 EP 接口 | 方向和归约顺序要单独对齐。补其余原语与组合，用多进程跨 Rank 结果验收 |
| 融合 §14 | 向量、矩阵后处理、复合算子、通算融合、Megakernel | 逐项见下表 | 分别记录数学等价、分块实现、设备 Kernel 数及通信重叠证据 |

## 融合算子逐项对照

编号对应原文 §14.3 各表顺序。“设备”表示找到相关自定义 Kernel，“组合”表示有可复用路径，“部分”列出尚缺语义。每项先构造可逐中间结果核对的 eager 基线。

| 编号 | 融合目标 | 现有代码或需补的步骤 |
| --- | --- | --- |
| A01 | Fused Add RMSNorm | 设备，normalization.add_rms_norm，双输出 |
| A02 | Fused Add LayerNorm | 待补残差与 LayerNorm 双输出 |
| A03 | Bias Dropout Add | 待补偏置及固定 RNG |
| A04 | Dropout Add Norm | 部分，fused_normalization.dropout_add_rms_norm，补 LayerNorm |
| A05 | RMSNorm Quant | 待补量化和 Scale |
| A06 | Add RMSNorm Quant | 待补残差、量化和 Scale |
| A07 | QK Norm | 待补两个头组独立权重 |
| A08 | QK Norm RoPE | 待补归一化后旋转 |
| A09 | Fused RoPE | rope.rotary_position_embedding_qk，核对单双输入调度 |
| A10 | Fused SwiGLU | 设备，activation.swiglu |
| A11 | Fused GeGLU | 待补 GELU 门控 |
| A12 | SwiGLU Quant | 待补门控输出量化 |
| A13 | SwiGLU Backward | 设备，activation.swiglu_backward_kernel |
| B01 | GEMM Bias | 待补广播偏置 |
| B02 | GEMM GELU | 待补激活后处理 |
| B03 | GEMM SiLU | 待补激活后处理 |
| B04 | GEMM SwiGLU | 组合，mini_moe.moe 中的专家上投影与门控 |
| B05 | QKV Projection | 组合，mini_moe.attention 合并权重 |
| B06 | Gate-Up Projection | 组合，mini_moe.expert_up_weight，核对排列 |
| B07 | GEMM Residual | 组合，mini_moe.forward 中的输出残差 |
| B08 | GEMM Quant | 待补输出及 Scale |
| B09 | Dequant GEMM | 部分，quantization 中的模拟路径，补打包权重 |
| B10 | Scaled GEMM | 部分，quantization.int8_gemm 调用 torch_npu |
| B11 | Cast Transpose | 待补物化布局 |
| B12 | Quant Transpose | 待补 Scale 轴变换 |
| B13 | Norm GEMM | 组合，mini_moe.normalize 接投影 |
| C01 | Fused Scale Mask Softmax | 部分，attention 内部步骤，需独立入口 |
| C02 | FlashAttention | 设备，attention.flash_attention |
| C03 | FlashAttention Backward | 部分，dQ 分块，dK/dV 重算 |
| C04 | Fused MLA | 部分，sparse_attention.sparse_mla，补潜变量投影 |
| C05 | Fused Sparse Attention | 组合，sparse_shared_kv_attention |
| C06 | Flash Decode | 部分，varlen_decode，补 Split-KV 合并 |
| C07 | Fused Paged Attention | 组合，kv_cache.paged_attention |
| C08 | RoPE Cache | 组合，inference_moe.rotary_qk_cache_update |
| C09 | QK Norm RoPE Cache | 待补 Norm 与缓存写回联动 |
| C10 | Quantized Attention | 组合，quantized_flash_attention、quantized_dsa_decode |
| C11 | Fused Recurrent Attention | 部分，linear_attention 和 specialized 的状态递推 |
| C12 | Ring Attention | 待补 KV 环交换与在线归约 |
| D01 | Fused Router | 组合，mini_moe.moe 接 moe_topk_route |
| D02 | Fused Grouped TopK | 待补组筛选 |
| D03 | Router TopK Normalize | 部分，routing 返回原始概率，补选中后归一化 |
| D04 | TopK Permute | 部分，routing 与 moe_token_permute 可组合 |
| D05 | Permute Quant | 待补重排后量化 |
| D06 | Quant Dispatch | 待补 Scale 随 Token 交换 |
| D07 | Grouped GEMM SwiGLU | 组合，mini_moe.moe |
| D08 | SwiGLU Quant Grouped GEMM | 待补中间量化及低精度下投影 |
| D09 | Unpermute Reduce | 组合，moe_token_unpermute 带 TopK 权重 |
| D10 | Grouped GEMM Combine | 部分，mini_moe 本地合并，补跨卡 |
| D11 | Fused MoE FFN | 组合，mini_moe.moe |
| D12 | MegaMoE | 待补跨卡专家计算、调度与通信融合 |
| E01 | Fused CrossEntropy | 设备，loss.cross_entropy |
| E02 | Fused Linear CrossEntropy | 分块，loss.fused_linear_cross_entropy 和 chunk_cross_entropy |
| E03 | Fused Vocab Parallel CE | 待补跨 Rank 最大值、分母及目标值归约 |
| E04 | Fused Linear LogProb | 待补目标 Token 对数概率 |
| E05 | Fused GRPO/PPO Loss | 待补概率比、裁剪、KL 及掩码 |
| E06 | Fused AdamW | 设备，optimizer.adamw_update |
| E07 | Fused Gradient Clip | 待补全局梯度缩放 |
| E08 | Fused Unscale Check | 待补反缩放和非有限值汇总 |
| E09 | Fused TopK TopP | 部分，sample_token 当前只选一种过滤 |
| E10 | Fused Sampling | 组合，inference.sample_token |
| E11 | Fused Speculative Verify | 部分，speculative_verify 只验证匹配前缀 |

## 实施次序与验收

| 阶段 | 工作与依赖 | 出口条件 |
| --- | --- | --- |
| 1A · raw PyTorch 通用路径 | 优先覆盖原文 §20.1 首批九项，增加矩阵、Embedding、稠密 Attention、门控 FFN、损失和本地专家。原生单操作直接使用 PyTorch，复合操作显式展开 | CPU 和单卡使用相同输入，独立高精度参考、梯度、边界及延迟记录可复现 |
| 1B · raw PyTorch 扩展 | 补齐上表余项。先张量与随机原语、位置偏置、量化和采样，再缓存、稀疏与递推、Engram、mHC、优化器及策略损失。以分片模拟及 torch.distributed 验证通信，按 A–E 组合中间结果 | 每项定义返回类型、误差、原位行为、随机源和适用梯度。区分功能模拟、真实多卡和单 Kernel |
| 2 · torch-npu | 逐项约束输入并显式调用适配版本的接口，复用现有 backends。先 Dense 和 A/B，再 C/D/E 和通信 | 与同设备 raw 配对。缺少接口、格式或芯片支持时记录原因。普通 ATen 调用只计一次 |
| 3 · Triton-Ascend | 先接入现有同契约算子，再补齐掩码、非对齐分块、稀疏选择和融合反向 | 前向和梯度均通过后报告分块、编译配置、带宽或吞吐 |
| [4 · TileLang-Ascend](tilelang_ascend.md) | 从单行 FP32 RMSNorm 扩展到多行、尾块、向量融合、Cube 矩阵和复合算子 | [四方结果](tilelang_ascend.md) 包含版本、编译、延迟、误差和分配器峰值增量 |
| [5 · Ascend C](ascendc.md) | [Ascend C](../../ascendkernel/ascendc/) 新增 Cube、向量、主机分块与当前流绑定，覆盖 76 个可配对场景。CATLASS 样例另计 | [五方结果](ascendc.md) 记录精度与延迟，单测另覆盖尾块、跨流使用、通信和梯度 |
| 6 · 横向对比 | 每阶段累积相同输入的报告，按算子、设备、dtype、shape、布局、方向及并行规模匹配五种实现 | 先判精度，后报 raw P50 / 候选 P50、P95/P99、峰值内存与原始记录。速度门槛独立于正确性测试 |

### torch-npu 接口核对清单

以下为原文 §17.3 的接口族。[阶段 2 接口与实测](torch_npu.md) 按 torch-npu 2.14 和 CANN 9.1 核对函数、输入约束、配对用例和芯片限制。

- 矩阵及量化覆盖 MatMul、BatchMatMul、GroupedMatmul、QuantMatmul、WeightQuantBatchMatmul、DynamicQuant。
- 向量覆盖 RMSNorm、AddRmsNorm、AddRmsNormQuant、SwiGlu、SwiGluQuant、RotaryPositionEmbedding、Scatter / ScatterUpdate。
- 注意力覆盖 FlashAttentionScore、FlashAttentionScoreGrad、PromptFlashAttention、IncreFlashAttention、FusedInferAttentionScore、SparseFlashAttention、LightningIndexer、MlaProlog。
- 专家和通信覆盖 MoeGatingTopK、MoeInitRouting、MoeFinalizeRouting、MoeDistributeDispatch、MoeDistributeCombine、MatmulAllReduce、AllGatherMatmul、MatmulReduceScatter。

基准使用固定随机种子，保持相同输入舍入、容器和设备。覆盖小、中、大、非对齐、变长、非连续及打包布局，按契约比较或验证拒绝。MoE 加入均匀、长尾、热点、空专家和跨节点用例。Eager、Graph、Compile 分开报告，编译和预热排除在稳态计时外。NPU 在读取、比较及每次停止计时前同步。每次启动前遵守项目 [AGENTS.md](../../AGENTS.md) 的资源流程。

## 阶段 1A · 首批可运行基线

入口为 [ascendkernel.raw_torch](../../ascendkernel/raw_torch/__init__.py)。复合算子只依赖 PyTorch，在输入设备执行，支持 autograd，接受非空、同设备同类型的 FP16、BF16 或 FP32 稠密张量，允许有步长的视图。以下默认用法均返回新结果，保留输入。整数、布尔参数和分组元数据见表。原生别名的高级参数遵循对应的 PyTorch 契约。

| 入口或基准名 | 约定 |
| --- | --- |
| `gemm`、`gemv`、`bmm`、`linear` | 直接使用 torch.mm、mv、bmm、F.linear。GEMM 是 [M,K] @ [K,N]，Linear 使用 [N,K] 权重，可加 [N] 偏置。后者的权重方向与 ascendkernel.api.gemm 一致。矩阵原语按 PyTorch 当前设备的精度策略执行 |
| `grouped_gemm` | [M,K] 与 [G,K,N]，按 CPU int64 [G] 行数拆开逐组计算后拼接，允许中间组为空。准备主机计数的开销在计时外 |
| `embedding`、`gather`、`scatter`、`sum`、`transpose_copy` | 前三项使用 F.embedding(ids, table)、torch.gather、torch.scatter，基准索引为同设备 int64。Scatter 采用无冲突排列。后两项基准直接计时末轴 FP32 求和及转置后连续化 |
| `rms_norm`、`add_rms_norm`、`l2_norm`、`layer_norm` | 沿最后一维 H 计算 FP32 统计量，仿射向量形状 [H]。RMS 权重可省略，Add 返回归一化结果与新残差，二者从 FP32 和分别舍入。L2 的 ε 在平方和内相加。LayerNorm 用总体方差和 ε=1e-5，其余默认 1e-6 |
| `swiglu`、`geglu` | 输入 [...,2H] 的前半是值，后半是门，FP32 计算 SiLU 或精确 GELU 后相乘，返回 [...,H] |
| `softmax`、`scaled_masked_softmax` | 末轴 FP32 概率计算，返回原 dtype。后者先乘标量，可广播的布尔掩码中 True 表示保留，全遮蔽行输出和梯度均为零 |
| `rotary_position_embedding`（rope）、`qk_norm_rope` | BSHD，cos/sin 为 [S,R]，R 为不超过 D 的正偶数，默认 D。旋转前 R 个特征，支持半区配对及相邻配对，按配对方式展开表。Q/K 头数可以不同，两个 [D] 权重分别 RMSNorm 后舍入，再共享旋转表 |
| `attention`（mha、gqa、mqa_decode） | [B,Sq,Hq,D]、[B,Sk,Hkv,D]、[B,Sk,Hkv,Dv] → [B,Sq,Hq,Dv]。Hq 是 Hkv 的整数倍。显式扩展 KV，物化 FP32 分数和概率。默认缩放 D⁻¹ᐟ²，因果时 Sq ≤ Sk，查询 i 可见 j ≤ Sk − Sq + i。可与 [B,Sq,Sk] 布尔保留掩码取交集 |
| `moe_topk_route` | 有限 [T,E] 分数，返回 [T,K] 权重和 int64 ID。相同分数下编号小者优先。默认从全部专家概率中取值，normalize=True 时仅对入选专家做 Softmax |
| `selective_log_softmax`、`cross_entropy`、`linear_cross_entropy` | [...,V] 的末轴是词表，标签为同设备 int64 [...]，有效值在 [0,V)。CE 默认忽略 −100，支持 none、sum、mean，全忽略时返回零。Linear CE 使用 [V,H] 权重，物化完整 FP32 Logits。三者都返回 FP32 |

### 验证及复现

[独立对照](../../validation/raw_torch.py) 从 CPU 生成固定输入，先舍入至被测 dtype，再升至 FP64 求参考。RoPE 使用复数乘法，注意力使用 CPU SDPA，归一化和损失使用 PyTorch 函数式参考。QK Norm RoPE 参考会重现二者之间的舍入。整数输出和纯搬运要求完全一致，浮点输出逐个比较有限性和相对 L2，阈值取输出 dtype 的一个 epsilon 与 2e-5 中较大者，兼顾最终舍入和 FP32 累加误差。梯度测试另用逐元素比较。

```bash
python -m pytest -q tests/test_raw_torch.py
OMP_NUM_THREADS=2 python -m benchmarks.raw_torch --suite core --device cpu --profile boundary
OMP_NUM_THREADS=2 python -m benchmarks.raw_torch --suite core --device npu --profile standard
OMP_NUM_THREADS=2 python -m benchmarks.raw_torch --suite core --device npu --operator gqa --dtype bfloat16
```

[基准入口](../../benchmarks/raw_torch.py) 输出 JSON Lines，每条含设备、框架、输入描述、预热和测量次数、P50/P95/P99 微秒、每个返回值的最大及 P99 绝对误差、相对 L2 和余弦。计时范围为无梯度前向调用，含输出和中间张量分配、Python 调度及逐次设备同步，排除造数、传输、参考计算和校验。选择 NPU 时需能通过 PyTorch 加载 torch_npu。

| 配置 | boundary | standard |
| --- | --- | --- |
| 行数 × 宽度 | 17 × 67 | 256 × 512 |
| 分组行数 | [1, 0, 16] | [1, 0, 255] |
| 注意力 B、Sk、Hq、D | 2、7、4、18 | 2、128、4、64 |
| MHA / GQA / MQA 的 KV 头数 | 4 / 2 / 1 | 4 / 2 / 1 |
| 查询长度 | MHA/GQA 为 7，MQA 为 1 | MHA/GQA 为 128，MQA 为 1 |

两档均使用三个矩阵分组，输出列数为宽度整除 2。路由从 16 个专家选 2 个，保留原概率。Scale Mask Softmax 的缩放因子为 0.5，第一行全部遮蔽。RoPE 使用全维半区配对，三类注意力均采用因果掩码。另有[梯度测试](../../tests/test_raw_torch.py)覆盖非连续输入、部分旋转、空专家、全忽略标签，以及重复 Token 与共享输出权重的解码器训练步骤。

### 单卡前向结果

Ascend910_9392，CANN 9.1.0，PyTorch 2.14.0+cpu，torch_npu 2.14.0，2 个 CPU 线程，standard 配置，种子 2026，每项预热 10 次、测量 50 次。27 个场景共 81 条记录。各 dtype 在所有输出上的最大相对 L2 依次为 2.254e-4、1.806e-3、2.051e-7。下表为同步延迟中位数，单位为微秒。

| 场景 | FP16 | BF16 | FP32 |
| --- | ---: | ---: | ---: |
| GEMM | 36.62 | 40.48 | 42.38 |
| GEMV | 45.97 | 47.59 | 36.00 |
| Linear | 43.33 | 47.93 | 46.01 |
| BMM | 37.57 | 43.56 | 48.06 |
| Grouped GEMM | 108.88 | 108.15 | 108.31 |
| RMSNorm | 158.50 | 158.08 | 114.81 |
| Add RMSNorm | 220.89 | 208.39 | 142.02 |
| L2 Norm | 135.59 | 126.99 | 96.60 |
| LayerNorm | 222.19 | 203.92 | 151.60 |
| SwiGLU | 113.64 | 105.27 | 75.84 |
| GeGLU | 167.93 | 157.01 | 125.82 |
| Softmax | 71.59 | 70.06 | 46.22 |
| Scale Mask Softmax | 210.98 | 211.57 | 186.87 |
| Sum | 45.57 | 45.84 | 44.16 |
| Transpose Copy | 61.46 | 62.70 | 66.70 |
| Embedding | 41.98 | 42.35 | 42.16 |
| Gather | 133.09 | 135.28 | 136.13 |
| Scatter | 256.21 | 254.71 | 215.74 |
| Selective LogSoftmax | 85.69 | 88.10 | 73.36 |
| CrossEntropy | 244.58 | 247.06 | 233.65 |
| Linear CrossEntropy | 292.05 | 293.13 | 266.70 |
| MoE TopK | 126.87 | 124.52 | 107.93 |
| RoPE | 196.75 | 196.75 | 139.60 |
| QK Norm RoPE | 635.68 | 638.67 | 458.73 |
| MHA | 417.27 | 418.27 | 372.42 |
| GQA | 442.63 | 442.14 | 401.07 |
| MQA Decode | 446.19 | 446.68 | 394.16 |
