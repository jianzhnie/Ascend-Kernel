# Raw PyTorch 基线

[完整清单](inventory.md) 中 19 类算子的参考路径涵盖 218 个单设备场景（核心 27 个，扩展 191 个）和 18 个分布式场景。单设备公开入口见 [raw_torch](../../ascendkernel/raw_torch/__init__.py)，多进程入口见 [communication](../../ascendkernel/raw_torch/communication.py)。原生张量操作直接调用 PyTorch。以下场景名可传给 [Benchmark](../../benchmarks/raw_torch.py) 的 `--operator`。

[核心契约](#核心算子) · [扩展契约](#扩展算子) · [场景索引](#场景索引) · [61 个融合目标的 P50](inventory.md#融合编号与实测)

## 运行与判定

在仓库根目录用 CPU 验证一个场景或一组测试。`--suite core` 选择 27 个核心场景，`extended` 选择其余 191 个单设备场景。

```bash
python -m pytest -q tests/llm/test_raw_torch.py tests/llm/test_raw_extended.py -m "not npu"
python -m benchmarks.raw_torch --device cpu --profile boundary --suite core --operator gemm --dtype float32
```

多卡调用需按 [AGENTS.md](../../AGENTS.md) 获取资源和当次启动许可。使用[双卡测试](../../tests/distributed/test_raw_collectives.py)时，单独启动一个 torchrun 进程组。

```bash
mkdir -p reports
out=$(mktemp -d "$PWD/reports/raw.XXXXXXXX")
python -m benchmarks.raw_torch --device npu --suite all --output "$out/local.jsonl"
torchrun --standalone --nproc-per-node=2 -m benchmarks.raw_torch --device npu --suite distributed --output "$out/hccl.jsonl"
```

默认 `all` 包含 `core` 和 `extended`，不会自动创建通信组。使用 `distributed` 时 CPU 走 Gloo，NPU 走 HCCL。指定输出文件会覆盖同名结果，多进程时保留独立的 `hccl-rank0.jsonl`、`hccl-rank1.jsonl`。不指定文件时由 Rank 0 向标准输出写 JSONL。多卡计时包含通信等待，各 Rank 独立统计。

输入由 CPU 固定种子产生，再传入目标设备。输出按各自的 shape、dtype 和 device 检查。整数、布尔和索引结果要求完全一致。浮点以 CPU FP64 数学结果或指定的 FP32 中间舍入作对照，相对 L2 上限为 max(输出类型的 epsilon, 2e-5)。参考计算使用 SDPA、复数旋转、显式枚举、SVD、torch.optim 和独立格式转换。量化行按未舍入的最大值比率计算整数码，半步按偶数舍入。计时排除造数、校验和传输，包含中间分配、Python 循环与设备同步。标为 backward 的 SwiGLU 和 Attention 包含重建前向图的时间，gradient_gemm_reduce 计权重梯度乘法与归约。

## 核心算子

输入默认是同设备的非空 FP16、BF16、FP32 稠密张量。索引与标签用 int64，掩码用 bool。复合基线不改写调用方输入，更新类操作返回新值。切分、转置和原生布局操作可返回视图。单测覆盖边界与标准形状，包含非连续视图、奇数尾块、重复或空路由、无效掩码和状态续算。每条记录的 `dtype` 表示该轮输入设置。固定精度的状态、随机数、索引、量化码及缩放张量以 `inputs` 中的实际类型为准。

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

### 形状与独立参考

[独立对照](../../benchmarks/validation/raw_torch/baseline.py) 从 CPU 生成固定输入，先舍入至被测 dtype，再升至 FP64 求参考。RoPE 使用复数乘法，注意力使用 CPU SDPA，归一化和损失使用 PyTorch 函数式参考。QK Norm RoPE 参考会重现二者之间的舍入。整数输出和纯搬运要求完全一致，浮点输出逐个比较有限性和相对 L2，阈值取输出 dtype 的一个 epsilon 与 2e-5 中较大者，兼顾最终舍入和 FP32 累加误差。梯度测试另用逐元素比较。

| 配置 | boundary | standard |
| --- | --- | --- |
| 行数 × 宽度 | 17 × 67 | 256 × 512 |
| 分组行数 | [1, 0, 16] | [1, 0, 255] |
| 注意力 B、Sk、Hq、D | 2、7、4、18 | 2、128、4、64 |
| MHA / GQA / MQA 的 KV 头数 | 4 / 2 / 1 | 4 / 2 / 1 |
| 查询长度 | MHA/GQA 为 7，MQA 为 1 | MHA/GQA 为 128，MQA 为 1 |

两档均使用三个矩阵分组，输出列数为宽度整除 2。路由从 16 个专家选 2 个，保留原概率。Scale Mask Softmax 的缩放因子为 0.5，第一行全部遮蔽。RoPE 使用全维半区配对，三类注意力均采用因果掩码。另有[梯度测试](../../tests/llm/test_raw_torch.py)覆盖非连续输入、部分旋转、空专家、全忽略标签，以及重复 Token 与共享输出权重的解码器训练步骤。

## 扩展算子

| 分组 | 主要约定与实现范围 |
| --- | --- |
| [tensor](../../benchmarks/validation/raw_torch/primitives.py) | 行向量基准取 7×19 或 128×256。归约、在线 Softmax 和 GroupNorm 用 FP32。ALiBi 与相对偏置按 KV 末尾对齐。随机算子复用显式均匀样本，计时包含分布变换，排除随机源生成 |
| [fusion](../../ascendkernel/raw_torch/fusions.py) | [M,K] × [K,N] 的 Bias、Residual 和激活后处理用 FP32。多路投影权重按 [N,K] 拼接。分块稀疏乘在逻辑上屏蔽块后使用稠密 GEMM。GELU 精确路径用 erf |
| [quantization](../../ascendkernel/raw_torch/quantization.py) | INT8/4 为对称 ±127/±7，静态 Scale 必须为正且可广播。全零动态组 Scale 为 1。INT4 用低位在前的 uint8，尾部补零。FP4、FP8、TF32 和微缩放在 FP32 中模拟有限数网格。MX 用 32 元素块和二次幂 Scale，NVFP4 用 16 元素块、E4M3 Scale 和全局乘数。量化路径不承诺直通梯度 |
| [sampling](../../ascendkernel/raw_torch/sampling.py) | [B,V] 依次施加偏置、去重惩罚、语法约束、温度、TopK、TopP 与 MinP。空集合输出零质量，逆 CDF 返回 −1。推测验证接受连续前缀，再从正差分布或奖励位置采样。树以 −1 标根、父节点在前 |
| [sparse](../../ascendkernel/raw_torch/sparse.py) | BSHD 布局。负选择 ID 为填充，整行无选中项输出零。MLA 显式展开共享潜变量，位置 Key 已旋转。NSA 单步解码混合完整块均值、选中 Token 和局部窗口。FlashAttention 各代共用注意力数学参考。Split-KV 用在线最大值和分母合并 |
| [cache](../../ascendkernel/raw_torch/cache.py) | 页张量为 [页数,页长,...]。有效页号及位置需在范围内，写槽唯一，交换两侧互斥。追加由调用方提供已分配的页表。复用只计完整前缀页。分页解码按各序列有效长度生成因果掩码 |
| [sequence](../../ascendkernel/raw_torch/sequence.py) | 无归一化线性注意力、GLA、Delta、Gated Delta 和逐通道 KDA 返回结果及 FP32 末状态。Selective Scan 使用对角转移，卷积保留最近 W−1 步。Engram 采用多项式 N-gram、去重查表、RMS 点积门和深度卷积。mHC 通过扁平化预归一化投影生成门，使用 10 次 Sinkhorn 迭代 |
| [expert](../../ascendkernel/raw_torch/experts.py) | 分组选择按组内前若干项求和，偏置只影响排名，同分时小 ID 优先。按专家稳定展开，再按路由序号还原和加权。上下投影分别为 [E,D,2F]、[E,F,D]。低精度 FFN 对输入和中间激活量化再反量化 |
| [objective](../../ascendkernel/raw_torch/objectives.py) | 损失为 FP32。词表允许不等长本地分片模拟，Cut CE 在前向逐块处理，忽略 −100。GRPO 用组内总体标准差、逐 Token 裁剪、参考策略惩罚和有效 Token 均值。DPO 输入成对序列对数似然 |
| [optimizer](../../ascendkernel/raw_torch/optimizers.py) | FP32 累积更新，参数转回输入精度。Adam 步号从 1 起。Adafactor 用固定衰减、单位 RMS 裁剪和绝对步长。Muon 用 Nesterov 和五次五阶 Newton–Schulz，不做矩阵尺寸学习率调整 |
| [distributed](../../benchmarks/validation/raw_torch/distributed.py) | 等长分片。分片词表 CE 用最大值、分母及目标项归约，反向取本地分片。Ring 以点对点传递 KV 后合并。MoE 每 Rank 一个专家，填充后进行两次 AllToAll，验证本地输入、路由权重和跨卡专家梯度。Barrier 无数值输出，Reduce 只校验目标 Rank |

这些实现用于验证数学语义。分页分配策略、特定模型 checkpoint 的哈希参数、通信与计算重叠、低精度硬件指令和单 Kernel 融合性能均不在这组数据中。测试入口包括[单设备](../../tests/llm/test_raw_extended.py)与[双卡](../../tests/distributed/test_raw_collectives.py)。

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

## 历史基线精度

Ascend910_9392，CANN 9.1.0，torch 2.14.0+cpu，torch_npu 2.14.0，OMP_NUM_THREADS=2，standard，种子 2026。每个场景先校验再预热 10 次，计时 50 次。单卡 654 条，双卡每 Rank 54 条。下表记录逐输出最大相对 L2。整数排序在该版本由 AiCPU 执行。

| 输出最大相对 L2 | FP16 设置 | BF16 设置 | FP32 设置 |
| --- | ---: | ---: | ---: |
| 单卡 | 3.199e-4 | 2.401e-3 | 3.267e-6 |
| 双卡取两端最大值 | 2.283e-4 | 1.816e-3 | 1.484e-7 |

按编号查看[融合场景延迟](inventory.md#融合编号与实测)。单独测量的 27 个核心场景见[首批基线原表](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/developer_reference/llm_operator_inventory.md)。
