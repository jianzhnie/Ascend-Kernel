# LLM 后端与五方对比

从[基线](raw_torch.md)中选取可由五条路径共同运行的 72 个单卡和 4 个双卡场景。下表记录首次五方同轮实测，后续 GEMM、RMSNorm 和 SwiGLU 的改动见[调优结果](../tuning/results.md)。

[速度与精度](#速度与精度) · [运行五方对比](#运行五方对比) · [torch-npu](#torch-npu) · [Triton](#triton-ascend) · [TileLang](#tilelang-ascend) · [Ascend C](#ascend-c)

## 三后端共同算子集合

`ascendkernel.operator_catalog.COMMON_OPERATOR_NAMES` 定义了 TileLang、Ascend C 和 Triton 都提供的 78 个配对算子。每个后端的 `COMMON_OPERATORS` 都按同一组名称绑定到设备实现，导入时会校验名称和数量。跨后端配对使用共同集合，各后端专用算子继续由对应模块单独提供。

## 速度与精度

五方使用相同输入。单卡标准 192 组、边界 189 组，双卡 16 组各记两个 Rank，合计 397 组、413 条记录。场景包含别名和多步组合，例如 `gqa`、`prompt` 与 `inference` 共用因果注意力。未配对的 Ring Attention、独立 Split-KV 合并和策略损失等仍可查[原始场景](raw_torch.md#场景索引)。

标准形状 BF16 的部分端到端 P50 如下，单位为微秒。双卡取 Rank 0。粗体标出每行最低值，差距很小时需复测才能判断是否稳定。

| 场景 | raw | torch-npu | Triton | TileLang | Ascend C |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemm` | **40.32** | 60.95 | 124.91 | 170.70 | 216.97 |
| `bmm` | **43.64** | 79.36 | 121.29 | 152.67 | 202.52 |
| `rms_norm` | 179.15 | **73.81** | 150.24 | 226.23 | 251.99 |
| `swiglu` | 116.71 | **98.82** | 113.82 | 256.50 | 273.44 |
| `scatter` | **268.32** | 759.07 | 486.79 | 630.58 | 647.34 |
| `gqa` | 453.36 | **166.95** | 180.55 | 917.98 | 958.76 |
| `swiglu_backward` | 382.44 | **130.24** | 315.95 | 340.69 | 360.43 |
| `attention_backward` | 584.42 | **172.87** | 651.14 | 2241.01 | 2349.14 |
| `moe_ffn` | **525.57** | 654.49 | 994.42 | 5162.07 | 5427.73 |
| `adamw` | 298.35 | 246.49 | **219.78** | 315.96 | 335.13 |
| `topk_topp` | 621.91 | **139.00** | 473.49 | 530.99 | 547.60 |
| `w8a8` | 171.58 | **86.85** | 120.58 | 229.75 | 242.84 |
| `w8a16` | 138.57 | **93.91** | 317.32 | 257.78 | 269.43 |
| `w4a16` | **304.65** | 447.77 | 312.17 | 424.17 | 435.95 |
| `rms_norm_quant` | 496.70 | 154.95 | **122.56** | 764.65 | 791.28 |
| `paged_decode` | 902.43 | 251.28 | **168.62** | 1285.61 | 1338.06 |
| `sparse_attention` | 1184.53 | 174.52 | **167.61** | 1362.18 | 1362.09 |
| `mla_prolog` | 1136.99 | **412.10** | 1428.80 | 2871.03 | 3057.26 |
| `gemm_all_reduce` | **172.12** | 242.71 | 307.70 | 365.93 | 403.41 |
| `expert_parallel` | 681.72 | **358.37** | 998.26 | 1169.58 | 1222.79 |

GEMM 在此形状下 raw 最快。分页解码由 Triton 领先。Ascend C 在 381 条单卡记录中有 9 条快于 raw，双卡没有快于 raw 的记录，未出现同时领先其他四方的场景。以下各列是逐条计算的对照后端 P50 / Ascend C P50 的中位数，大于 1 表示 Ascend C 更快。

| 范围 | 条数 | 对 raw | 对 torch-npu | 对 Triton | 对 TileLang |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单卡标准 FP16 | 71 | 0.4511 | 0.3009 | 0.4920 | 0.9496 |
| 单卡标准 BF16 | 72 | 0.4344 | 0.2954 | 0.4912 | 0.9505 |
| 单卡标准 FP32 | 49 | 0.3797 | 0.3217 | 0.6178 | 0.9377 |
| 单卡边界 | 189 | 0.3922 | 0.2713 | 0.4811 | 0.9490 |
| 单卡合计 | 381 | 0.3990 | 0.2871 | 0.4966 | 0.9473 |
| 双卡标准 | 16 | 0.4887 | 0.4764 | 0.7884 | 0.9016 |
| 双卡边界 | 16 | 0.4486 | 0.4370 | 0.7562 | 0.9102 |
| 双卡合计 | 32 | 0.4623 | 0.4473 | 0.7627 | 0.9098 |

五方的 413 条记录全部通过[独立参考判定](../../benchmarks/validation/raw_torch/baseline.py)。参考通常用 CPU FP64 计算，按场景保留约定的中间舍入。逐输出检查形状、dtype、设备、有限值位置，并检查输入保持不变。离散结果和要求精确的搬运按值核对，其他输出的相对 L2 上限为 `max(torch.finfo(输出类型).eps, 2e-5)`。下表按输入档列出逐输出、逐记录的最大相对 L2，各列最大值可能来自不同场景。

| 输入档 | raw 对 CPU | torch-npu 对 CPU | Triton 对 CPU | TileLang 对 CPU | Ascend C 对 CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 3.1273e-4 | 5.6349e-4 | 5.3161e-4 | 3.1273e-4 | 3.1273e-4 |
| BF16 | 2.4609e-3 | 4.3192e-3 | 4.1118e-3 | 2.4609e-3 | 2.4609e-3 |
| FP32 | 2.0376e-7 | 2.0376e-7 | 2.0376e-7 | 2.0376e-7 | 2.0376e-7 |

## 运行五方对比

按[环境指南](../guides/environment.md)核对依赖和本次分配。以下命令在容器内仓库根目录执行，`python-tl` 需能加载全部后端。单卡和双卡分别确认启动许可，按分配设置可见设备。以下示例将两个形状档写入同一个新目录，每次双卡运行独立创建进程组。单项排查可追加 `--operator gemm --dtype bfloat16` 到单卡命令。

```bash
set -e
mkdir -p reports
out=$(mktemp -d "$PWD/reports/five-way.XXXXXXXX")
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
export TILELANG_CACHE_DIR=/tmp/tilelang-cache MPLCONFIGDIR=/tmp/mpl-tilelang
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120
for profile in standard boundary; do
    python-tl -m benchmarks.torch_npu --ascendc --profile "$profile" \
      --output "$out/local-$profile.jsonl"
    python-tl -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
      -m benchmarks.torch_npu --ascendc --suite distributed --profile "$profile" \
      --output "$out/distributed-$profile.jsonl"
done
```

两个形状档均完成后，用 Python 标准库离线合并两份单卡和四份双卡记录。汇总命令使用 Bash 花括号展开。

```bash
python3 -B -m benchmarks.triton_report "$out"/local-{standard,boundary}.jsonl \
  "$out"/distributed-{standard,boundary}-rank{0,1}.jsonl --output "$out/comparison.csv"
```

[计时入口](../../benchmarks/torch_npu.py) 使用 eager、种子 2026、2 个 CPU 线程，顺序为 raw、torch-npu、Triton、TileLang、Ascend C。先校验相同输入并记录内核名、精度、分块与启动块数，随后关闭记录，预热 10 次、测量 50 次。计时前和每次停表前同步 NPU，各通信路径开始前执行 barrier。编译、造数和精度检查排除在延迟之外，组合步骤与同步计入延迟。

## torch-npu

[原生入口](../../ascendkernel/torch_npu/__init__.py)检查设备、形状和 dtype。下表覆盖[清单](inventory.md)中的 29 个接口族，`+` 表示组合调用。设备上的 `npu_mm_all_reduce_base` 返回 161001，因此 `gemm_all_reduce` 实际使用 ReduceScatter 和 AllGather 两步。Sinkhorn 返回 561103，缺少独立内核配置，未计时。

<details>
<summary>展开原生接口、配对场景与限制</summary>

| 接口族 | 原生调用 | 配对场景及范围 |
| --- | --- | --- |
| MatMul | `npu_linear` | gemm、gemv、linear、small_m_gemm。矩阵乘接收 [M,K] 和 [K,N]，Linear 权重为 [N,K] |
| BatchMatMul | `npu_bmmV2` | bmm、strided_bmm，等批量三维矩阵 |
| GroupedMatmul | `npu_grouped_matmul` | grouped_gemm 复用 CannGroupedGemmBackend。CPU int64 行数包含空组。moe_ffn 使用设备端组边界 |
| QuantMatmul | `npu_quant_matmul` | w8a8，左右 INT8 行、FP32 逐行比例，CANN 要求输出 FP16 或 BF16，raw 也做同样的最终转换 |
| WeightQuantBatchMatmul | `npu_weight_quant_batchmatmul` | w8a16、w4a16。W4 原始字节低位优先，包含拆包、转置和 `npu_convert_weight_to_int4pack` 的耗时 |
| DynamicQuant | `npu_dynamic_quant` | dynamic_quant、quant_transpose，INT8 编码与 FP32 比例。零行比例为 1 |
| RMSNorm | `npu_rms_norm` | rms_norm、qk_norm，最后一维缩放 |
| AddRmsNorm | `npu_add_rms_norm` | add_rms_norm，同时返回归一化结果与残差和 |
| AddRmsNormQuant | `npu_add_rms_norm_dynamic_quant` | add_rms_norm_quant、rms_norm_quant，后者传入零残差。FP32 归一化后直接量化 |
| SwiGlu | `npu_swiglu`、`npu_swiglu_backward` | swiglu、swiglu_backward，适配 raw 的 [value,gate] 半区顺序，换序计时 |
| SwiGluQuant | `npu_swiglu_quant` | swiglu_quant，使用单组全 1 平滑参数，将原生乘数转换为反量化比例 |
| RotaryPositionEmbedding | `npu_rotary_mul` | rope、qk_rope、qk_norm_rope，BSHD 全宽半区旋转，表为 [S,D] |
| Scatter / ScatterUpdate | `npu_scatter_nd_update` | scatter、cache_write、mla_cache、rope_cache、qk_norm_rope_cache。唯一目标位置，输入缓存保留，复制和坐标转换计时 |
| FlashAttentionScore | `npu_fusion_attention` | mha、gqa，BSHD 对应原生 BSND，右对齐因果掩码 |
| FlashAttentionScoreGrad | `npu_fusion_attention` + `npu_fusion_attention_grad` | attention_backward，非因果、无 dropout，含重算前向统计和 dQ、dK、dV |
| PromptFlashAttention | `npu_prompt_flash_attention` | prompt，因果 GQA 预填充 |
| IncreFlashAttention | `npu_incre_flash_attention` | mqa_decode，单个查询，共享 KV |
| FusedInferAttentionScore | `npu_fused_infer_attention_score` | inference、paged_decode。非对齐头维补零至 16 倍数，保留原缩放并裁剪。分页长度转主机列表的同步计时 |
| SparseFlashAttention | `npu_sparse_flash_attention` | sparse_attention，单个 512 维共享 KV 头，显式选择 128 个位置。芯片要求 attention_mode=2，附加零值 64 维位置分量 |
| LightningIndexer | `npu_lightning_indexer` | lightning_indexer，128 维索引头，比较 Top-64 的位置及顺序 |
| MlaProlog | `npu_mla_prolog` | mla_prolog，BF16，隐藏宽度 7168，Q/KV 潜变量宽度 1536/512，8 个头，页长 128。含权重布局转换、相邻对重排和两份缓存复制 |
| MoeGatingTopK | `npu_moe_gating_top_k`、`npu_moe_gating_top_k_softmax` | grouped_topk、router、moe_topk_route、topk_normalize。分组按前两名之和筛选，偏置只参与选路 |
| MoeInitRouting | `npu_moe_init_routing` | permute_tokens、topk_permute，返回稳定专家顺序和到原始路径的映射 |
| MoeFinalizeRouting | `npu_moe_finalize_routing` | unpermute_reduce，按路由权重合并。另测 `npu_moe_token_permute` / `npu_moe_token_unpermute` |
| MoeDistributeDispatch | `npu_moe_distribute_dispatch_v2` | expert_parallel 的发送阶段，每 Rank 一个专家，Top-2，含本地 SwiGLU FFN |
| MoeDistributeCombine | `npu_moe_distribute_combine_v2` | expert_parallel 的回传阶段。与分发配对执行，共用一条端到端记录 |
| MatmulAllReduce | `npu_mm_all_reduce_base` | gemm_all_reduce。Ascend910_9392 上该入口返回 161001，安装包缺少本芯片的 MatmulAllReduce 配置。实测为 `npu_mm_reduce_scatter_base` + `all_gather_into_tensor`，无单算子成绩 |
| AllGatherMatmul | `npu_all_gather_base_mm` | all_gather_gemm，在首维拼接后乘各 Rank 的权重 |
| MatmulReduceScatter | `npu_mm_reduce_scatter_base` | gemm_reduce_scatter，乘积求和后按首维等分 |

</details>

此版本在调用 `npu_bmmV2`、`npu_transpose`、`npu_moe_init_routing` 和 `npu_mla_prolog` 等接口时给出弃用或迁移提示。内部格式开关沿用镜像默认值，`npu_format_cast` 可能返回基础布局。这里没有将目标 NZ 布局作为实测前提。仅验证单节点，未测跨节点通信、Graph 或 Compile。 详见[双方原始报告](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/developer_reference/torch_npu.md)。

## Triton-Ascend

[场景注册表](../../benchmarks/validation/triton.py)将别名映射到实现。稀疏注意力和分页解码直接寻址，反向包含重算。矩阵分块记录对应三方验证时的版本。详见[三方原始报告](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/developer_reference/triton_ascend.md)。

<details>
<summary>展开 Triton 入口、分块与边界条件</summary>

| 清单范围 | 实现入口 | 分块与约束 |
| --- | --- | --- |
| §3、B 组矩阵和后处理 | [matmul](../../ascendkernel/triton/matmul.py)、[llm](../../ascendkernel/triton/llm/compositions.py) | GEMM 和 BMM 共享 FP32 累加，M/N 取 16–128、K 取 16–64 的二次幂。BMM 的 [B,M,K]、[B,K,N] 支持转置和跨步，反向用同一内核。Grouped GEMM 复用 64×128×64。多投影包含拼权重和拆分，偏置、残差、激活等按场景组合 |
| §4–6、A 组向量 | [normalization](../../ascendkernel/triton/normalization.py)、[llm/vector](../../ascendkernel/triton/llm/vector.py)、[regularization](../../ascendkernel/triton/regularization.py) | RMSNorm 每块至多 16 行，按宽度收缩以适配片上缓冲。SiLU、精确及近似 GELU、GeGLU 正反向每块 512 个元素，门控顺序 [值, 门]。缩放掩码 Softmax 的 True 表示保留，全遮蔽输出与梯度均为零，反向复用 Softmax 内核。转置 32×32，缓存散写按 256 元素分块，目标位置要求唯一 |
| A05、A06、A12、B09–B12 | [llm/quantization](../../ascendkernel/triton/llm/quantization.py) | 动态量化逐行融合 RMSNorm、Add RMSNorm、SwiGLU 或转置，输出宽度至多 8192。INT8 半步取偶、零行 scale 为 1。W8A8 用 32×64×64 INT32 累加和 FP32 缩放。W8A16 和低半字节优先的有符号 W4A16 先解码再做 FP32 GEMM，含中间权重物化 |
| C01–C03、稠密预填充与解码 | [attention](../../ascendkernel/triton/attention.py)、[attention_backward](../../ascendkernel/triton/attention_backward.py) | 连续 BSHD，布尔 [B,Sq,Sk] 掩码，右对齐因果位置。64×64 前向，32×32 反向，尾块限制读写。全遮蔽和首块无有效键均受测。dK/dV 按 KV 头和键块归属，在 FP32 中累加同组查询头后写回。反向计入重算和 PyTorch 行归约 |
| C04–C09 中的 MLA 前处理、稀疏选择、分页和缓存 | [llm/decode](../../ascendkernel/triton/llm/decode.py)、[sparse_attention](../../ascendkernel/triton/sparse_attention.py) | 稀疏 [B,Q,K] 索引或单 token 页表 [B,blocks] 直接寻址，每次读 16 个键，头宽至多 512，空行返回 0。Lightning Indexer 复用打分内核，稳定排序取前 64。MLA Prolog 仅单批 BF16，含投影、归一化、旋转、潜变量与位置缓存写入 |
| D 组路由与专家 | [llm/routing](../../ascendkernel/triton/llm/routing.py) | Top-2 并列优先小编号，分组模式 8 个专家分为 4 组，选 2 组，偏置只参与选路。计数至多 8192 个有效路由 ID。稳定排序和前缀和调用 PyTorch，重排、分组乘、门控和加权合并调用 Triton。部分整数排序由运行时调度到 AiCPU |
| E 组损失、更新与过滤 | [loss](../../ascendkernel/triton/loss.py)、[optimizer](../../ascendkernel/triton/optimizer.py)、[llm/routing](../../ascendkernel/triton/llm/routing.py) | 复用交叉熵、AdamW 和 Softmax。线性 CE 与 LogProb 计入显式投影和中间 logits。Top-K / Top-P 含排序、累加、重新归一化和散写 |
| §13 和跨卡专家 | [llm/distributed](../../ascendkernel/triton/llm/distributed.py) | 两个 Rank 上 HCCL 负责通信，Triton 负责 GEMM 和专家计算。每 Rank 一个专家，分发按容量填充，两次交换。没有测量通信重叠或单内核通算融合 |

</details>

## TileLang-Ascend

[场景注册表](../../benchmarks/validation/tilelang.py)覆盖的路径在四方验证中捕获了 14 个内核名。注意力会显式保存分数矩阵，分页和稀疏路径先收集 KV，比较时需计入这些工作。详见[离线环境](../guides/environment.md#tilelang-离线环境)和[四方原始报告](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/developer_reference/tilelang_ascend.md)。

<details>
<summary>展开 TileLang 入口、分块与边界条件</summary>

| 清单范围 | 入口 | 执行路径与限制 |
| --- | --- | --- |
| §3、B 组投影 | [matmul](../../ascendkernel/tilelang/matmul.py) | GEMM、GEMV、BMM 和反向共用 64×64×32 Cube 分块，浮点输入用 FP32 累加。支持跨步矩阵，计入连续化、补零、裁剪和转置开销。FP32 与 INT8 采用转置右矩阵。分组乘先读取行数，再逐组调用，跳过空组。多投影先拼权重再拆输出 |
| §4–6、A 组归一化与损失 | [normalization](../../ascendkernel/tilelang/normalization.py) | 将单行 FP32 RMSNorm 扩展至多行、跨步、尾块和梯度。每个向量单元处理 8×512 或 2×2048 的 FP32 块。宽度超过 2048 时由 TileLang 计算分块统计量，PyTorch 合并。LayerNorm 先去均值。交叉熵和目标 LogProb 复用行求和，线性投影会物化 logits |
| §5、A 组门控、B11、E 组更新 | [vector](../../ascendkernel/tilelang/vector.py) | SiLU、Sigmoid、近似 GELU、SwiGLU 和 AdamW 按 2048 元素分块。门控顺序为值、门。GeGLU 通过 PyTorch erf 与 TileLang 加权组合。AdamW 在一次内核调用中写入新参数和两个 FP32 矩。转置 32×32，索引搬运按 32 个元素分块。散写要求有效且唯一的目标位置 |
| A05、A06、A12 和量化投影 | [quantization](../../ascendkernel/tilelang/quantization.py) | 动态量化以 TileLang 归约绝对最大值，PyTorch 实现半步取偶，零行比例为 1。量化转置同步转置比例。W8A8 在 Cube 用 INT32 累加，FP32 缩放。W4A16 复用低半字节优先的有符号 INT4 解包，和 W8A16 一样先物化 FP32 权重再投影 |
| A07–A09、C 组注意力 | [attention](../../ascendkernel/tilelang/attention.py) | BSHD 布局，FP32 BMM、Softmax、BMM，显式保存分数矩阵，最多 2048 个键。因果掩码右对齐，布尔 True 表示保留，全遮蔽行的输出和梯度为零。反向包含重算。分页单 token 解码与稀疏注意力先由 PyTorch 收集 KV。RoPE 用前后半维旋转。MLA Prolog 限单批 BF16，含投影、归一化、旋转和缓存写入 |
| D 组路由、E 组采样 | [routing](../../ascendkernel/tilelang/routing.py) | Top-2 同分优先较小编号。分组模式为 8 个专家分 4 组，取 2 组，偏置仅影响排序。每次计数最多 2048 个有效路由 ID。TileLang 执行概率、计数归约、重排、加权合并和专家投影。稳定排序、前缀和及 Top-P 截断使用 PyTorch |
| §13 跨卡 | [共享通信](../../ascendkernel/core/distributed/compositions.py) | 复用 HCCL 集合通信，分别接入 Triton 和 TileLang 的矩阵乘与门控。每 Rank 一个专家，含两次交换和容量填充。无通信重叠假设。原生 GEMM-AllReduce 沿用阶段 2 的 ReduceScatter 加 AllGather 路径 |

</details>

## Ascend C

[场景注册表](../../benchmarks/validation/ascendc.py)连接 Cube 与向量两个设备入口。首次五方验证捕获了 14 种计算或搬运操作，所有场景都调用了 Ascend C，部分步骤由 PyTorch 或 HCCL 完成。详见[五方原始报告](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/developer_reference/ascendc.md)。

`ascendkernel.ascendc` 现在也导出 Triton 的专用入口，包括分页缓存、变长和稀疏注意力、采样、卷积、线性注意力以及 FP8/FP4 量化。共同算子继续通过 `ascendkernel.core.ops` 选择 Ascend C Cube、向量或打包内核，专用入口集中在 `ascendkernel.ascendc.aligned` 的对齐表中，因而三类入口可以使用同一组输入契约和验证用例。

<details>
<summary>展开 Ascend C 主机分块、设备执行与内存约束</summary>

| 清单范围 | 设备执行和主机分块 | 组合步骤与约束 |
| --- | --- | --- |
| §3、B 组矩阵 | [Cube](../../ascendkernel/ascendc/cube.h) 按 M、N、K 的 64×64×32 分块，最多启动 24 个块。两个输入均沿 K 连续，GM 到 L1 按 ND 转 NZ，LoadData 送入 L0A、L0B，Mmad 累加后由 Fixpipe 写回 | [主机端](../../ascendkernel/core/ops/matmul.py) 接受跨步 BMM，计入补零、NK 权重排列、连续化、裁剪和舍入。FP16、BF16、FP32 矩阵使用 FP32 累加。补齐后的 K 不超过 65535。按组投影读取计数后逐组调用，跳过空组。偏置、残差、激活和投影拆分按场景组合 |
| §4–6、A 组归一化与概率 | [向量](../../ascendkernel/ascendc/vector.h) 最多 48 个块，每块循环处理 FP32 行。行宽补至 512 或 2048，RMSNorm 按有效列数求均值。Softmax 先减去最大值，行求和及最大绝对值提供分块统计量 | [归一化](../../ascendkernel/core/ops/normalization.py) 的超宽行由 PyTorch 合并分块结果。LayerNorm 先去均值，缩放掩码的 True 表示保留，整行无有效键时结果及梯度均为零 |
| §5、B11、E 组 | [向量](../../ascendkernel/core/ops/vector.py) 按 2048 个元素执行 SiLU、Sigmoid、GELU 近似、SwiGLU、双项加权及 AdamW。转置使用 32×32 分块，索引搬运按行处理，每次至多 2048 个元素 | GeGLU 组合 PyTorch erf，GLU 按值、门拼接。AdamW 一次设备调用返回新参数与两个 FP32 矩。交叉熵与目标 log 概率复用行归约，线性损失显式物化 logits |
| A05、A06、A12、B09–B12 | 动态 INT8 使用向量归约，W8A8 使用 Cube INT32 累加与 FP32 缩放 | [量化](../../ascendkernel/core/ops/quantization.py) 的零行比例为 1，半步取偶由 PyTorch 完成。W4A16 先解包有符号低半字节优先的权重，和 W8A16 一样先物化 FP32 权重 |
| A07–A09、C 组 | [注意力](../../ascendkernel/core/ops/attention.py) 以 BSHD 为输入。前向执行两次 Cube BMM 和向量 Softmax。反向重算，dQ、dK、dV 使用同一后端。RoPE 前后半维旋转，缓存写入使用向量散写 | 显式保存分数矩阵，最多 2048 个键。因果掩码右对齐。分页单 token 和稀疏读取先由 PyTorch 收集 KV。MLA Prolog 限单批 BF16。缓存目标位置必须有效且唯一 |
| D 组路由、E 组采样 | [路由](../../ascendkernel/core/ops/routing.py) 使用向量概率、计数、重排和加权合并，专家投影使用 Cube。每次计数至多 2048 个有效路由 ID | Top-2 并列选小编号。分组模式从 4 组共 8 个专家中选 2 组。稳定排序、前缀和、Top-P 截断由 PyTorch 处理。运行时会把部分整数排序调度到 AiCPU |
| §13 多卡 | [HCCL 组合](../../ascendkernel/core/distributed/compositions.py) 按场景组合 AllGather、AllReduce、ReduceScatter 或两次等分 AllToAll，设备执行投影和门控 | 一个 Rank 一个专家，计入容量填充和通信等待。没有测量通信重叠 |

通用浮点入口要求非空、同设备、同精度，输入保留原值。索引为 INT64，设备搬运的行号需可用 INT32 表示。底层连续缓冲区按 32 位元素偏移寻址，转置补齐后每维至多 524288。Cube 使用 L1 和 L0 局部张量，向量内核用 TPipe 初始化流水线和六个 2048 元素 FP32 缓冲区。两个入口不要求调用方提供全局工作区。PyTorch 负责输出、临时张量及其生命周期。主机在布局转换提交后获取当前 ACL 流，内核内部显式同步搬运与计算，调用者可在非默认流执行。

</details>
