# 阶段 2 · torch-npu 对照验证

[算子清单](llm_operator_inventory.md) 的 §17.3 包含 29 个接口族。以下按矩阵、向量、注意力、专家和通信逐一核对。入口为 [ascendkernel.torch_npu](../../ascendkernel/torch_npu/__init__.py)。包名与外部扩展 `torch_npu` 分开，只有原生入口需要安装扩展。调用前检查设备、形状与 dtype，CPU 输入会报错。

## 对照关系

同一行中用加号连接的 API 包含多步操作。列出的名称均为 Python 扩展函数，实际调度的设备 Kernel 数需要单独 profiling。表中每个族至少给出一个可运行场景，单独标明替代组合。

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

同时对照 LayerNorm、Gemma RMSNorm、Add LayerNorm、GeGLU、SiLU、近似 GELU、掩码 Softmax、转置、矩阵后处理与投影、线性 LogProb、交叉熵、Top-K/Top-P、专家计数和 AdamW 等路径。普通 ATen 原语沿用 [raw 基线](raw_torch_extended.md)。没有对应扩展接口或契约不同的阶段 1 场景不计为原生结果。额外尝试的 `npu_mhc_sinkhorn` 在本镜像返回 561103，缺少独立内核配置，未计时。该限制不影响上表的 29 个族。

## 运行与判定

按 [AGENTS.md](../../AGENTS.md) 完成资源申请和启动核验后，在已分配节点的 CANN 9.1 容器内从仓库根目录运行。单卡和每个 torchrun 使用独立进程。一次 torchrun 保持同一通信组直到所有 dtype 和形状完成。

```bash
export OMP_NUM_THREADS=2 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest -q tests/test_torch_npu.py
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 -m pytest -q tests/test_torch_npu_distributed.py
for profile in standard boundary; do
    ASCEND_RT_VISIBLE_DEVICES=0 python -m benchmarks.torch_npu --profile "$profile" --output "local-$profile.jsonl"
    ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 -m benchmarks.torch_npu --suite distributed --profile "$profile" --output "distributed-$profile.jsonl"
done
```

- 单算子筛选示例为 `--operator gqa --dtype bfloat16`。显式选择没有匹配场景的组合会报错。默认固定种子 2026，采用 eager 模式。单卡按功能选择 FP16、BF16 和 FP32，矩阵量化、FlashAttention、专家排列及多卡通信以 FP16/BF16 为主，MLA Prolog 只用 BF16。标准与边界覆盖非连续 BMM、奇数宽度、单 token、空组、跨页解码等。掩码 Softmax 只测标准对齐形状。
- [用例](../../validation/torch_npu.py) 共用同一份已舍入输入。[特殊输入](../../validation/torch_npu_special.py) 对齐原生维度和舍入位置。独立 CPU 参考通常使用 FP64，指定 FP32 输出时按对应契约转换。两侧各自检查设备、形状、dtype、输入不变性和数值。整数、索引与排列严格相等，浮点相对 L2 上限为 max(输出 dtype 的 epsilon, 2e-5)。融合量化特意避开正好处在两编码中点的浮点歧义，零行另测。两侧直接差异另外记录。
- [计时](../../benchmarks/torch_npu.py) 包含 Python 调用、布局转换、组合中的辅助操作与必要的复制。预热 10 次、测量 50 次。每轮停止计时及读取结果前同步 NPU。速度比为同 Rank 的 raw P50 除以原生路径 P50，大于 1 表示加速。峰值额外字节取相应测量期间 PyTorch NPU 分配器的峰值减起始分配量，包含预热，不代表整卡占用。
- 每个 JSONL 保留输入形状、步长、方向、原生 API、软件环境、Rank、P50/P95/P99 和逐输出的相对 L2、余弦、最大绝对误差、P99 绝对误差及有限值掩码一致性。多卡给文件名添加 `-rank0` 等后缀。不同 Rank 的测量保留为独立记录，同一集体通信只计一个场景。

## 本次实测

在自动分配的单节点上使用 Ascend910_9392、AArch64、Python 3.12.13、torch 2.14.0+cpu、torch_npu 2.14.0、CANN 9.1.0。容器镜像为 `hyper-parallel-npu:cann9.1.0-torch214`，摘要前缀为 `3517e0942670`。镜像的 HyperParallel 同时存在 0.1.0 和 1.2.0.dev0 两份安装元数据，本次算子路径没有使用 HyperParallel。

本地导出的 CSV 覆盖单卡 72 个场景和双卡 4 个场景。单卡标准 192 条、边界 189 条，双卡每个 Rank 16 条，共 413 条。按场景、dtype 和形状档位去重后为 397 组。多输出的相对 L2 和最大绝对误差取各输出中的最大值。CSV 保留每个 Rank 的结果，`dtype` 表示用例精度档位，W8A8 以输出精度标注。

| 精度 | 单卡标准形状加速场景 | 逐场景 P50 加速比中位数 | 全部记录中原生对 raw 的最大相对 L2 | 原生对 CPU 的最大相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 43 / 71 | 1.27× | 6.60e-4 | 5.63e-4 |
| BF16 | 45 / 72 | 1.39× | 4.68e-3 | 4.32e-3 |
| FP32 | 21 / 49 | 0.95× | 1.52e-7 | 2.04e-7 |

下表摘录标准 BF16 形状。最后八行是双卡，其余行是单卡。GQA 输入为 [2,128,4,64]，KV 头数为 2。稀疏注意力为 4 个查询、16 个头、256 个可选 KV 位置。双卡矩阵为 [256,512] 和 [512,512]，专家路径每 Rank 32 个 token，隐藏宽度 1024。

| 场景 | Rank | raw P50 (μs) | 原生路径 P50 (μs) | 加速比 | 原生对 raw 的相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemm | 0 | 38.70 | 58.03 | 0.67× | 0 |
| grouped_gemm | 0 | 107.08 | 199.11 | 0.54× | 1.91e-08 |
| rms_norm | 0 | 163.78 | 72.11 | 2.27× | 0 |
| swiglu | 0 | 109.14 | 93.39 | 1.17× | 0 |
| gqa | 0 | 435.85 | 157.75 | 2.76× | 0.00191 |
| attention_backward | 0 | 620.27 | 170.32 | 3.64× | 0.00271 |
| moe_ffn | 0 | 484.29 | 608.42 | 0.80× | 0.00422 |
| w8a8 | 0 | 165.99 | 84.07 | 1.97× | 0 |
| w4a16 | 0 | 301.78 | 447.67 | 0.67× | 0 |
| dynamic_quant | 0 | 367.11 | 101.95 | 3.60× | 0 |
| paged_decode | 0 | 851.95 | 225.42 | 3.78× | 0.00226 |
| sparse_attention | 0 | 1161.19 | 172.12 | 6.75× | 0.00265 |
| mla_prolog | 0 | 1082.38 | 402.53 | 2.69× | 0.000364 |
| gemm_all_reduce | 0 | 159.49 | 233.06 | 0.68× | 2.16e-05 |
| all_gather_gemm | 0 | 280.11 | 203.82 | 1.37× | 0 |
| gemm_reduce_scatter | 0 | 140.43 | 205.28 | 0.68× | 0 |
| expert_parallel | 0 | 752.40 | 373.71 | 2.01× | 0.00404 |
| gemm_all_reduce | 1 | 160.37 | 233.59 | 0.69× | 2.16e-05 |
| all_gather_gemm | 1 | 278.63 | 203.47 | 1.37× | 0 |
| gemm_reduce_scatter | 1 | 141.39 | 205.29 | 0.69× | 3.05e-05 |
| expert_parallel | 1 | 751.51 | 373.76 | 2.01× | 0.0041 |

测试包含低延迟小形状，Python 调用、重排、数据转换和同步成本都可能影响排序。例如 W4A16 的重打包、Grouped GEMM 的组边界准备和本地 MoE 的索引排序均计入延迟。运行日志提示部分整数排序在 AiCPU 执行。显式调用原生接口在这些场景下可能更慢，单次测量结果仅适用于上表环境与输入。不同形状之间的中位数不能用于推算整模型吞吐。

此版本在调用 `npu_bmmV2`、`npu_transpose`、`npu_moe_init_routing` 和 `npu_mla_prolog` 等接口时给出弃用或迁移提示。内部格式开关沿用镜像默认值，`npu_format_cast` 可能返回基础布局。这里没有将目标 NZ 布局作为实测前提。仅验证单节点，未测跨节点通信、Graph 或 Compile。
