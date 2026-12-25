# 阶段 3 · Triton-Ascend 三方对比

本文记录该阶段的实现和数据。GEMM、RMSNorm 和 SwiGLU 的后续改动见[推理优化和同机复测](llm_tuning.md)。

[算子清单](llm_operator_inventory.md) 中，阶段 3 以 [torch-npu 接口和场景](torch_npu.md) 为三方对比范围。实测 72 个单卡场景和 4 个双卡场景，覆盖阶段 2 的 29 个接口族。合并两种形状和支持的 dtype 后有 397 组用例，双卡逐 Rank 记录，共 413 条结果。逐行核对阶段 2 的算子、方向、输入形状、原生接口、dtype、形状档和 Rank，无遗漏或重复。三条路径均在本轮重测。

[注册表](../../validation/triton_ascend.py) 按场景名给出调用路径。同一数学运算可对应多个原生入口，例如 `gqa`、`prompt`、`inference` 共用因果 FlashAttention，`permute_tokens` 和 `moe_permute` 共用重排。场景数包含这些别名。[阶段 1](raw_torch_extended.md) 的 218 个单卡和 18 个分布式 raw 场景中，未进入阶段 2 配对的原语、模拟格式等沿用各自的参考和独立测试。不能由本表推断清单里的 61 项融合都已实现为单个内核。

## 实测结论

速度比为对照路径 P50 除以 Triton P50，大于 1 代表 Triton 更快。下表按记录等权统计，每列分别取中位数。标准和边界形状合计 381 条单卡记录，Triton 快于 raw 的有 174 条，快于原生的有 89 条，同时快于两者的有 58 条。双卡的 32 条记录均比两条对照路径慢。各算子计算规模差异很大，记录中位数不代表整网加速比。

| 场景 | 条数 | 对 raw 中位速度比 | 对 torch-npu 中位速度比 | 同时更快 |
| --- | ---: | ---: | ---: | ---: |
| 单卡标准 FP16 | 71 | 1.017 | 0.649 | 12 |
| 单卡标准 BF16 | 72 | 0.999 | 0.640 | 11 |
| 单卡标准 FP32 | 49 | 0.728 | 0.567 | 3 |
| 单卡边界，全部精度 | 189 | 0.938 | 0.640 | 32 |
| 双卡标准，FP16 / BF16 | 16 | 0.614 | 0.636 | 0 |
| 双卡边界，FP16 / BF16 | 16 | 0.623 | 0.605 | 0 |

以下取标准形状、BF16、Rank 0，延迟为微秒。双卡的完整结果按 Rank 分列保留。接近 1 倍的差异应结合 P95、P99 和重复运行评估。

| 场景 | raw P50 | torch-npu P50 | Triton P50 | 对 raw | 对 torch-npu |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemm | 33.49 | 53.85 | 123.37 | 0.27 | 0.44 |
| rms_norm | 158.60 | 70.14 | 134.02 | 1.18 | 0.52 |
| scaled_masked_softmax | 217.83 | 189.09 | 122.38 | 1.78 | 1.55 |
| attention_backward | 605.29 | 172.23 | 660.51 | 0.92 | 0.26 |
| grouped_topk | 433.97 | 142.29 | 116.90 | 3.71 | 1.22 |
| moe_ffn | 473.52 | 590.09 | 940.66 | 0.50 | 0.63 |
| swiglu_quant | 436.06 | 199.05 | 111.99 | 3.89 | 1.78 |
| rms_norm_quant | 491.01 | 149.11 | 115.74 | 4.24 | 1.29 |
| paged_decode | 808.26 | 213.14 | 156.63 | 5.16 | 1.36 |
| sparse_attention | 1197.37 | 163.39 | 159.59 | 7.50 | 1.02 |
| mla_prolog | 1130.18 | 407.35 | 1485.35 | 0.76 | 0.27 |
| expert_parallel，双卡 | 709.42 | 379.35 | 1022.60 | 0.69 | 0.37 |

在这些输入上，分页解码、融合 RMSNorm 量化、SwiGLU 量化和分组路由值得优先复测。矩阵投影、反向重算、本地专家和多卡组合保留对照路径更稳妥。以 BF16 GEMM 的 [256,512] × [512,512] 为例，按 2MNK / P50 计算，三方端到端吞吐约为 4.01、2.49、1.09 TFLOP/s。计时含调度和同步，无法从这些数值单独推断硬件利用率。

### 精度

所有 413 条记录通过 [独立参考判定](../../validation/raw_torch.py)。对每个输出先核对形状、dtype、设备、有限值位置与输入保持情况。参考通常使用 CPU FP64，按场景保留指定中间舍入。整数码、索引和离散拷贝要求精确一致，其他输出相对 L2 上限为 `max(torch.finfo(输出类型).eps, 2e-5)`。随后再比较同一设备上各实现之间的差异。下表逐输出、逐记录取最大相对 L2，各列最大值可来自不同场景。

| 输入档 | raw 对 CPU | torch-npu 对 CPU | Triton 对 CPU | Triton 对 raw | Triton 对 torch-npu |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 3.1273e-4 | 5.6349e-4 | 5.3161e-4 | 6.6005e-4 | 5.8566e-4 |
| BF16 | 2.4609e-3 | 4.3192e-3 | 4.1118e-3 | 4.4341e-3 | 4.6763e-3 |
| FP32 | 2.0376e-7 | 2.0376e-7 | 2.0376e-7 | 1.0558e-7 | 1.5239e-7 |

Triton 相对 CPU 的最大误差出现在边界 BF16 `moe_ffn`。相对 torch-npu 的最大误差来自边界 BF16 `expert_parallel`。不同路径的分组矩阵乘、激活及通信舍入位置可能不同。

## 实现与约束

通用浮点输入为同一 NPU 上的 FP16、BF16 或 FP32 非空连续张量。BMM 另支持跨步视图。具体精度以接口及 [配对条件](../../validation/torch_npu.py) 为准。缓存、残差和优化器场景保留输入，返回更新后的副本。索引、量化、路由、解码和通信组合的验证范围是前向。可微入口另测梯度。

| 清单范围 | 实现入口 | 分块与约束 |
| --- | --- | --- |
| §3、B 组矩阵和后处理 | [matmul](../../ascendkernel/triton/matmul.py)、[llm](../../ascendkernel/triton/llm.py) | GEMM 和 BMM 共享 FP32 累加，M/N 取 16–128、K 取 16–64 的二次幂。BMM 的 [B,M,K]、[B,K,N] 支持转置和跨步，反向用同一内核。Grouped GEMM 复用 64×128×64。多投影包含拼权重和拆分，偏置、残差、激活等按场景组合 |
| §4–6、A 组向量 | [normalization](../../ascendkernel/triton/normalization.py)、[llm_vector](../../ascendkernel/triton/llm_vector.py)、[regularization](../../ascendkernel/triton/regularization.py) | RMSNorm 每块至多 16 行，按宽度收缩以适配片上缓冲。SiLU、精确及近似 GELU、GeGLU 正反向每块 512 个元素，门控顺序 [值, 门]。缩放掩码 Softmax 的 True 表示保留，全遮蔽输出与梯度均为零，反向复用 Softmax 内核。转置 32×32，缓存散写按 256 元素分块，目标位置要求唯一 |
| A05、A06、A12、B09–B12 | [llm_quantization](../../ascendkernel/triton/llm_quantization.py) | 动态量化逐行融合 RMSNorm、Add RMSNorm、SwiGLU 或转置，输出宽度至多 8192。INT8 半步取偶、零行 scale 为 1。W8A8 用 32×64×64 INT32 累加和 FP32 缩放。W8A16 和低半字节优先的有符号 W4A16 先解码再做 FP32 GEMM，含中间权重物化 |
| C01–C03、稠密预填充与解码 | [attention](../../ascendkernel/triton/attention.py)、[attention_backward](../../ascendkernel/triton/attention_backward.py) | 连续 BSHD，布尔 [B,Sq,Sk] 掩码，右对齐因果位置。64×64 前向，32×32 反向，尾块限制读写。全遮蔽和首块无有效键均受测。dK/dV 按 KV 头和键块归属，在 FP32 中累加同组查询头后写回。反向计入重算和 PyTorch 行归约 |
| C04–C09 中的 MLA 前处理、稀疏选择、分页和缓存 | [llm_decode](../../ascendkernel/triton/llm_decode.py)、[sparse_attention](../../ascendkernel/triton/sparse_attention.py) | 稀疏 [B,Q,K] 索引或单 token 页表 [B,blocks] 直接寻址，每次读 16 个键，头宽至多 512，空行返回 0。Lightning Indexer 复用打分内核，稳定排序取前 64。MLA Prolog 仅单批 BF16，含投影、归一化、旋转、潜变量与位置缓存写入 |
| D 组路由与专家 | [llm_routing](../../ascendkernel/triton/llm_routing.py) | Top-2 并列优先小编号，分组模式 8 个专家分为 4 组，选 2 组，偏置只参与选路。计数至多 8192 个有效路由 ID。稳定排序和前缀和调用 PyTorch，重排、分组乘、门控和加权合并调用 Triton。部分整数排序由运行时调度到 AiCPU |
| E 组损失、更新与过滤 | [loss](../../ascendkernel/triton/loss.py)、[optimizer](../../ascendkernel/triton/optimizer.py)、[llm_routing](../../ascendkernel/triton/llm_routing.py) | 复用交叉熵、AdamW 和 Softmax。线性 CE 与 LogProb 计入显式投影和中间 logits。Top-K / Top-P 含排序、累加、重新归一化和散写 |
| §13 和跨卡专家 | [llm_distributed](../../ascendkernel/triton/llm_distributed.py) | 两个 Rank 上 HCCL 负责通信，Triton 负责 GEMM 和专家计算。每 Rank 一个专家，分发按容量填充，两次交换。没有测量通信重叠或单内核通算融合 |

本机原生 `gemm_all_reduce` 使用 `npu_mm_reduce_scatter_base` 加 `all_gather_into_tensor`，原因见[阶段 2 的芯片限制](torch_npu.md)。该机缺少原生 Sinkhorn 内核，故不列入三方对比。边界形状的缩放掩码 Softmax 另做 Triton 单测。其他未配对的清单项包括独立 Split-KV 合并、Ring Attention、量化分发、MegaMoE、策略损失等，不计为三方完成项。

## 复现

设备为 AArch64 主机上的 Ascend910_9392。镜像 `hyper-parallel-npu:cann9.1.0-torch214`，镜像 ID 前缀 `3517e0942670`。CANN 9.1.0，Python 3.12.13，torch 2.14.0+cpu，torch_npu 2.14.0，triton-ascend 3.2.1，Triton 3.2.0。采用 eager，随机种子 2026，两个 CPU 线程。编译使用仓库 [C++20 包装器](../../scripts/triton_cxx20_compiler.sh) 适配当前 ATen 头文件。

按 [AGENTS.md](../../AGENTS.md) 及共享规则取得分配，每次启动前重新核验宿主机、容器和启动许可。下列命令在获准节点的 `hyper-parallel-cann9.1-env` 容器内、仓库根目录执行。单卡和双卡各自独立启动。标准形状与边界形状分别把 `profile` 设为 `standard` 和 `boundary` 跑一遍。输出文件同名时会覆盖。

```bash
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
export OMP_NUM_THREADS=2 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120
profile=standard
ASCEND_RT_VISIBLE_DEVICES=0 python -m benchmarks.torch_npu --triton --profile "$profile" --output "local-$profile.jsonl"
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes=1 --nproc-per-node=2 -m benchmarks.torch_npu --triton --suite distributed --profile "$profile" --output "distributed-$profile.jsonl"
```

单项可追加 `--operator swiglu_quant --dtype bfloat16`。省略 `--triton` 保留阶段 2 行为，无需加载 Triton。测试和离线汇总分别如下。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest -q
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes=1 --nproc-per-node=2 -m pytest -q tests/test_torch_npu_distributed.py
python -m benchmarks.triton_report local-standard.jsonl local-boundary.jsonl distributed-*-rank*.jsonl --output comparison.csv
```

[计时入口](../../benchmarks/torch_npu.py) 在同一套输入上先完成精度检查。此时从 [Triton JIT](../../ascendkernel/triton/launch_metadata.py) 获取实际调用的内核名与编译期常量，未捕获 Triton 调用即报错。记录只反映 Triton 调用，不统计 CANN、ATen 或 HCCL 的设备内核数。移除记录钩子后依次测量 raw、torch-npu 和 Triton。每条路径预热 10 次、测量 50 次，启动计时前和每次结束前同步 NPU。双卡各路径开始前执行 barrier，计入路径内的通信等待。JIT 首编、造数和精度检查不计入延迟。

JSONL 保存输入 shape、stride、实际 dtype、每个输出的相对 L2、余弦、绝对误差和有限值掩码检查。运行环境的 Triton 版本字段为 `triton_version`，`triton` 存放测量值。本次初始文件的同名字段覆盖了版本号，合并记录时从同容器实测版本补入 `triton_version`。原始测量值未改动。

[汇总器](../../benchmarks/triton_report.py) 检查运行环境、预热和采样次数一致，拒绝重复或缺失 Rank、无内核记录、异常延迟、速度比不符及无效误差。CSV 逐输出取最大误差。每个后端的 `calls_per_second` 按 10⁶ / P50 微秒折算，`peak_bytes` 为预热和测量期间相对起点的 PyTorch 分配器峰值增量，不含分配器外的设备内存。多卡记录独立保留，不能把两个 Rank 的调用率相加作为吞吐。

## 回归记录

全仓单进程 pytest 通过 566 项，跳过 23 项要求 torchrun 的测试。随后核对双卡分组结果，两个 Rank 均通过这 23 项，包括原生及 Triton 组合 8 项、raw 通信 8 项、基础通信 1 项和专家并行 6 项。涉及 HCCL 重新初始化的用例分进程运行。Ruff 检查和格式检查、pre-commit 全仓及本阶段文件检查均通过。

[三方及边界单测](../../tests/test_triton_llm.py) 覆盖激活和缩放掩码 Softmax 梯度、稀疏空行、量化半步、路由并列、非对齐 INT8 与打包 INT4，以及从命令行记录到 CSV 的导出。[反向与掩码](../../tests/test_attention.py) 验证首个分块全被屏蔽但后续有效的情形。[汇总单测](../../tests/test_triton_report.py) 检查双 Rank 记录及各类拒绝条件。413 条记录中共捕获 26 个不同的 Triton 内核名。
