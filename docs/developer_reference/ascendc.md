# 阶段 5 · Ascend C 五方对比

本文记录该阶段的实现和数据。GEMM、RMSNorm 和 SwiGLU 的后续改动见[推理优化和同机复测](llm_tuning.md)。

沿用[算子清单](llm_operator_inventory.md) 中[阶段 4](tilelang_ascend.md) 可四方配对的 76 个场景，新增手写 Ascend C，五条路径在本轮使用相同输入重新测量。72 个单卡场景产生 381 条记录，4 个双卡场景产生 16 组用例，逐 Rank 保存 32 条记录。合计 397 组用例及 413 条实测结果。按算子、方向、形状档、输入形状、dtype、原生接口、单卡或双卡、进程数和 Rank 逐项对照阶段 4，完全一致。

场景包含别名和组合路径。手写代码有 Cube 和向量两个设备入口，调用记录区分 14 种计算或搬运操作。每个场景都捕获了实际 Ascend C 调用。部分步骤仍由 PyTorch 或 HCCL 完成，61 项融合目标中仍有只具备数学参考或组合实现的条目。其他未配对原语、模拟格式、Ring Attention、独立 Split-KV 合并及策略损失等见[阶段 1B](raw_torch_extended.md)。本设备缺少原生 Sinkhorn 内核，未列入五方对比。

## 速度

速度比等于对照后端 P50 除以 Ascend C P50，大于 1 表示 Ascend C 更快。逐列取记录的中位数。单卡有 9 条快于 raw、6 条快于原生、7 条快于 Triton、6 条快于 TileLang。双卡全部记录都慢于四条对照路径。没有一条记录同时快于其余四方。结论仅适用于本次形状与实现，记录数包含别名，无法推算端到端模型加速比。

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

下表为标准形状 BF16、Rank 0 的端到端 P50，单位为微秒。完整结果包括另一个 Rank、所有支持的输入精度和边界形状。

| 场景 | raw | torch-npu | Triton | TileLang | Ascend C |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemm | 40.32 | 60.95 | 124.91 | 170.70 | 216.97 |
| bmm | 43.64 | 79.36 | 121.29 | 152.67 | 202.52 |
| rms_norm | 179.15 | 73.81 | 150.24 | 226.23 | 251.99 |
| swiglu | 116.71 | 98.82 | 113.82 | 256.50 | 273.44 |
| scatter | 268.32 | 759.07 | 486.79 | 630.58 | 647.34 |
| gqa | 453.36 | 166.95 | 180.55 | 917.98 | 958.76 |
| swiglu_backward | 382.44 | 130.24 | 315.95 | 340.69 | 360.43 |
| attention_backward | 584.42 | 172.87 | 651.14 | 2241.01 | 2349.14 |
| moe_ffn | 525.57 | 654.49 | 994.42 | 5162.07 | 5427.73 |
| adamw | 298.35 | 246.49 | 219.78 | 315.96 | 335.13 |
| topk_topp | 621.91 | 139.00 | 473.49 | 530.99 | 547.60 |
| w8a8 | 171.58 | 86.85 | 120.58 | 229.75 | 242.84 |
| w8a16 | 138.57 | 93.91 | 317.32 | 257.78 | 269.43 |
| w4a16 | 304.65 | 447.77 | 312.17 | 424.17 | 435.95 |
| rms_norm_quant | 496.70 | 154.95 | 122.56 | 764.65 | 791.28 |
| paged_decode | 902.43 | 251.28 | 168.62 | 1285.61 | 1338.06 |
| sparse_attention | 1184.53 | 174.52 | 167.61 | 1362.18 | 1362.09 |
| mla_prolog | 1136.99 | 412.10 | 1428.80 | 2871.03 | 3057.26 |
| gemm_all_reduce | 172.12 | 242.71 | 307.70 | 365.93 | 403.41 |
| expert_parallel | 681.72 | 358.37 | 998.26 | 1169.58 | 1222.79 |

标准 BF16 下，W8A16 的 Ascend C 延迟比 Triton 低约 15%，torch-npu 在这一组最快。稀疏注意力的两个后端仅差 0.09 微秒，不能据此判断存在稳定优势。GEMM 在此形状下 raw 最快，GQA 和专家并行则由 torch-npu 领先。建议优先分析专家逐组启动和同步、显式注意力分数矩阵、量化中间张量和 Cube 权重转置。这些步骤都计入了本次端到端延迟，尚未单独计时。

## 精度

五方的 413 条记录全部通过[独立参考判定](../../validation/raw_torch.py)。参考通常用 CPU FP64 计算，按场景保留约定的中间舍入。逐输出检查形状、dtype、设备、有限值位置，并检查输入保持不变。离散结果和要求精确的搬运按值核对，其他输出的相对 L2 上限为 `max(torch.finfo(输出类型).eps, 2e-5)`。下表按输入档列出逐输出、逐记录的最大相对 L2，各列最大值可能来自不同场景。

| 输入档 | raw 对 CPU | torch-npu 对 CPU | Triton 对 CPU | TileLang 对 CPU | Ascend C 对 CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 3.1273e-4 | 5.6349e-4 | 5.3161e-4 | 3.1273e-4 | 3.1273e-4 |
| BF16 | 2.4609e-3 | 4.3192e-3 | 4.1118e-3 | 2.4609e-3 | 2.4609e-3 |
| FP32 | 2.0376e-7 | 2.0376e-7 | 2.0376e-7 | 2.0376e-7 | 2.0376e-7 |

| 输入档 | Ascend C 对 raw | 对 torch-npu | 对 Triton | 对 TileLang |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 1.3193e-5 | 6.6014e-4 | 6.6014e-4 | 1.2577e-5 |
| BF16 | 3.6356e-4 | 4.6763e-3 | 4.4295e-3 | 8.0444e-8 |
| FP32 | 1.0558e-7 | 1.5239e-7 | 9.7015e-8 | 1.2157e-7 |

Ascend C 相对 CPU 的最大误差出现在边界 BF16 的 GEMM-ReduceScatter。相对 torch-npu 和 Triton 的最大误差分别来自边界 BF16 的跨卡专家和本地 MoE FFN。相对 TileLang 的最大差异出现在标准 FP16 的近似 GELU。各实现的舍入位置和归约顺序有差异。CSV 另列出所有两两对比的最大绝对误差。

## 实现与边界

[公共入口](../../ascendkernel/ascendc/__init__.py) 通过[主机端绑定](../../ascendkernel/ascendc/runtime.py) 调用[手写设备代码](../../ascendkernel/ascendc/kernels.cpp)。Ascend C 在当前进程用毕昇编译器生成临时动态库。一个进程只编译一次，加载后删除临时文件。算子本身无 Triton 或 TileLang 依赖。五方 CLI 另行加载两种对照编译器，TileLang 延续阶段 4 的独立编译进程。

[共享组合逻辑](../../ascendkernel/llm/) 复用阶段 4 的输入校验、连续化、尾块、反向公式、缓存与量化约定。调用时传入对应后端的设备函数，反向保存前向使用的后端。[场景表](../../validation/llm.py) 将 [Ascend C](../../validation/ascendc.py) 和 [TileLang](../../validation/tilelang_ascend.py) 绑定到同一组数学运算。基准会分别检查两种后端的实际调用记录。TileLang 的编译目标名也叫 `ascendc`，统计时单独区分两条实现。

| 清单范围 | 设备执行和主机分块 | 组合步骤与约束 |
| --- | --- | --- |
| §3、B 组矩阵 | [Cube](../../ascendkernel/ascendc/cube.h) 按 M、N、K 的 64×64×32 分块，最多启动 24 个块。两个输入均沿 K 连续，GM 到 L1 按 ND 转 NZ，LoadData 送入 L0A、L0B，Mmad 累加后由 Fixpipe 写回 | [主机端](../../ascendkernel/llm/matmul.py) 接受跨步 BMM，计入补零、NK 权重排列、连续化、裁剪和舍入。FP16、BF16、FP32 矩阵使用 FP32 累加。补齐后的 K 不超过 65535。按组投影读取计数后逐组调用，跳过空组。偏置、残差、激活和投影拆分按场景组合 |
| §4–6、A 组归一化与概率 | [向量](../../ascendkernel/ascendc/vector.h) 最多 48 个块，每块循环处理 FP32 行。行宽补至 512 或 2048，RMSNorm 按有效列数求均值。Softmax 先减去最大值，行求和及最大绝对值提供分块统计量 | [归一化](../../ascendkernel/llm/normalization.py) 的超宽行由 PyTorch 合并分块结果。LayerNorm 先去均值，缩放掩码的 True 表示保留，整行无有效键时结果及梯度均为零 |
| §5、B11、E 组 | [向量](../../ascendkernel/llm/vector.py) 按 2048 个元素执行 SiLU、Sigmoid、GELU 近似、SwiGLU、双项加权及 AdamW。转置使用 32×32 分块，索引搬运按行处理，每次至多 2048 个元素 | GeGLU 组合 PyTorch erf，GLU 按值、门拼接。AdamW 一次设备调用返回新参数与两个 FP32 矩。交叉熵与目标 log 概率复用行归约，线性损失显式物化 logits |
| A05、A06、A12、B09–B12 | 动态 INT8 使用向量归约，W8A8 使用 Cube INT32 累加与 FP32 缩放 | [量化](../../ascendkernel/llm/quantization.py) 的零行比例为 1，半步取偶由 PyTorch 完成。W4A16 先解包有符号低半字节优先的权重，和 W8A16 一样先物化 FP32 权重 |
| A07–A09、C 组 | [注意力](../../ascendkernel/llm/attention.py) 以 BSHD 为输入。前向执行两次 Cube BMM 和向量 Softmax。反向重算，dQ、dK、dV 使用同一后端。RoPE 前后半维旋转，缓存写入使用向量散写 | 显式保存分数矩阵，最多 2048 个键。因果掩码右对齐。分页单 token 和稀疏读取先由 PyTorch 收集 KV。MLA Prolog 限单批 BF16。缓存目标位置必须有效且唯一 |
| D 组路由、E 组采样 | [路由](../../ascendkernel/llm/routing.py) 使用向量概率、计数、重排和加权合并，专家投影使用 Cube。每次计数至多 2048 个有效路由 ID | Top-2 并列选小编号。分组模式从 4 组共 8 个专家中选 2 组。稳定排序、前缀和、Top-P 截断由 PyTorch 处理。运行时会把部分整数排序调度到 AiCPU |
| §13 多卡 | [HCCL 组合](../../ascendkernel/distributed/llm.py) 按场景组合 AllGather、AllReduce、ReduceScatter 或两次等分 AllToAll，设备执行投影和门控 | 一个 Rank 一个专家，计入容量填充和通信等待。原生 GEMM-AllReduce 沿用阶段 2 的 ReduceScatter 加 AllGather 路径。没有测量通信重叠 |

通用浮点入口要求非空、同设备、同精度，输入保留原值。索引为 INT64，设备搬运的行号需可用 INT32 表示。底层连续缓冲区按 32 位元素偏移寻址，转置补齐后每维至多 524288。Cube 使用 L1 和 L0 局部张量，向量内核用 TPipe 初始化流水线和六个 2048 元素 FP32 缓冲区。两个入口不要求调用方提供全局工作区。PyTorch 负责输出、临时张量及其生命周期。主机在布局转换提交后获取当前 ACL 流，内核内部显式同步搬运与计算，调用者可在非默认流执行。

## 复现

实测设备 Ascend910_9392，AArch64，镜像 `hyper-parallel-npu:cann9.1.0-torch214`（ID 前缀 `3517e0942670`），CANN 9.1.0，Python 3.12.13，torch 2.14.0+cpu，torch_npu 2.14.0。毕昇使用 `--npu-arch=dav-2201 -xasc -std=c++17 -O2`，编译器版本串随记录保存。对照为 triton-ascend 3.2.1、Triton 3.2.0 和 TileLang 0.1.4+ubuntu.24.3.cann910。其他芯片和工具链组合尚未验证。

依照 [AGENTS.md](../../AGENTS.md) 和共享规则取得资源，重新核对宿主机、容器、挂载与当次启动许可。在指定容器中按[阶段 4 离线准备](tilelang_ascend.md#离线环境) 配好五方环境。单测 Ascend C 可直接使用原镜像的 Python 和 CANN。以下是容器内命令，使用 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 执行。每次独立启动前复核许可，标准形状与边界形状分别设置 `profile=standard` 和 `profile=boundary`。请使用新的输出目录，避免覆盖既有记录。

```bash
cd /home/jianzhnie/llmtuner/llm/Ascend-Kernel
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
export TILELANG_CACHE_DIR=/tmp/tilelang-cache MPLCONFIGDIR=/tmp/mpl-tilelang
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120
profile=standard
out=reports/ascendc-comparison
mkdir -p "$out"
ASCEND_RT_VISIBLE_DEVICES=0 python-tl -m benchmarks.torch_npu --ascendc --profile "$profile" --output "$out/local-$profile.jsonl"
ASCEND_RT_VISIBLE_DEVICES=0,1 python-tl -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 -m benchmarks.torch_npu --ascendc --suite distributed --profile "$profile" --output "$out/distributed-$profile.jsonl"
```

可追加 `--operator gemm --dtype bfloat16` 进行单项测量。`--ascendc` 自动启用其余四条路径。原有双、三、四方参数保持有效。全部测量完成后可在宿主机用 Python 标准库离线汇总。

```bash
python3 -B -m benchmarks.triton_report "$out"/local-{standard,boundary}.jsonl "$out"/distributed-{standard,boundary}-rank{0,1}.jsonl --output "$out/comparison.csv"
```

[计时入口](../../benchmarks/torch_npu.py) 使用 eager、种子 2026、2 个 CPU 线程，顺序为 raw、torch-npu、Triton、TileLang、Ascend C。先校验相同输入并记录内核名、精度、分块与启动块数，随后关闭记录，预热 10 次、测量 50 次。计时前和每次停表前同步 NPU，各通信路径开始前执行 barrier。编译、造数和精度检查排除在延迟之外，组合步骤与同步计入延迟。

[汇总器](../../benchmarks/triton_report.py) 检查 Rank 完整性、版本和计时配置、实际内核调用、误差字段及速度比。CSV 的 `ascendc_compile_ms` 是本进程编译整份动态库的时间，重复出现在该进程每条记录中，不能累加。P50、P95、P99 的单位为微秒。每秒调用数按 10⁶ / P50 换算，两个 Rank 分开记录。峰值字节数为 PyTorch 分配器相对测量起点的增量，包含预热期间的峰值。JSONL 额外保留输入步幅、设备、逐输出余弦和绝对误差分位数。
本轮各进程的 Ascend C 编译时间为 3.70–3.90 秒。首次回归发现 PyTorch 反向工作线程不会继承调用记录上下文，导致注意力反向的记录只含重算阶段。现在仅在采集内核信息时让反向在当前线程执行，正常计时恢复默认线程行为。修复后使用相同种子、输入形状和计时设置，单独重测全部 4 条 `attention_backward`，同时替换每条记录的五方测量值。TileLang 和 Ascend C 的反向调用记录均包含 6 次矩阵乘、1 次 Softmax 及 1 次归约。其他 409 条沿用同轮测量。阶段 3、4 的历史 CSV 保持原样。

## 验证

[Ascend C 单测](../../tests/test_ascendc_llm.py) 检查全部单卡配对、非默认流上的 FP16 / BF16 / FP32 投影与梯度、无法表示的 K 步幅、五方导出和缺失真实内核时的拒绝行为。[共享边界用例](../../tests/test_tilelang_llm.py) 对 TileLang 和 Ascend C 分别执行，覆盖 67、2049、4097 的行宽、非对齐矩阵、全遮蔽行、掩码 GQA 梯度、零长度解码、INT8 半步舍入和索引并列。[双卡测试](../../tests/test_torch_npu_distributed.py) 用全局 CPU FP64 损失核对远端对本 Rank 梯度的贡献。AllGather 和 ReduceScatter 互为反向操作，求和 AllReduce 的反向也是求和 AllReduce。专家并行通过两次 AllToAll 的反向传播。[汇总测试](../../tests/test_triton_report.py) 还检查无效编译时间、缺失基线、缺失调用、误差字段和不同版本混用。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python-tl -m pytest -p no:cacheprovider -q --tb=short
ASCEND_RT_VISIBLE_DEVICES=0,1 python-tl -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 -m pytest -p no:cacheprovider -svx --tb=short tests/test_torch_npu_distributed.py
```

本次单进程全仓 pytest 通过 657 项，跳过 39 项需要 torchrun 的用例。双卡每个 Rank 通过这 39 项，包括 24 项配对和跨卡梯度测试、8 项 raw 通信、1 项基础通信和 6 项专家并行。为避免 HCCL 反复初始化，专家并行回归按用例分组启动。离线构建 wheel 后检查了设备代码、头文件和主机绑定的打包情况。
