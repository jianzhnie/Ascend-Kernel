# 第二轮推理优化

后续的[第三轮对照](llm_tuning_round3.md)复测了 GEMM 与 raw PyTorch 的延迟差以及 4096 列 RMSNorm 的回退。

本轮以[第一轮](llm_tuning.md)的 `6fe00c8b71196d0e7a34c6fea89781be5960ecc2` 为基线。比较同机单卡 eager 推理的完整公开接口。两个版本均重新测量 raw PyTorch、torch-npu、Triton-Ascend、TileLang-Ascend、Ascend C。本地导出的 CSV 保留重复测量、P95、分配器峰值增量、内核分块、FP64 参考误差与新旧输出差异。

## 选取形状

第一轮中，17×67 乘 67×67 的 FP16 GEMM 在 TileLang 和 Ascend C 上分别需要 179.1、194.9 微秒。相应的大矩阵只需 115.7、116.1 微秒。小矩阵在通用 BMM 接口中显式补齐两个输入，再裁剪和连续化输出。FP32 常规 KN 权重还需转置。宽度超过 4096 时，原来的向量路径退回分段归约，并创建多份整行中间张量。本轮分别覆盖这些情形和相邻的对照形状。

| 输入档 | 输入形状 | 观察目标 |
| --- | --- | --- |
| decode | 1×1024 乘 1024×2048 | 单行投影和大权重 |
| small | 8×256 乘 256×512 | 小 M 及列方向并行度 |
| tail | 17×67 乘 67×67 | M、K、N 同时有尾块 |
| prefill | 256×512 乘 512×512 | 第一轮标准投影 |
| projection | 512×1024 乘 1024×2048 | 第一轮大投影 |
| long_k | 512×2048 乘 2048×1024 | K 循环增加一倍，计算量与上一行相同 |
| rms_control | 256×4096 | 原整行路径 |
| rms_tail | 129×4097 | 奇数行和末段仅一列有效 |
| rms_wide | 512×8192 | 两个完整片段 |
| rms_long | 256×12288 | 三个完整片段及旧版 Triton 编译上限 |

## 内核和接口

- [Triton GEMM](../../ascendkernel/triton/matmul.py) 按 M、N、K 缓存至多 256 组网格和编译常量。M 不超过 16 且 N 小于 1024 时，列块上限为 32。小 M 且 K 为 128 的倍数时，K 块增至 128。[启动入口](../../ascendkernel/triton/static_launch.py)每次调用重新读取当前流，不缓存张量或流。
- [共享投影入口](../../ascendkernel/llm/matmul.py)对无梯度 GEMM 直接分配 M×N 输出。TileLang 和 Ascend C 的主分块为 16×64×64、64×64×32、128×128×64。M 不超过 16 时用第一种。其他形状在输出元素达到 24×128×128 时用第三种。需要梯度时保留可微分的批量路径。
- [Ascend C](../../ascendkernel/ascendc/cube.h) 在 L1 和 L0A、L0B 各使用两个缓冲槽。MTE2、MTE1 和矩阵乘之间的事件控制槽位复用，最终写回等待累加完成。ND 到 NZ 搬运只读取有效范围，末段 K 不满时先清零，Fixpipe 只写有效行列。常规 FP32 权重通过 LoadData3D 将 KN 面板直接装入 L0B。预排布权重或 N 超过 65535 时沿用 NK 读取。
- [TileLang](../../ascendkernel/tilelang/kernels.py) 在二维张量上处理边界，FP32 使用 NK 布局。实验时带尾块的两级流水在 17×67 乘 67×67 上产生错误。修改调度后，只对完整的成对 K 面板和对齐的 N 启用流水，其他输入采用串行的分块循环。所有计时均需先过对应路径的独立精度检查。
- 宽行 RMSNorm 在片上分段累计 FP32 平方和，再按整行真实宽度求缩放因子，第二次读取输入并应用权重。参见 [Triton](../../ascendkernel/triton/normalization.py)、[TileLang](../../ascendkernel/tilelang/kernels.py) 和 [Ascend C](../../ascendkernel/ascendc/packed.h)。TileLang 按 64 列、两行对齐，Ascend C 在片上处理尾列。两个后端的连续推理专用路径覆盖至 16384 列。更宽输入、跨步向量或需要反向传播时保留通用路径。

GEMM 输入逻辑形状为 [M,K] 和 [K,N]，RMSNorm 对最后一维归约，权重为 [宽度]。支持 FP16、BF16 和 FP32，输入位于同一 NPU，输出为新张量并保留输入类型。Triton 仍要求连续输入。TileLang 和 Ascend C 接受跨步输入。所有路径使用当前流。

## FP32 权重布局

常规对比使用连续 KN 权重，包含接口内部发生的转换。在同一轮里另测 NK 预排布。外部张量的逻辑形状仍是 [K,N]，物理步幅为 [1,K]。复用示例适用于 TileLang 和 Ascend C。

```python
weight_nk = weight.mT.contiguous().mT
result = backend.gemm(states, weight_nk)
```

`nk_pack_us` 单独计量从转置视图生成连续 NK 存储的开销。该测量已在计时前建立转置视图。`nk_p50_us` 只计量复用后的接口调用。若原始权重发生更新，调用方需要重新排布或直接更新预排布张量。库不缓存权重内容。估算复用 R 次的平均耗时可用 `nk_p50_us + nk_pack_us / R`，尚需考虑额外存储及视图创建。

## 速度

每个版本测量两轮，每轮预热 20 次、同步计时 100 次，种子为 2026，CPU 线程数为 2。先同步再开始采样，每次调用后同步再停表。P50 和 P95 分别取两轮分位数的算术平均值。速度比等于旧版平均 P50 除以新版平均 P50。以下先逐条计算速度比，再跨形状和 dtype 取中位数。大于 1 表示新版更快。

| 范围 | 每个后端的可比组数 | Triton | TileLang | Ascend C |
| --- | ---: | ---: | ---: | ---: |
| 小矩阵 GEMM，前三档 | 9 | 1.21× | 2.11× | 2.78× |
| 其余三档 GEMM | 9 | 1.07× | 1.14× | 1.44× |
| 全部 GEMM | 18 | 1.16× | 1.44× | 2.13× |
| 其中 FP32 GEMM | 6 | 1.14× | 1.33× | 2.52× |
| 4096 列 RMSNorm 对照 | 3 | 0.98× | 0.97× | 0.96× |
| 超过 4096 列 RMSNorm | 6 / 9 / 9 | 1.12× | 3.44× | 4.27× |
| 全部可比项 | 27 / 30 / 30 | 1.14× | 2.04× | 2.21× |

54 组 GEMM 和 24 组可配对的宽行 RMSNorm 平均 P50 全部下降。加入 9 组 4096 列对照后，87 组中 79 组 P50 下降，77 组 P95 下降，74 组的两轮新版 P50 都低于两轮旧版。三组旧版 Triton 长行编译失败的记录单列，不填充旧版数值，不进入速度比统计。

### 五方 P50 样例

单位为微秒。raw 和 torch-npu 列取新版运行时的同轮对照。自定义后端按旧版 → 新版排列。最后一行的 Triton 只有新版数据。

| 输入档 | dtype | raw | torch-npu | Triton | TileLang | Ascend C |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| decode | FP32 | 45.7 | 64.2 | 89.5 → 73.7 | 185.7 → 120.7 | 209.2 → 70.8 |
| small | FP16 | 37.2 | 57.8 | 82.4 → 67.9 | 143.2 → 60.1 | 154.5 → 70.2 |
| tail | FP16 | 36.8 | 58.3 | 80.4 → 69.0 | 182.3 → 59.2 | 195.3 → 70.1 |
| prefill | FP32 | 42.7 | 62.3 | 81.6 → 73.1 | 127.9 → 113.8 | 155.7 → 70.0 |
| projection | FP32 | 66.5 | 85.7 | 117.9 → 112.0 | 188.8 → 179.9 | 189.6 → 91.9 |
| long_k | FP16 | 50.1 | 69.6 | 100.0 → 93.4 | 122.1 → 106.8 | 123.1 → 85.7 |
| rms_control | FP16 | 191.7 | 83.8 | 83.3 → 85.4 | 74.4 → 77.2 | 81.4 → 85.3 |
| rms_tail | BF16 | 177.1 | 80.1 | 83.0 → 79.1 | 391.9 → 165.2 | 413.8 → 85.4 |
| rms_wide | FP16 | 183.8 | 83.4 | 112.1 → 90.7 | 351.4 → 96.0 | 371.7 → 92.9 |
| rms_long | FP32 | 137.5 | 86.5 | 缺失 → 85.0 | 303.5 → 88.3 | 321.0 → 87.0 |

### FP32 权重布局复测

下表均为新版 P50，单位为微秒。预排布列不含生成副本耗时。

| 输入档 | 生成 NK 副本 | TileLang 常规 | TileLang 预排布 | Ascend C 常规 | Ascend C 预排布 |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode | 74.9 | 120.7 | 76.2 | 70.8 | 78.9 |
| small | 63.5 | 106.0 | 69.1 | 70.5 | 79.3 |
| tail | 51.6 | 98.4 | 67.0 | 70.2 | 79.0 |
| prefill | 62.7 | 113.8 | 80.6 | 70.0 | 78.9 |
| projection | 74.8 | 179.9 | 133.9 | 91.9 | 98.7 |
| long_k | 79.3 | 206.5 | 156.1 | 103.9 | 110.9 |

按生成副本耗时除以单次节省的时间估算，TileLang 在这六组输入上复用两次即可覆盖转置成本。实际收益还受权重更新频率和显存容量影响。Ascend C 的六组常规 KN 均更快，无需为这些形状额外生成 NK 副本。Triton 沿用连续 KN。

### 波动和剩余开销

- 4096 列对照中有 8 组平均 P50 上升约 2%–5%。以 FP16 为例，TileLang 两轮新版分别是 72.3 和 82.1 微秒，旧版为 74.4 和 74.5 微秒。相同输入上的原生对照也从 72.7 升至 83.8 微秒。两轮样本不足以归因于单个内核。
- 除 4096 列对照外，Triton FP32 的 long_k 和 rms_tail 平均 P95 分别从 133.86 升到 134.54 微秒、86.33 升到 88.65 微秒。long_k 平均 P50 仅从 131.2 降到 129.8 微秒，不宜据此判断有稳定收益。
- 90 个自定义结果中，8 个平均 P50 低于 torch-npu。GEMM 的 54 组仍全部慢于 raw。TileLang 的 4097 列场景仍需补齐和裁剪，后续可进一步减少尾行搬运。这里的端到端比较同时包含调度、分块、流水与布局变化，无法单独量化流水重叠的贡献。
- FP32 projection 的 Ascend C 峰值增量从 12585984 降至 4194816 字节。FP32 rms_wide 的 TileLang 和 Ascend C 均从 50341888 降至 16777728 字节。数据仅反映 PyTorch 分配器可见的额外分配。

## 精度

参考由输入类型舍入后的 CPU FP64 张量独立计算，比较输出形状、类型、设备、有限值位置、相对 L2 并检查输入保持。门限沿用 `max(torch.finfo(dtype).eps, 2e-5)`。新版两轮在计时后还会再次调用公开接口，分别与第一轮旧版输出直接比较。

| 类型 | 旧版对 CPU 最大相对 L2 | 新版对 CPU 最大相对 L2 | 对旧版最大相对 L2 | 对旧版最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 2.1001e-4 | 2.1001e-4 | 6.8076e-6 | 0.0009765625 |
| BF16 | 1.6607e-3 | 1.6607e-3 | 2.5718e-5 | 0.0078125 |
| FP32 | 4.0506e-7 | 4.0506e-7 | 1.0180e-7 | 7.1526e-7 |

上表只统计三个自定义后端，直接比较排除旧版无法编译的三组。87 组可比输出中有 69 组逐值相同，包括全部 54 组 GEMM。18 组差异均出现在归约顺序有变化的 RMSNorm。新版全部通过独立参考检查。

旧版 Triton 将 12288 列向上取整到 16384。编译器在 FP16 首次试验报告需要 1573120 位 UB，硬件可用 1572864 位，超出 32 字节。两次旧版的三种类型均报 UB 溢出。汇总保留这三行的新版五方结果及其他四方的旧版结果，标记 `baseline_status`。其他编译错误或新版失败仍会中止测量。

## 复现

硬件为 AArch64 上的 Ascend910_9392，CANN 9.1.0，Python 3.12.13，torch 2.14.0+cpu，torch-npu 2.14.0，triton-ascend 3.2.1，Triton 实际导入版本 3.2.0，TileLang 0.1.4+ubuntu.24.3.cann910，毕昇 15.0.5，硬件目标 dav-2201。实际镜像 ID 前缀为 `3517e0942670`。镜像的 pip 元数据列出 Triton 3.5.0 和 hyper_parallel 0.1.0。五方脚本使用实际导入的 Triton，不依赖 HyperParallel。离线准备见[阶段 4](tilelang_ascend.md#离线环境)。

先按 [AGENTS.md](../../AGENTS.md) 和当前共享规则申请资源。宿主机在共享仓库根目录准备旧版，并将相同的测量入口复制到旧版目录。

```bash
mkdir -p reports
out=$(mktemp -d "$PWD/reports/round2.XXXXXXXX")
mkdir "$out/before"
git archive 6fe00c8b71196d0e7a34c6fea89781be5960ecc2 | tar -x -C "$out/before"
cp benchmarks/{llm_tuning,torch_npu}.py "$out/before/benchmarks/"
printf '%s\n' "$out"
```

获得本次启动许可后，通过 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 在容器内进入相同的仓库根目录。将 `out` 设为上一步打印的绝对路径。四轮用独立进程，固定顺序是旧、新、新、旧。单独启动或重试需重新核验许可。

```bash
set -eu
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
export TILELANG_CACHE_DIR=/tmp/tilelang-cache MPLCONFIGDIR=/tmp/mpl-tilelang
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0
(cd "$out/before" && python-tl -m benchmarks.llm_tuning --round-two --output "$out/old1.jsonl")
python-tl -m benchmarks.llm_tuning --round-two --reference "$out/old1.jsonl" --output "$out/new1.jsonl"
python-tl -m benchmarks.llm_tuning --round-two --reference "$out/old1.jsonl" --output "$out/new2.jsonl"
(cd "$out/before" && python-tl -m benchmarks.llm_tuning --round-two --output "$out/old2.jsonl")
```

[测量入口](../../benchmarks/llm_tuning.py)在计时外执行编译、取数、校验和输入摘要计算。旧版把输出张量保存在 JSONL 旁，供新版的两轮复测直接对比。测量结束后确认设备任务全部退出，按原通道归还资源。在宿主机使用[汇总脚本](../../benchmarks/tuning_report.py)校验环境、计时参数、形状、步幅、输入内容及实际内核记录。

```bash
python3 -B -m benchmarks.tuning_report \
    --before "$out/old1.jsonl" "$out/old2.jsonl" \
    --after "$out/new1.jsonl" "$out/new2.jsonl" \
    --output "$out/results.csv"
```

## 回归与限制

[专项测试](../../tests/test_llm_tuning.py) 177 项通过，覆盖 FP16、BF16、FP32、非默认流、错位首地址、权重更新、16384 列和只有最后一列非零的输入。[报告测试](../../tests/test_triton_report.py) 检查权重准备时间、缺失基线及不匹配的记录。

前两次全仓回归中，[掩码注意力](../../tests/test_attention.py)和[分组 GEMM](../../tests/test_grouped_gemm.py)有三项梯度检查出现非有限值。单独调用时未复现，按测试顺序执行可以复现。空专家权重梯度改为显式写零，避免 NaN 乘零仍返回 NaN。掩码注意力的查询长度不超过 32 时，Triton 反向按单行查询在向量单元累加 FP32 的 dK 和 dV，保留原有共享 KV 头分组和因果位置。其他输入沿用原分块。未能把最初的异常归因到具体编译器指令。

调试中缩小 Cube 分块和补齐整个掩码的尝试分别出现数值错误和设备越界，均已撤回。最终在 7、31、32 个查询及 73 个键上对照 CPU FP64 的前向和三个梯度，全遮蔽行、列和空专家梯度还需逐值为零。相关测试 107 项通过。两处反向修复不经过本轮推理计时路径，未对它们单独宣称性能收益。

容器中 `ruff check .`、`ruff format --check .` 均通过。单卡运行 `python-tl -m pytest -p no:cacheprovider -q --tb=short`，843 项通过，39 项等待双卡，227 条警告主要来自多线程进程 fork、CANN 转义序列和旧线程 API。全仓测试使用项目目录中已有的 `configs/tolerances/*.json`。这些本地文件不会随 `git archive` 导出，旧版单测对照时也需提供相同的容差文件。五方推理计时无需这些额外文件。

双卡通过 `python-tl -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 -m pytest` 分组执行。两个 Rank 各通过 39 项，包括 24 项[后端配对和全局梯度](../../tests/test_torch_npu_distributed.py)、8 项 [raw 通信](../../tests/test_raw_distributed.py)、1 项[基础通信](../../tests/test_distributed_communication.py)及 6 项[专家并行](../../tests/test_distributed_expert_parallel.py)。重复异步微批的每种配置以及异步反向单独启动进程组。双卡只做正确性回归。验证后已确认没有残留任务并归还队列资源。
