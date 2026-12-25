# 第三轮 GEMM 与 RMSNorm 优化

[第四轮 GEMM 实验](llm_tuning_round4.md)继续验证 FP32 权重布局、长 K 循环与启动开销，并按相反顺序复测。

本轮从[第二轮结果](llm_tuning_round2.md)出发，基线版本为 `72240639457f89f34aa1f22a9fe4e7d450194a7b`，新版内核为 `64e862d` 和 `71b548f`，两边共用 `3e8f217` 的测量入口。同机重测 raw PyTorch、torch-npu、Triton-Ascend、TileLang-Ascend 和 Ascend C。参见[复现步骤](#复现)和[分析方法](../../.agent/skills/ai-infra-optimization/SKILL.md)。

## 问题与判据

第二轮全部 54 组自定义 GEMM 仍慢于 raw，256×4096 的 RMSNorm 在 9 组中有 8 组回退。当时原生对照也有波动。因此本轮同时检查单个实现的延迟变化、与同轮 raw 的差距及跨轮波动。每个形状与类型独立配对，不按模型内的调用频率加权。

- 对 GEMM，令 t 为单个后端的平均 P50，r 为同版本同输入 raw 的平均 P50。`gap_vs_raw_us = t − r` 表示多花的微秒数，`ratio_to_raw = t / r` 表示耗时倍数。`gap_reduction_us` 取旧差距减新差距，正值表示差距缩小。若 raw 自身变慢，也可能缩小差距，需同时核对 t。
- 对 RMSNorm，优先复核 256×4096 的 P50 与 P95。另测 1×4096、257×4096、256×4095，保留 129×4097 和两个宽行场景。小批次用于观察启动开销，奇数行用于检查最后一个核的处理，分界两侧用于检查补齐与归约分支。
- [原始形状与测量入口](../../benchmarks/llm_tuning.py)定义 6 组 GEMM 和 7 组 RMSNorm。每组测 FP16、BF16、FP32，共 195 行。每次先预热 40 次，再计时 200 次。使用同一设备、种子、CPU 线程数和输入摘要，按旧、新、新、旧顺序运行独立进程。每次采样包括公开接口、分配和必要的布局转换，调用后同步 NPU 再停表。编译、预热、精度检查及输出保存均在计时外。每个版本的 P50 和 P95 分别取两轮分位数的算术平均值。

## 选择优化路径

### GEMM

对 `C[m,n] = Σ_k A[m,k] B[k,n]`，M 和 N 的分块可分别复用 B 和 A，沿 K 的局部积要在 FP32 累加后才能写回。8×256×512 仅约 210 万次浮点运算，拆 K 需要额外的部分和与归约。这里保留单次启动，先优化接口开销。512×2048×1024 则约 21.5 亿次浮点运算，另检查 K 面板的搬运次数。

- [Triton](../../ascendkernel/triton/static_launch.py) 在当前设备、同类型且 16 字节对齐的缓存命中路径复用本次校验过的地址。每次重新读取流，不缓存指针。遇到调试、预运行钩子或未对齐的视图会走常规启动，分析器和内核启动钩子保留张量参数。
- [共同入口](../../ascendkernel/llm/matmul.py) 以实现、类型、M/N/K 与权重步幅类别为键，最多保留 256 项调度信息。Ascend C 复用 Cube 分块数与布局编码，TileLang 合并缓冲区校验和指针收集。保留逐次设备、形状和连续性检查，权重更改无需清理缓存。
- 对齐且行块为 128、K 为 256 倍数的 FP16/BF16 输入，TileLang 把 K 步长从 64 提到 128。K=2048 时每块由 32 次迭代减为 16 次。按两级流水计，128×128 的左右面板 L1 预算合计由 64 KiB 增至 128 KiB，输入总字节数不变。K=128 时保留 64 步长。K 或 N 有不完整面板时禁用流水以避免覆盖未完成的补零。
- 单次探索测量中，修改 K 步长前后，TileLang 的 long_k 在 FP16 上从 101.2 降至 93.2 微秒，在 BF16 上从 101.9 降至 88.4 微秒。此探索使用已经优化的启动流程，与下方重新测量的完整版本对照分开。
- TileLang 在本环境尝试让 FP32 `gemm_v0` 直接读取连续 K×N 右矩阵时，8×256×512 的 CPU FP64 对照相对误差为 NaN。该试验路径已排除。仍支持事先排为 N×K 并以转置视图传入的权重，只有权重不变时才能摊销复制成本。CSV 的主列始终包含普通连续输入所需的转换。

### RMSNorm

一行的归约状态是 FP32 平方和，中性元为零。归约后以有效列数求均值，加 epsilon 并开方，再逐列缩放和乘权重。补零不改变平方和，计数必须排除填充列。

- [Triton](../../ascendkernel/triton/normalization.py) 仅在宽度恰为 4096 的推理路径每个程序处理一个完整行，省去双行掩码。其他宽度和需要保存反向状态的路径沿用原有归约。
- [TileLang](../../ascendkernel/tilelang/kernels.py) 按完整行组补齐。每核两个向量单元分别检查起始行，末尾空组不读写。组内只有一行时直接乘权重，省去一次广播。原先 1×4096 需要补为 2 行，现在直接读写单行。两种显式启动后端对无需补齐的二维输入直接分配同形状输出，省去视图变换。
- [Ascend C](../../ascendkernel/ascendc/vector.h) 在物理宽度为 4096 时用 FP32 标量倒数和向量乘法，替代将分母复制到 4096 个位置再逐项相除。该变换也覆盖补齐到 4096 的 4095 列。倒数舍入可能改变末位，因此用 CPU FP64 及旧版输出分别核验。未开启记录时避免创建多余的启动记录。

延迟为多个改动的联合结果，不能从总耗时分离某条指令节省的时间。若想进一步区分主机与设备开销，可以固定输入及流，分别计量同步调用和批量提交后的设备时间，再逐一关闭地址复用或分块特化。

## 五方测量

所有箭头均从旧版指向新版。时间单位为微秒。先对每一项的两次测量求均值，再分别取表中指标的中位数。加速比按同一项的旧 P50 除以新 P50 计算，因此与两列中位数相除可能不同。

### GEMM 与 raw PyTorch 的差距

每个后端有 6 种形状 × 3 种类型。三个自定义后端共 54 项，P50、P95 和相对 raw 的绝对耗时差都下降。差距中位数从 33.84 降至 25.76 微秒，降幅 23.9%。本轮仍有 54 项慢于 raw，其中 7 项快于 torch-npu。

| 实现 | P50 | 多于 raw 的时间 | 耗时 / raw | 加速比 | P50 降低项数 | 差距缩小项数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw PyTorch | 39.3 → 40.7 | 0.0 → 0.0 | 1.00 → 1.00 | 0.986× | 6 | 0 |
| torch-npu | 60.6 → 61.0 | 20.2 → 20.6 | 1.51 → 1.51 | 0.989× | 7 | 7 |
| Triton-Ascend | 71.3 → 65.9 | 31.9 → 25.9 | 1.83 → 1.66 | 1.074× | 18 | 18 |
| TileLang-Ascend | 95.6 → 82.1 | 48.4 → 33.1 | 2.03 → 1.73 | 1.104× | 18 | 18 |
| Ascend C | 72.1 → 60.7 | 33.8 → 23.4 | 1.82 → 1.58 | 1.181× | 18 | 18 |

- 43 项在较慢的新版轮次中也快于较快的旧版轮次。按第一次测量单看，TileLang FP32 projection 由 170.67 增至 172.47，Triton FP16 long_k 由 86.69 增至 86.74。两轮均值均有改善，但这些小差异不足以断言在所有运行中稳定提速。
- 52 项相对 raw 的耗时倍数下降。TileLang FP32 decode 和 FP16 small 的绝对差距缩小了 3.47 和 2.15 微秒，因 raw 也变快，耗时倍数分别从 2.66 升至 2.74、从 1.54 升至 1.56。
- 最大剩余差距出现在 TileLang FP32 long_k，普通输入为 192.31 微秒，raw 为 64.65 微秒。预先排布权重后单次为 144.47 微秒，单独准备耗时 72.80 微秒。按 `72.80 + 144.47 × 次数 < 192.31 × 次数`，相同权重至少用两次才能摊回准备成本。即使排布免费，仍有约 80 微秒差距。下一步应分开测 Cube 时间和启动开销。

### 256×4096 RMSNorm

9 项均比同机旧版快，也都快于本轮同类型 torch-npu。对每一项，较慢的新轮次 P50 和 P95 仍分别低于较快的旧轮次。新版 P50 也低于[上轮报告](llm_tuning_round2.md)中回退前的 9 个对应值。跨次实验的主机条件有差异，收益按同机重测计算。

| 实现 | FP16 P50 | BF16 P50 | FP32 P50 | 加速比中位数 | P95 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw PyTorch | 165.2 → 165.4 | 164.3 → 164.9 | 123.3 → 122.0 | 0.999× | 174.6 → 177.9 |
| torch-npu | 71.9 → 73.0 | 71.7 → 72.2 | 71.9 → 71.9 | 0.993× | 74.6 → 74.5 |
| Triton-Ascend | 76.2 → 68.5 | 76.0 → 67.5 | 76.2 → 69.2 | 1.114× | 79.0 → 71.3 |
| TileLang-Ascend | 75.9 → 59.0 | 76.2 → 60.4 | 76.6 → 63.2 | 1.262× | 78.3 → 61.9 |
| Ascend C | 84.7 → 60.3 | 85.5 → 59.8 | 85.7 → 59.8 | 1.428× | 87.7 → 61.5 |

### 行数与宽度边界

各列给出三种类型的 P50 中位数。TileLang 单行和 257 行的加速比中位数分别为 2.38×、2.09×。两者的 raw 对照也有约 1.12× 波动。宽行和边界改善中包含环境变化，不能全部归于内核修改。

| 实现 | 1×4096 | 257×4096 | 256×4095 | 129×4097 | 512×8192 | 256×12288 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw PyTorch | 180.9 → 160.8 | 185.7 → 165.4 | 185.6 → 164.4 | 193.3 → 165.4 | 198.7 → 176.6 | 177.5 → 166.8 |
| torch-npu | 71.9 → 68.1 | 75.2 → 75.3 | 76.0 → 75.9 | 79.7 → 75.3 | 83.7 → 78.6 | 81.6 → 81.4 |
| Triton-Ascend | 72.0 → 59.2 | 77.4 → 70.3 | 86.6 → 76.3 | 77.4 → 67.7 | 90.3 → 80.8 | 81.3 → 73.6 |
| TileLang-Ascend | 129.2 → 54.4 | 127.9 → 61.1 | 173.5 → 146.2 | 181.1 → 151.4 | 96.2 → 81.4 | 86.7 → 73.3 |
| Ascend C | 92.3 → 60.0 | 92.9 → 60.6 | 92.8 → 60.9 | 94.1 → 59.8 | 95.7 → 78.1 | 91.8 → 74.6 |

共 63 项自定义 RMSNorm，平均 P50 和 P95 均有改善，51 项快于 torch-npu，61 项快于 raw。TileLang FP32 在 4095 和 4097 列仍分别耗时 146.29、151.36 微秒，比 raw 慢 16.6% 和 24.7%。两侧仍涉及补齐和结果裁剪，后续可单独测量尾列读写方案。

### 精度

各精度列展示相对独立 CPU FP64 参考的最坏相对 L2 误差，按 4 位有效数字显示。末列比较两轮新版与旧版首轮的输出，覆盖三个自定义后端。逐项最大绝对误差见 CSV。

| 实现 | FP16 | BF16 | FP32 | 新旧相对 L2 最大值 |
| --- | ---: | ---: | ---: | ---: |
| raw PyTorch | 0.00021 → 0.00021 | 0.001683 → 0.001683 | 4.053e-07 → 4.053e-07 | — |
| torch-npu | 0.00021 → 0.00021 | 0.001683 → 0.001683 | 4.053e-07 → 4.053e-07 | — |
| Triton-Ascend | 0.00021 → 0.00021 | 0.001683 → 0.001683 | 4.051e-07 → 4.051e-07 | 3.165e-06 |
| TileLang-Ascend | 0.00021 → 0.00021 | 0.001683 → 0.001683 | 4.051e-07 → 4.051e-07 | 0 |
| Ascend C | 0.00021 → 0.00021 | 0.001683 → 0.001683 | 4.051e-07 → 4.051e-07 | 7.539e-06 |

54 项 GEMM 新旧输出最大绝对差均为零。63 项 RMSNorm 中 16 项有非零差异，集中在 Triton、Ascend C 的 4096 列以及 Ascend C 补齐到 4096 的输入。最大绝对差为 0.001953125，最大相对 L2 为 7.54×10⁻⁶。相对 CPU FP64 的误差有 9 项略增，其中增幅最大的是 Ascend C FP32 单行，约从 5.80×10⁻⁸ 增至 7.55×10⁻⁸。所有结果通过原有容差检查。

## 复现

本次使用 AArch64 的 Ascend910_9392，镜像 ID 前缀 `3517e0942670`，CANN 9.1.0，Python 3.12.13，torch 2.14.0+cpu，torch-npu 2.14.0，triton-ascend 3.2.1，TileLang 0.1.4+ubuntu.24.3.cann910，毕昇 15.0.5，目标 dav-2201。Triton 实际导入版本为 3.2.0，pip 元数据为 3.5.0。TileLang 通过[离线环境](tilelang_ascend.md#离线环境)运行。

先遵守 [AGENTS.md](../../AGENTS.md) 和最新共享规则，通过队列申请并核验资源。宿主机在本轮提交的共享仓库根目录准备旧版。两个版本使用同一份测量入口。

```bash
mkdir -p reports
out=$(mktemp -d "$PWD/reports/round3.XXXXXXXX")
mkdir "$out/before"
git archive 72240639457f89f34aa1f22a9fe4e7d450194a7b | tar -x -C "$out/before"
cp benchmarks/llm_tuning.py "$out/before/benchmarks/"
printf '%s\n' "$out"
```

获取本次启动许可后，用 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 在容器内进入同一仓库目录，把 `out` 设为上一步打印的绝对路径。以下四个进程在一次作业内顺序执行。每次另行启动或重试前重新检查许可。

```bash
set -eu
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
export TILELANG_CACHE_DIR=/tmp/tilelang-cache MPLCONFIGDIR=/tmp/mpl-tilelang
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0
args=(--round-three --warmup 40 --iterations 200)
(cd "$out/before" && python-tl -m benchmarks.llm_tuning "${args[@]}" --output "$out/old1.jsonl")
python-tl -m benchmarks.llm_tuning "${args[@]}" --reference "$out/old1.jsonl" --output "$out/new1.jsonl"
python-tl -m benchmarks.llm_tuning "${args[@]}" --reference "$out/old1.jsonl" --output "$out/new2.jsonl"
(cd "$out/before" && python-tl -m benchmarks.llm_tuning "${args[@]}" --output "$out/old2.jsonl")
```

旧版在 JSONL 旁保存输出，两轮新版都直接与第一轮旧版的输出比较。全部设备任务结束后，确认无残留并通过原队列主动释放。在宿主机使用[汇总脚本](../../benchmarks/tuning_report.py)检查环境、形状、步幅、输入摘要和启动记录。

```bash
python3 -B -m benchmarks.tuning_report \
    --before "$out/old1.jsonl" "$out/old2.jsonl" \
    --after "$out/new1.jsonl" "$out/new2.jsonl" \
    --output "$out/results.csv"
```

## 验证

[专项单元测试](../../tests/test_llm_tuning.py)覆盖 4095、4096、4097 列，零行、仅末列非零、不同行数及 epsilon、未对齐首地址、不同流、权重更新和最后一个不完整的行块。GEMM 的普通权重和预排布视图分别对照 CPU FP64。新增的[报告测试](../../tests/test_triton_report.py)检查 raw 同步变快时的差距计算和旧版缺测时的空字段。

在上述容器运行 `ruff check .`、`ruff format --check .` 和 `python-tl -m pytest -p no:cacheprovider -q --tb=short`。Ruff 两项通过，单卡 910 项通过、39 项需 torchrun，227 条警告来自多线程 fork、CANN 转义序列及旧线程接口。全仓单测使用项目已有的 `configs/tolerances/*.json`，这些本地文件不随 git archive 导出。五方测量不依赖这些文件。离线安装提示可选的 ms-service-profiler 缺少部分依赖且存在版本冲突，计时使用 NPU 同步及主机计时器，没有调用该分析器。

双卡使用 `python-tl -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 -m pytest`，按 7 个独立进程组补测。两个 Rank 各通过 39 项，覆盖 24 项 [torch-npu](../../tests/test_torch_npu_distributed.py)、8 项 [raw PyTorch](../../tests/test_raw_distributed.py)、1 项[基础通信](../../tests/test_distributed_communication.py)和 6 项[专家并行](../../tests/test_distributed_expert_parallel.py)。重复微批的两种配置和异步反向各用独立进程组。双卡只用于正确性测试。宿主机复核 8 卡无残留任务，临时容器退出后主动归还资源，队列状态为 `released`。
