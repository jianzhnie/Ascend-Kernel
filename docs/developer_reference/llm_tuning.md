# LLM 算子优化第一轮

本轮针对单卡 eager 推理的 GEMM、RMSNorm、SwiGLU，比较相同输入下三个自定义后端的公开接口耗时和误差。[原始五方报告](ascendc.md)保留阶段 5 的实现和测量口径。本轮测量包括 raw PyTorch、torch-npu 两个对照组及三个自定义实现。速度比均为旧版 P50 除以新版 P50，大于 1 表示提速。

[第二轮报告](llm_tuning_round2.md) 以本轮最终版本为基线，继续优化小矩阵、FP32 权重布局、流水和宽行归约。两轮报告各自使用同机重测的对照组。

## 从五方结果定位瓶颈

[阶段 5 的五方测量](ascendc.md)有 381 条单卡记录和 32 条双卡记录。下表逐条计算对照 P50 除以各后端 P50，再取中位数。双卡按 Rank 保留两条记录。别名、输入档和类型各占一条，统计未按模型调用频率加权。

| 后端 | 单卡对 raw | 单卡对 torch-npu | 单卡快于原生的条数 | 双卡对 raw | 双卡对 torch-npu |
| --- | ---: | ---: | ---: | ---: | ---: |
| Triton-Ascend | 0.9270 | 0.6419 | 85 | 0.6244 | 0.5885 |
| TileLang-Ascend | 0.4243 | 0.3146 | 6 | 0.5193 | 0.4980 |
| Ascend C | 0.3990 | 0.2871 | 6 | 0.4623 | 0.4473 |

阶段 5 的标准 FP16 GEMM，raw、torch-npu、Triton、TileLang、Ascend C 分别耗时 39.1、58.6、122.2、169.6、214.1 微秒。三个自定义实现的分配器峰值增量分别为 262656、787456、1051648 字节。结合代码与实测分配量，可以定位以下额外工作。端到端计时无法拆出单个指令、访存、流水等待或主机调度分别贡献了多少时间。

- **Triton** 的标准 GEMM 原先只有 8 个输出块。小输入仍经过 JIT 参数解析、自动微分封装，RMSNorm 还写回推理用不到的逆均方根。SwiGLU 在窄矩阵上每块处理 32 行，可并行的行块较少。
- **TileLang** 原先对半精度 GEMM 分配整份 FP32 结果再转换。RMSNorm 和 SwiGLU 通过 FP32 中间张量搬运数据，分离门控分支或补齐行列都增加调用。4096 列 RMSNorm 还要分段归约。
- **Ascend C** 原先每次乘法要把常规 KN 权重转成连续 NK 布局。64×64×32 分块在长 K 上重复装载和同步。向量路径与 TileLang 共用 FP32 整形过程。标准 FP16 的 RMSNorm 和 SwiGLU 两个后端各自需要 1052160 和 1574400 字节，输出本身只占 262144 字节。

## 分阶段计划

1. **基础算子，本次交付**。优先消除每次调用的重复工作、张量转换和小分块，记录三种 dtype、常规输入、非对齐尾部以及大投影。保留公开接口与训练梯度，逐项检查 CPU FP64、旧版输出、峰值内存和 P95。
2. **矩阵和向量的剩余差距**。针对小 M、FP32 权重转置、非整块补齐和超过 4096 列的归约分别测量。用设备时间线拆分主机调度和设备执行，比较固定权重预排布、分块流水和尾部掩码。预排布包含一次性成本，并验证权重更新后的结果。扩大到 BMM、GEMV、残差和归一化融合以及反向路径。
3. **注意力和 MoE**。标准 BF16 单卡相对原生的最大延迟差，Triton 出现在 MLA 前处理，约 1017 微秒。TileLang 和 Ascend C 出现在 MoE 前馈层，分别约 4508 和 4773 微秒。优先验证 Q/K 归一化、RoPE 与缓存写入融合，按专家分组投影，减少路由同步，再处理注意力反向分数矩阵与在线归约。覆盖空专家、全遮蔽行和长短序列。
4. **通信和端到端复测**。原双卡记录中三者均未快于原生。先拆分通信、重排和计算，评估分块通信与计算重叠，分别核对各 Rank 的梯度与最慢 Rank 的延迟。按实际模型的调用次数复测吞吐、尾延迟和峰值显存。

后续各阶段保留同机原生对照，先通过数值和边界测试，再根据多轮 P50 和 P95 决定是否启用。当前数据不支持推导整模型加速比。

## 实现与适用范围

| 算子 | Triton-Ascend | TileLang-Ascend 和 Ascend C |
| --- | --- | --- |
| GEMM | 小投影沿 M、N 各取至多 64，标准形状从 8 块增加到 32 块。大投影保留 128 上限 | FP32 累加后直接按目标类型写回。M、N 为 128 倍数、K 为 64 倍数且至少有 24 个输出块时选 128×128×64，否则为 64×64×32。Ascend C 的 FP16、BF16 在 Cube 内转置 16×16 子块 |
| RMSNorm | 推理省去逆均方根输出和写回，按行宽分配每块行数 | 对连续输入和权重，宽度 1 到 4096 的整行在片上做 FP32 归约和缩放。尾部补零，除数使用真实行宽 |
| SwiGLU | 以 8 行和至多 512 列为一块 | 直接读取前半 values、后半 gates，片上以 FP32 算出 values × SiLU(gates) 后写回。每半宽度不超过 4096 |

公开接口保留输入和输出 dtype，返回新张量，不修改输入。GEMM 为 [M,K] 乘 [K,N]，RMSNorm 沿最后一维，SwiGLU 将最后一维减半。Triton 要求连续输入，已编译的推理调用按设备、类型、网格和编译期参数复用，缓存最多 256 个入口，不保存张量或流。调试、挂钩、未对齐的指针和跨设备调用走常规 JIT。TileLang 和 Ascend C 保留宽行、非连续向量输入和训练的通用路径。两者的 FP32、INT8 或超出 KN 搬运步幅的权重仍用 NK 布局，INT8 保持 INT32 累加和输出。TileLang 按行组及 64 列补齐，Ascend C 在片上按 32 字节补齐。所有后端在调用时取当前流。

实现入口包括 Triton 的[推理调度](../../ascendkernel/triton/static_launch.py)、[投影](../../ascendkernel/triton/matmul.py)、[归一化](../../ascendkernel/triton/normalization.py)和[激活](../../ascendkernel/triton/activation.py)，以及 [TileLang 内核](../../ascendkernel/tilelang/kernels.py)、[Ascend C Cube](../../ascendkernel/ascendc/cube.h) 和[向量内核](../../ascendkernel/ascendc/packed.h)。[推理测试](../../tests/test_llm_tuning.py)在更换输入和执行流后重复调用，覆盖 1、67、512、768、4096 和 4097 列，检查矩阵的非对齐首地址与超宽输出。

## 同机复测

旧版取自 `b72d52b671b72b2bb7f3667dd6332a4b0c46a44c`。新版内核对应 `4333f3b` 和 `79e70ed`，测量及汇总脚本对应 `72cd892`。每个版本两轮，顺序为旧、新、新、旧。每轮用独立进程，第一轮旧版与新版之间包含开发和调试。下表为两轮 P50 的算术平均值，单位为微秒。自定义列依次为旧版 → 新版及速度比。两个对照列展示新版测量时的耗时。

| FP16 输入档 | 算子 | raw | torch-npu | Triton | TileLang | Ascend C |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 标准 | GEMM | 42.8 | 61.8 | 125.5 → 84.3 (1.49×) | 175.9 → 86.8 (2.03×) | 221.9 → 94.0 (2.36×) |
| 标准 | RMSNorm | 174.8 | 72.9 | 135.9 → 77.7 (1.75×) | 205.8 → 75.9 (2.71×) | 221.4 → 84.3 (2.63×) |
| 标准 | SwiGLU | 120.2 | 95.2 | 108.6 → 74.6 (1.45×) | 241.8 → 74.8 (3.23×) | 261.3 → 83.3 (3.14×) |
| 边界 | GEMM | 37.4 | 58.0 | 125.7 → 78.8 (1.60×) | 232.1 → 179.1 (1.30×) | 274.0 → 194.9 (1.41×) |
| 边界 | RMSNorm | 172.7 | 69.0 | 135.2 → 76.5 (1.77×) | 275.6 → 164.9 (1.67×) | 291.3 → 86.1 (3.38×) |
| 边界 | SwiGLU | 119.4 | 96.6 | 107.8 → 75.4 (1.43×) | 278.3 → 160.7 (1.73×) | 297.3 → 85.4 (3.48×) |
| 大尺寸 | GEMM | 51.0 | 69.4 | 139.2 → 97.7 (1.42×) | 298.2 → 115.7 (2.58×) | 339.9 → 116.1 (2.93×) |
| 大尺寸 | RMSNorm | 178.0 | 84.8 | 164.0 → 114.4 (1.43×) | 401.5 → 108.3 (3.71×) | 417.6 → 86.3 (4.84×) |
| 大尺寸 | SwiGLU | 133.4 | 107.8 | 121.2 → 91.5 (1.32×) | 276.8 → 100.5 (2.76×) | 269.9 → 85.9 (3.14×) |

对三种 dtype 和三档输入逐个计算速度比，再取中位数。每个算子每列 9 组，合计行每列 27 组。

| 算子 | Triton | TileLang | Ascend C |
| --- | ---: | ---: | ---: |
| GEMM | 1.49× | 1.69× | 1.72× |
| RMSNorm | 1.75× | 2.67× | 3.38× |
| SwiGLU | 1.43× | 2.56× | 3.14× |
| 合计 | 1.47× | 2.03× | 2.92× |

- 三个后端共 81 组，每组较慢的一轮新版 P50 仍低于较快的一轮旧版 P50，平均 P95 也全部降低。改善最小的是边界 FP32 Ascend C GEMM，261.3 → 233.0 微秒。最大的是大尺寸 BF16 Ascend C RMSNorm，421.8 → 86.4 微秒。
- 标准 FP16 的三种算子在三个自定义后端上的分配器峰值增量均为 262656 字节。TileLang 和 Ascend C 的 SwiGLU 由 1574400 降至 262656 字节。该数值只包含 PyTorch 分配器可见的增量，不含片上存储。
- 新版 GEMM 的 27 组结果仍全部慢于 raw 和 torch-npu。RMSNorm 有 26 组快于 raw，全部慢于 torch-npu。SwiGLU 有 24 组同时快于两条对照，剩余 3 组是 TileLang 边界输入。小矩阵的补齐代价和原生库的投影优势仍值得优先分析。
- 未改动的 raw 和 torch-npu 速度比中位数分别为 1.006 和 1.042，单项范围分别为 0.895–1.147 和 0.993–1.123。两轮测量无法精确区分百分之几的变化，特别是边界 FP32 GEMM。需增加独立轮次再判断接近的结果。
- 为检查对照组波动的影响，将每条自定义速度比除以同一输入下 torch-npu 的速度比，再取中位数，Triton、TileLang、Ascend C 分别为 1.423×、1.975×、2.804×。改用 raw 作为对照，分别为 1.450×、1.918×、2.814×。两种计算下 81 组均大于 1。这项检查不能排除所有测量噪声。

## 精度

先以同一份输入独立执行 CPU FP64 参考，校验设备、形状、dtype、输入保持、有限值位置和相对 L2。阈值为 `max(torch.finfo(dtype).eps, 2e-5)`。下表是三个自定义后端在全部形状和轮次的相对 L2 最大值。直接比较在测量后重新调用公开接口，比较新版两轮各自的输出和第一轮旧版保存的对应输出。复核两轮旧版保存的全部 27 组张量，数值数据逐字节一致。

| 类型 | 旧版对 CPU | 新版对 CPU | Triton 对旧版 | TileLang 对旧版 | Ascend C 对旧版 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 2.2018e-4 | 2.2018e-4 | 0 | 6.4909e-6 | 5.3995e-6 |
| BF16 | 1.8141e-3 | 1.8141e-3 | 0 | 1.5588e-5 | 1.5793e-5 |
| FP32 | 2.8642e-7 | 2.8642e-7 | 0 | 8.9265e-8 | 8.3486e-8 |

81 组里 74 组逐值相同。变化集中在归约顺序发生改变的 RMSNorm，包括大尺寸下 TileLang 与 Ascend C 的 6 组，以及 TileLang 边界 FP32 的 1 组。最大绝对差是大尺寸 BF16 Ascend C 的 0.00390625。各组均通过原有门限。

## 复现方法

在同一台 Ascend910_9392 上测试，单卡可见，CANN 9.1.0，Python 3.12.13，PyTorch 2.14.0+cpu，torch-npu 2.14.0，Triton 3.2.0，triton-ascend 3.2.1，TileLang 0.1.4+ubuntu.24.3.cann910，构建 d182ae8f，毕昇 15.0.5，目标 dav-2201。环境变量和编译器包装脚本保持一致。种子 2026，CPU 线程数 2。每条路径先检查精度和内核调用，再关闭记录，预热 20 次、测量 100 次。预热结束和每次停表前均同步 NPU。计时含公开接口的布局转换、分配、主机调用与同步，排除 JIT 编译、造数、校验及结果保存。后端顺序固定为 raw、torch-npu、Triton、TileLang、Ascend C。

| 输入档 | GEMM 左、右 | RMSNorm 输入、权重 | SwiGLU 输入 |
| --- | --- | --- | --- |
| standard | 256×512、512×512 | 256×512、512 | 256×1024 |
| boundary | 17×67、67×67 | 17×67、67 | 17×134 |
| large | 512×1024、1024×2048 | 1024×4096、4096 | 1024×8192 |

按 [AGENTS.md](../../AGENTS.md) 及共享规则申请资源和取得启动许可，参照[离线环境](tilelang_ascend.md#离线环境)确认依赖。用宿主机在共享仓库根目录准备干净的旧版本，复制同一份[测量入口](../../benchmarks/llm_tuning.py)。使用新的私有输出目录。

```bash
mkdir -p reports
out=$(mktemp -d "$PWD/reports/tuning.XXXXXXXX")
mkdir "$out/before"
git archive b72d52b671b72b2bb7f3667dd6332a4b0c46a44c | tar -x -C "$out/before"
cp benchmarks/llm_tuning.py "$out/before/benchmarks/"
printf '%s\n' "$out"
```

通过 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 执行以下测量。在容器内进入共享仓库根目录，将 `out` 设为上一步打印的绝对路径。四轮在同一容器串行执行，单独启动或重试需重新核验许可。

```bash
set -eu
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
export TILELANG_CACHE_DIR=/tmp/tilelang-cache MPLCONFIGDIR=/tmp/mpl-tilelang
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0
(cd "$out/before" && python-tl -m benchmarks.llm_tuning --output "$out/pre.jsonl")
python-tl -m benchmarks.llm_tuning --output "$out/post1.jsonl" --reference "$out/pre.jsonl"
python-tl -m benchmarks.llm_tuning --output "$out/post2.jsonl" --reference "$out/pre.jsonl"
(cd "$out/before" && python-tl -m benchmarks.llm_tuning --output "$out/pre2.jsonl")
```

旧版会在 JSONL 旁保存逐项输出张量，供 `--reference` 比较。设备任务结束后确认无残留并按原通道释放。用宿主机在仓库根目录运行[汇总入口](../../benchmarks/tuning_report.py)。

```bash
python3 -B -m benchmarks.tuning_report \
    --before "$out/pre.jsonl" "$out/pre2.jsonl" \
    --after "$out/post1.jsonl" "$out/post2.jsonl" \
    --output "$out/results.csv"
```

汇总按算子、输入档、dtype 配对，校验环境、预热和计时次数、输入形状、步幅、内容摘要与内核记录。完整矩阵每轮 27 条，汇总 135 行。CSV 同时给出两轮 P50、平均 P50 和 P95、两轮中最大的分配器峰值及最差误差。两个对照组没有保存输出张量，直接比较旧版的字段留空。

## 回归结果

在同一镜像中执行 `ruff check .`、`ruff format --check .` 和 `python-tl -m pytest -p no:cacheprovider -q --tb=short`。两项 Ruff 检查均通过。第一次全仓测试的连接中断，Docker 执行事件确认退出码为 0。再次完整执行并直接保存日志，739 项通过，39 项需要 torchrun。227 条警告来自多线程进程的 fork 提示、CANN 的转义序列和旧线程 API。

双卡用 `python-tl -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 -m pytest` 分组执行这 39 项，每个 Rank 均通过 24 项[后端配对及全局梯度](../../tests/test_torch_npu_distributed.py)、8 项 [raw 通信](../../tests/test_raw_distributed.py)、1 项[基础通信](../../tests/test_distributed_communication.py)及 6 项[专家并行](../../tests/test_distributed_expert_parallel.py)。双卡只做正确性回归，本轮速度比较全部来自单卡。
