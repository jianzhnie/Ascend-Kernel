# 第六轮 GEMM 优化

对照[第五轮](llm_tuning_round5.md)的 `62f9e351d18568c11988371534845caff317dc90`。本轮只改 GEMM 推理启动路径。五方各测 16 个形状、3 种类型。下文的三种自研实现指 Triton-Ascend、TileLang-Ascend 和 Ascend C。

- 在两种独立进程顺序下，144 项中有 142 项的 P50 都改善，141 项的 P95 都改善。小矩阵的 45 项 P50 和 P95 均改善。主实验中与同轮 raw 的 P50 差距中位数从 19.75 降至 9.11 微秒，反序从 19.88 降至 8.89 微秒。
- TileLang BF16 small 的四进程平均 P50 从 49.80 降至 35.68 微秒。Triton FP32 decode 从 62.26 降至 52.68 微秒。后者四轮都更快，绝对延迟的跨进程波动仍在。
- 两个顺序下，三种自研实现相对旧版输出的最大绝对误差和相对 L2 都为 0。所有后端的峰值额外显存保持不变。

## 为什么先改主机路径

[第五轮](llm_tuning_round5.md)的 TileLang BF16 small 在同进程交替测量中 8 对 P50 都回退。Triton FP32 decode 在交替测量中 8 对都加速，独立进程反序复测却回退。单一测试顺序不足以区分主机调度、输入差异和设备执行。

本轮保留 `C[m,n] = Σ_k A[m,k] B[k,n]` 的所有设备内核、tile、K 累加顺序和舍入位置。small 的 M×K×N 为 8×256×512，decode 为 1×1024×2048。按每个乘加算两次运算，两者分别只需约 210 万和 419 万次有效浮点运算。每次都分配独立结果，保留实际地址、流和输入的读写依赖。若主机路径确有影响，固定内核后，单次调用延迟与连续提交的均摊开销应能分别反映这种变化。

- [可选主机扩展](../../ascendkernel/llm/host.cpp)用当前 torch 与 torch-npu 的 ABI 编译，把矩阵检查、输出分配、流和地址获取移入 C++。只处理同一当前 NPU 上连续、16 字节对齐、同类型、无需梯度的二维矩阵。每次调用重新检查尺寸和参数，保留原有步幅上限、梯度和错位视图处理。
- TileLang 和 Ascend C 将编译好的入口和形状参数交给 torch-npu 的 `RunOpApiV2`。任务持有输入，在输出分配所在的当前流上按顺序提交，输出地址每次重新获取。原先 Python 路径逐次解析裸地址并获取等待队列的流。转置权重、非连续输入等仍经原有分支。
- [Triton](../../ascendkernel/triton/static_launch.py) 首次仍由框架编译和建立缓存。命中兼容的 3.2.0 启动器时合并分配与参数传递，工作区仍由 Triton 管理。调试、钩子及性能采集条件保留原分支。
- [加载器](../../ascendkernel/llm/host.py)针对 torch 和 torch-npu 2.14，需要 CANN、Ninja、缓存分配器和 C++ 编译器。首次编译会增加冷启动成本，本轮计时排除编译。编译不可用时走 Python 路径。也可在启动进程前设置 `ASCEND_KERNEL_GEMM_HOST=0` 关闭扩展。复现新版测量时使用 `--require-gemm-host` 阻止扩展不可用时静默进入对照路径。

本轮计时覆盖公开接口、分配、提交和完成同步。没有用设备事件单独测算核内时间，无法把收益精确地拆成 Python、排队、分配和设备执行四部分。没有改变批量语义，也没有把多次 GEMM 融合为一次。

调试中发现，若队列闭包同时引用输出张量，80 次不保留结果的预热会推迟这批输出被回收，两个后端最大多分配 331,390,464 字节。最终实现仅向队列传递输出地址，利用同一分配流的顺序保证被丢弃的输出可安全复用。多个仍在使用的输出保持独立，关闭 NPU 显存缓存时保留原路径。[测试](../../tests/test_llm_tuning.py)覆盖同流前序写入、后序消费、非默认流、32 次连续丢弃结果的峰值和运行时禁用扩展。下列所有数字均取修正后重新运行的实验。

## 五方单次延迟

沿用 `--round-five` 的 16 个形状。相同输入和 CPU 亲和性下，主实验按旧、新、新、旧启动，反序按新、旧、旧、新启动。每进程每项预热 80 次，再测 400 次。计时前和每次结束前同步 NPU。每个顺序中，先对两个同版本进程的分位数取平均，再对每个后端的 48 项分别取中位数。差距为后端减同轮 raw，负值表示更快。加速比为旧版耗时除以新版耗时。各列单独汇总，不能直接用表中两个中位数相减还原差距。

### 主实验数据

| 后端 | P50 微秒 | 比 raw 多用的微秒 | 耗时 / raw | 加速比 | 变快项 | 差距缩小项 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw PyTorch | 43.2 → 43.8 | 0.0 → 0.0 | 1.00 → 1.00 | 1.008× | 29 | 0 |
| torch-npu | 63.5 → 63.4 | 21.1 → 20.7 | 1.48 → 1.49 | 1.006× | 27 | 25 |
| Triton-Ascend | 63.9 → 55.8 | 22.7 → 14.5 | 1.51 → 1.32 | 1.175× | 48 | 48 |
| TileLang-Ascend | 60.7 → 51.9 | 17.5 → 9.5 | 1.44 → 1.24 | 1.168× | 48 | 48 |
| Ascend C | 57.1 → 44.3 | 15.7 → 0.3 | 1.39 → 1.01 | 1.269× | 48 | 48 |

### 反序数据

| 后端 | P50 微秒 | 比 raw 多用的微秒 | 耗时 / raw | 加速比 | 变快项 | 差距缩小项 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw PyTorch | 41.2 → 43.2 | 0.0 → 0.0 | 1.00 → 1.00 | 1.000× | 24 | 0 |
| torch-npu | 62.9 → 66.5 | 20.7 → 22.3 | 1.50 → 1.51 | 0.994× | 21 | 16 |
| Triton-Ascend | 63.9 → 54.4 | 22.9 → 14.2 | 1.55 → 1.31 | 1.169× | 47 | 48 |
| TileLang-Ascend | 59.4 → 51.7 | 19.5 → 9.0 | 1.48 → 1.21 | 1.187× | 47 | 47 |
| Ascend C | 58.5 → 43.6 | 16.7 → 2.2 | 1.42 → 1.04 | 1.320× | 48 | 48 |

主实验中 24 项新版 P50 快于同轮 raw，反序为 17 项。小矩阵组包含 `micro`、`small`、`tail`、`small_tail` 和 `row_edge`，两个顺序的加速比中位数分别是 1.299× 和 1.318×。反序中的回退集中在 decode。FP16 Triton 从 56.20 升至 56.54 微秒，FP16 TileLang 从 50.32 升至 50.39 微秒。两者的 P95 也上升，另有 BF16 TileLang 的 P95 从 54.78 升至 55.16 微秒。

### 重点形状

各格为旧版 → 新版，单位微秒。每个 CSV 另含每轮分位数、分块、与 raw 的差距、预排布及精度。

| 后端 | 形状 | 类型 | 主实验 P50 | 主实验 P95 | 反序 P50 | 反序 P95 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Triton-Ascend | decode | FP32 | 65.63 → 49.59 | 68.45 → 51.00 | 58.90 → 55.77 | 60.91 → 57.88 |
| TileLang-Ascend | small | BF16 | 52.22 → 36.71 | 53.76 → 40.52 | 47.39 → 34.65 | 48.87 → 36.53 |
| TileLang-Ascend | small_tail | BF16 | 49.51 → 39.54 | 51.12 → 42.81 | 48.36 → 36.23 | 49.84 → 37.94 |
| TileLang-Ascend | row_edge | BF16 | 48.32 → 39.07 | 49.97 → 42.41 | 48.44 → 37.05 | 50.00 → 39.98 |
| Triton-Ascend | decode_tail | FP32 | 61.14 → 51.04 | 63.91 → 52.58 | 57.66 → 46.37 | 59.29 → 47.76 |
| Triton-Ascend | long_k | FP16 | 72.11 → 65.07 | 74.64 → 66.75 | 72.81 → 62.59 | 74.97 → 64.88 |
| TileLang-Ascend | long_k | FP32 | 112.68 → 105.75 | 114.56 → 107.85 | 113.45 → 103.82 | 115.74 → 106.62 |
| TileLang-Ascend | deep_k | FP32 | 111.22 → 108.45 | 113.53 → 111.29 | 111.11 → 104.79 | 113.16 → 107.06 |
| TileLang-Ascend | decode_long_k | FP32 | 63.49 → 58.14 | 65.42 → 59.78 | 68.20 → 55.21 | 70.17 → 56.70 |
| TileLang-Ascend | panel_tail | FP32 | 101.42 → 96.31 | 103.97 → 98.50 | 98.22 → 94.00 | 100.11 → 96.41 |
| Triton-Ascend | panel_tail | FP16 | 75.04 → 63.26 | 77.95 → 70.80 | 69.79 → 63.46 | 74.20 → 66.34 |
| Ascend C | unaligned_k | FP16 | 62.43 → 54.63 | 64.83 → 56.65 | 64.49 → 52.35 | 67.76 → 55.18 |

### 跨进程波动

每格按主实验两轮、反序两轮列出 4 个独立进程的 P50。极差取最大值减最小值，不能用单个进程的 P95 替代。最后两列以各进程同一输入的 raw 为对照，单位均为微秒。

| 后端和用例 | 版本 | 各进程 P50 | 极差 | 与 raw 的平均差距 | 差距极差 |
| --- | --- | --- | ---: | ---: | ---: |
| Triton FP32 decode | 旧 | 65.44、65.81、58.90、58.90 | 6.91 | 18.41 | 5.47 |
| Triton FP32 decode | 新 | 49.89、49.29、56.68、54.86 | 7.39 | 6.54 | 2.82 |
| TileLang BF16 small | 旧 | 56.08、48.37、47.26、47.51 | 8.82 | 14.24 | 7.43 |
| TileLang BF16 small | 新 | 36.49、36.93、32.89、36.41 | 4.04 | 1.55 | 5.84 |

Triton 新版相对 raw 的差距更稳定，但绝对 P50 极差增大 0.48 微秒。对应新版的 raw 也从前两轮的 43.81、44.41 微秒变化到 48.98、47.36 微秒。样本量不足以把波动归因于特定硬件或调度机制。

## 同进程交替与连续提交

单次调用对每个形状、类型及后端，在同一进程中交替新旧顺序共 8 对。两版共享实际输入，每对每版预热 50 次、测 300 次，各取 8 个分位数的中位数。另计算每对新版减旧版的差值中位数，保留每对分位数和新版胜场。

连续提交仅测 decode、small、micro、tail、small_tail、row_edge 和 decode_tail，每个样本连续发起 16 次独立 GEMM，再同步并除以 16。每对每版预热 10 组、测 60 组。同样做 8 对。该列衡量流水提交时的均摊时间，不代表单个请求的延迟。每次调用照常创建独立输出，不保留前 15 次结果。

| 后端 | 单次 P50 加速比中位数 | 单次 P50 变快项 / 48 | 连续提交 P50 加速比中位数 | 连续提交 P50 变快项 / 21 |
| --- | ---: | ---: | ---: | ---: |
| raw PyTorch | 1.000× | 24 | 1.000× | 7 |
| torch-npu | 0.999× | 19 | 1.001× | 13 |
| Triton-Ascend | 1.163× | 48 | 1.323× | 21 |
| TileLang-Ascend | 1.135× | 45 | 2.115× | 21 |
| Ascend C | 1.251× | 47 | 2.500× | 21 |

三种自研实现单次调用的 P50 平均差距从 20.58 降至 11.17 微秒，10/144 项快于 raw。连续提交的 63 项 P50、P95 均改善，P50 平均差距从 20.63 降至 6.73 微秒，5/63 项快于 raw。两个集合覆盖的形状不同。

| 用例 | 单次 P50 | 单次 P95 | P50 配对差中位数 | 连续提交每次 P50 | 新版同轮 raw 每次 P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Triton FP32 decode | 58.00 → 49.93 | 60.16 → 51.55 | −8.36 | 35.45 → 26.64 | 12.40 |
| TileLang BF16 small | 46.96 → 36.97 | 47.99 → 41.55 | −9.95 | 28.74 → 13.42 | 11.25 |

两项的单次 P50 和 P95 都是 8 对全胜。另有 4 项的单次 P50、P95 同时上升。TileLang 的 FP16、BF16 unaligned_k 分别从 69.29、65.89 升至 71.60、68.42 微秒，FP16 decode_tail 从 47.83 升至 50.72 微秒。Ascend C BF16 unaligned_k 从 57.54 升至 58.34 微秒，逐对计票为 4 胜 4 负。这些项在独立进程两种顺序下均改善，下一步可固定输入地址、主机亲和性和队列配置，单独剖析尾块任务的提交与等待时间。

### 五次独立启动的配对复测

为区分同进程收益与进程间波动，额外启动 5 个进程，每次只测 decode 和 small，覆盖 FP32、BF16 和五个后端。每次仍做 8 对，共 40 对。下表先取每进程 8 个分位数的中位数，再跨进程汇总，单位微秒。

| 用例 | 旧版各进程 P50 | 新版各进程 P50 | P50 极差 | P95 极差 | P50 / P95 胜场（各 40 对） |
| --- | --- | --- | ---: | ---: | ---: |
| Triton FP32 decode | 58.68、59.66、59.59、59.83、60.14 | 49.61、50.71、50.65、50.02、50.74 | 1.46 → 1.13 | 1.58 → 1.34 | 40 / 40 |
| TileLang BF16 small | 54.61、48.49、48.11、48.41、48.54 | 41.09、36.69、48.67、37.29、36.61 | 6.51 → 12.06 | 7.11 → 9.79 | 32 / 32 |

Triton 的每进程 P50 配对差中位数在 −9.92 至 −9.05 微秒之间，方向一致。TileLang 有 4 个进程改善，第三个进程 8 对都回退，P50 配对差中位数为 +0.53 微秒。该进程同轮 raw 也较慢，达到 45.01 微秒。保留该样本。两种跨进程实验覆盖的形状、预热及共享状态不同，不能合并估计极差。下一步建议记录主机线程所在 CPU、队列等待时间和设备时间线，验证调度变化能否解释偶发回退。

## 精度和显存

用相同目标类型的输入在 CPU 上转为 FP64 计算矩阵乘积。下表为 16 个形状中最大的相对 L2，两个进程顺序结论相同。最后一列直接比较自研实现的新旧输出。

| 后端 | FP16 | BF16 | FP32 | 相对旧版的最大相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| raw PyTorch | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.725e-07 → 5.725e-07 | — |
| torch-npu | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.725e-07 → 5.725e-07 | — |
| Triton-Ascend | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.714e-07 → 5.714e-07 | 0 |
| TileLang-Ascend | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.714e-07 → 5.714e-07 | 0 |
| Ascend C | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.714e-07 → 5.714e-07 | 0 |

五方相对 CPU 的最大绝对误差分别为 FP16 0.007789、BF16 0.05923、FP32 2.561e-5。所有 384 条独立进程记录的输入签名和环境逐项匹配，有限值位置一致。两份配对报告各 240 行，峰值显存、内核和 tile 新旧一致。

## 验证

- 在 CANN 9.1 环境中执行 `ruff check .` 和 `ruff format --check .`，243 个文件通过。单卡运行 `python-tl -m pytest -p no:cacheprovider -q --tb=short`，1,142 项通过，39 项需要双卡，227 条警告来自多线程进程的 fork 提示和 CANN TBE 的语法及弃用提示。回归使用共享工作区已有的 `configs/tolerances/*.json`。
- 使用 `python-tl -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 -m pytest` 分七组验证，每个 Rank 分别通过 24 项 torch-npu、8 项 raw PyTorch、1 项基础通信和 6 项专家并行。双卡仅测正确性。
- 宿主机运行 `pre-commit run --all-files`。用[离线复核脚本](../../.agent/skills/ai-infra-optimization/scripts/compare_runs.py)检查 480 条 P50 与 P95 对比，按 CSV 精度复算配对差和胜场。单次同步和成组提交分开验证。

## 复现

使用 AArch64、Ascend910_9392，镜像 ID 前缀 `3517e0942670`。CANN 9.1.0，Python 3.12.13，torch 2.14.0+cpu，torch-npu 2.14.0，triton-ascend 3.2.1，实际导入 Triton 3.2.0，TileLang 0.1.4+ubuntu.24.3.cann910，毕昇 15.0.5，目标 dav-2201。镜像里 Triton 的 pip 元数据为 3.5.0，实测及启动特化以导入版本为准。TileLang 采用[离线安装流程](tilelang_ascend.md#离线环境)。可选 ms-service-profiler 有缺失和不匹配的依赖，本次测量不使用它。

新版实现对应 `39ecaf3` 和 `aa4df7c`，专项测试为 `b0b50d8`，测量脚本为 `9c65418`。按 [AGENTS.md](../../AGENTS.md) 及最新共享规则排队申请和核验资源。完成全部验证后核实无残留，按原通道主动释放。在本轮仓库根目录准备旧版。

```bash
mkdir -p reports
out=$(mktemp -d "$PWD/reports/round6.XXXXXXXX")
mkdir "$out/before"
git archive 62f9e351d18568c11988371534845caff317dc90 | tar -x -C "$out/before"
cp benchmarks/llm_tuning.py "$out/before/benchmarks/"
cp -R "$out/before/ascendkernel" "$out/baseline_kernel"
find "$out/baseline_kernel" -name '*.py' -type f -exec sed -i -E 's/^([[:space:]]*(from|import) )ascendkernel\./\1baseline_kernel./' {} +
printf '%s\n' "$out"
```

获得启动许可后，通过 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 进入容器，切换至同一仓库根目录，把 `out` 设为上一步打印的绝对路径。下列命令按一组作业顺序运行。若分两次启动或重试，须在每次启动前重新核验和申请许可。

```bash
set -eu
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
export TILELANG_CACHE_DIR=/tmp/tilelang-cache MPLCONFIGDIR=/tmp/mpl-tilelang
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0
unset ASCEND_KERNEL_GEMM_HOST
args=(--round-five --warmup 80 --iterations 400 --seed 2026)
for run in old3 new3 new4 old4 new5 old5 old6 new6; do
    if [[ $run == old* ]]; then
        (cd "$out/before" && taskset -c 16-23 python-tl -m benchmarks.llm_tuning "${args[@]}" --output "$out/$run.jsonl")
    else
        taskset -c 16-23 python-tl -m benchmarks.llm_tuning "${args[@]}" --require-gemm-host --reference "$out/old3.jsonl" --output "$out/$run.jsonl"
    fi
done

paired=(--require-gemm-host --baseline-package baseline_kernel --pairs 8 --seed 2026)
PYTHONPATH="$out:$PWD" taskset -c 16-23 python-tl -m benchmarks.gemm_interleaved \
    "${paired[@]}" --warmup 50 --iterations 300 --output "$out/interleaved.csv"
PYTHONPATH="$out:$PWD" taskset -c 16-23 python-tl -m benchmarks.gemm_interleaved \
    "${paired[@]}" --profile decode small micro tail small_tail row_edge decode_tail \
    --calls-per-sample 16 --warmup 10 --iterations 60 --output "$out/grouped.csv"

for i in 1 2 3 4 5; do
    PYTHONPATH="$out:$PWD" taskset -c 16-23 python-tl -m benchmarks.gemm_interleaved \
        --require-gemm-host --baseline-package baseline_kernel --pairs 8 --seed 2026 \
        --profile decode small --dtype float32 bfloat16 \
        --warmup 50 --iterations 300 --output "$out/repeat$i.csv"
    wc -l "$out/repeat$i.csv"
done
```

宿主机执行以下命令汇总。保留第一轮旧版 JSONL 及旁边的张量文件，供后续所有新版输出做同一参考的直接比对。两组 CSV 单独汇总，分别检查四轮输入签名、环境、形状、步幅、内核记录和计时参数。

```bash
python3 -B -m benchmarks.tuning_report --before "$out"/old{3,4}.jsonl \
    --after "$out"/new{3,4}.jsonl --output "$out/results.csv"
python3 -B -m benchmarks.tuning_report --before "$out"/old{5,6}.jsonl \
    --after "$out"/new{5,6}.jsonl --output "$out/reverse.csv"
python3 .agent/skills/ai-infra-optimization/scripts/compare_runs.py \
    "$out"/{results,reverse,interleaved}.csv --profile decode --dtype float32 --backend triton
```
