# 第四轮 GEMM 优化

本轮以[第三轮](llm_tuning_round3.md)的 `5cf1e2cf9c492e8f44f388a49934ea8ffbbf6ebc` 为基线。比较 raw PyTorch、torch-npu、Triton-Ascend、TileLang-Ascend 和 Ascend C 在同一台 Ascend910_9392 上的单卡 eager 前向延迟和误差。主实验共有 165 条配对记录。

[第五轮](llm_tuning_round5.md)进一步检查反序复测中的 Triton FP32 decode 和 FP16 long_k，补充小矩阵与非对齐末块，并对比 TileLang FP32 的两级流水选择。

## 目标与约束

[第三轮报告](llm_tuning_round3.md)显示 FP32 的 512×2048 乘 2048×1024 在 TileLang 上耗时 192.31 微秒，其中预排布后仍需 144.47 微秒。raw 为 64.65 微秒。此次分别检查权重布局、K 循环和启动路径。跨轮主机条件可能不同，所有加速比都按本次重新测量的旧版计算。

`C[m,n] = Σ_k A[m,k] B[k,n]`。按 M、N 切分时每块只写自己的输出。沿 K 的部分和留在 FP32 累加器中，最终一次写回输入类型。权重从逻辑 K×N 读取，连续 KN 的地址增量为 `kN + n`，预排布 NK 的转置视图为 `nK + k`，基址均含张量本次的存储偏移。输入可更新，输出单独分配。保持各后端的原有步幅契约，含梯度的调用继续走原有自动微分入口。

### FP32 权重

TileLang 之前先把连续的 K×N 权重复制成 N×K。在上述 long_k 形状中，权重为 8 MiB，每次转换额外读写合计约 16 MiB。直接用默认搬运读 KN 曾在 8×256×512 输出 NaN。试用内核 prelude 后，检查编译产物发现昇腾后端未写入该段代码，相同用例仍失败。

现在用 [TileLang 编译参数](../../ascendkernel/tilelang/runtime.py)仅为 FP32 正向 KN 投影包含[面板搬运特化](../../ascendkernel/tilelang/float_panel.h)。32 字节的 C0 有 8 个 FP32 元素，借用本项目 [Ascend C 的 LoadData3D 方式](../../ascendkernel/ascendc/cube.h)将面板视作高 1、宽为 L1 面板深度的特征图，按 L0 子块深度装载。TileLang 继续生成其余分块、流水、矩阵乘加和写回，不调用其他后端的 GEMM。编译缓存键带头文件内容摘要。该特化依赖本轮 TileLang-Ascend 的模板签名，升级后应重新检查。预排布视图和 N 超过 65535 的输入保留 NK 路径。K 超出原 Cube 步幅限制仍报错。

### 长 K 调度

- [Triton](../../ascendkernel/triton/matmul.py) 对采用 128 边长且 K 至少为 1024、能被 128 整除的矩阵，K 步长从 64 提高到 128。M≤16、N≤512、K≥4096 且为 256 倍数时，FP16/BF16 用 256。其他情况保持原有短行和尾块策略。
- [TileLang](../../ascendkernel/tilelang/kernels.py) 分开配置 L1 搬运深度和 L0 计算深度。对齐的大块 FP16/BF16 在 K 为 512 倍数时 L1 每次搬 256，L0 每次算 128。FP32 对齐长 K 使用 128 和 64。每侧 L1 每槽最多 64 KiB，两侧各两槽共 256 KiB。每侧 L0 两槽合计最多 64 KiB。128×128 的 FP32 累加器占 64 KiB。按 4096 的 K 计算，半精度 L1 迭代数从 32 减至 16，L0 仍做 32 次。未对齐面板继续串行清零后再读。
- [Ascend C](../../ascendkernel/ascendc/cube.h) 的 FP16/BF16 在 K≥512 且为 128 倍数时把双缓冲面板扩为 128 深度。保留原有的搬运、计算事件和末块写回。FP32、INT8 和未对齐的 K 保留原有块深度。未引入 split-K 或额外的全局部分和。

### 启动路径

[共享推理入口](../../ascendkernel/llm/matmul.py)在有界缓存中按后端、类型、M/N/K 和布局绑定形状。TileLang 将动态参数顺序映射为实际维度，Ascend C 预先计算块数、类型编码并检查 32 位寻址范围。公开接口逐次验证类型、设备和形状，按需连续化，持有实际缓冲区并在对应设备上读取当前流。缓存不保存地址、流或权重副本。

[Triton 启动器](../../ascendkernel/triton/static_launch.py)在导入版本为 3.2.0 且有当前原始流接口时复用已初始化的启动器、函数句柄和元数据，避免每次访问编译对象时重复检查。保留普通启动和分析钩子路径，调试、未对齐地址和跨设备输入仍按原来逻辑处理。

## 单变量试验

以下为探索数据，固定同一输入和预分配输出，测量同步调用。它们不包含完整公开接口的分配和全部检查，不能与下方端到端表格直接相减。

| 试验 | M×K×N | 类型 | 旧 → 新 | P50 微秒 |
| --- | --- | --- | --- | ---: |
| Triton K 步长 | 512×2048×1024 | FP32 | 64 → 128 | 99.96 → 91.20 |
| Triton K 步长 | 512×2048×1024 | FP16 | 64 → 128 | 63.05 → 64.04 |
| Triton K 步长 | 384×4096×1024 | FP16 | 64 → 128 | 69.69 → 63.60 |
| Triton K 步长 | 256×512×512 | FP16 | 64 → 128 | 39.93 → 41.03 |
| TileLang L1 深度 | 512×2048×1024 | FP32 | 64 → 128 | 108.97 → 92.55 |
| TileLang L1 深度 | 512×2048×1024 | FP16 | 128 → 256 | 58.48 → 50.89 |
| TileLang L1 深度 | 8×4096×512 | FP32 | 64 → 128 | 51.06 → 42.74 |
| Triton 启动 | 8×256×512 | FP16 | 默认 runner → 缓存启动器 | 37.75 → 34.37 |
| Triton 启动 | 512×2048×1024 | FP16 | 默认 runner → 缓存启动器 | 59.08 → 55.69 |
| TileLang 启动 | 8×256×512 | FP16 | 通用参数收集 → 形状绑定 | 34.27 → 28.50 |
| TileLang 启动 | 512×2048×1024 | FP16 | 通用参数收集 → 形状绑定 | 60.00 → 54.72 |

分块单次试验采用 Triton 20 次预热和 120 次测量，TileLang 30 次预热和 150 次测量。启动试验采用原、新、新、原顺序，每次预热 40 次、测量 300 次，按两次 P50 求均值。Triton 的 FP16 long_k 扩块单独略慢，端到端收益不能全部归于分块。256×512×512 保留较小的 Triton 步长。Ascend C 的启动和分块收益未单独拆分。

## 五方端到端结果

[测量入口](../../benchmarks/llm_tuning.py)包含第三轮全部 6 个 GEMM 形状，另外增加 micro、decode_long_k、unaligned_k、deep_k 和 multi_wave。每个形状覆盖 FP16、BF16 和 FP32，五个后端共 165 项。主实验按旧、新、新、旧顺序运行独立进程。每项预热 40 次，测量 200 次。预热后和每次调用结束后同步 NPU。计时包含公开接口、输出分配及必要的布局转换，排除编译、精度检查与单独的预排布实验。

每项分别取同版本两轮 P50、P95 的算术平均。耗时差取同一项后端与 raw 的 P50 之差，加速比取同一后端旧 P50 除以新 P50。表中各列独立取 33 项中位数，时间单位为微秒，箭头从旧版指向新版。最后两列为项数。

| 实现 | P50 | 多于 raw 的时间 | 耗时 / raw | 加速比 | P50 降低 | 差距缩小 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw PyTorch | 47.3 → 43.3 | 0.0 → 0.0 | 1.00 → 1.00 | 1.095× | 33 | 0 |
| torch-npu | 66.7 → 62.5 | 19.0 → 19.5 | 1.40 → 1.44 | 1.056× | 28 | 15 |
| Triton-Ascend | 72.6 → 62.5 | 27.1 → 24.4 | 1.58 → 1.63 | 1.125× | 33 | 27 |
| TileLang-Ascend | 87.1 → 60.2 | 37.6 → 18.5 | 1.76 → 1.52 | 1.213× | 33 | 30 |
| Ascend C | 64.9 → 58.3 | 23.4 → 17.6 | 1.55 → 1.38 | 1.187× | 33 | 30 |

- 99 项自定义 GEMM 的 P50 均下降，其中 88 项较慢的新版轮次也快于较快的旧版轮次。97 项 P95 下降。small 上的 Ascend C FP16 从 65.25 升至 65.98 微秒，Triton BF16 从 65.71 升至 67.20 微秒。
- 相比 raw，耗时差中位数从 26.60 缩至 21.68 微秒，87 项差距缩小，另外 12 项集中在 small、tail 和 prefill。耗时倍数下降的有 74 项。Triton 的倍数中位数略有上升。53 项快于 torch-npu，尚无一项快于 raw。
- K≥2048 且整齐分块的 4 组形状为 long_k、decode_long_k、deep_k、multi_wave。36 项的 P50、P95 和相对 raw 的绝对差距均改善。

### FP32 普通权重 P50

| 形状名 | M×K×N | raw PyTorch | torch-npu | Triton-Ascend | TileLang-Ascend | Ascend C |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| decode | 1×1024×2048 | 45.8 → 43.5 | 64.3 → 61.5 | 66.4 → 60.3 | 120.4 → 52.9 | 64.9 → 54.7 |
| small | 8×256×512 | 41.0 → 35.1 | 59.1 → 61.5 | 62.3 → 60.0 | 113.0 → 53.6 | 63.5 → 58.5 |
| tail | 17×67×67 | 40.5 → 34.3 | 59.1 → 55.3 | 62.3 → 56.0 | 101.7 → 52.2 | 63.4 → 57.7 |
| prefill | 256×512×512 | 43.1 → 39.8 | 61.3 → 57.6 | 65.4 → 59.1 | 115.9 → 51.5 | 63.8 → 54.5 |
| projection | 512×1024×2048 | 63.9 → 60.6 | 84.0 → 79.6 | 102.9 → 90.4 | 175.0 → 98.7 | 82.0 → 73.7 |
| long_k | 512×2048×1024 | 63.6 → 59.8 | 83.4 → 79.4 | 115.9 → 100.2 | 193.2 → 114.0 | 91.3 → 82.4 |
| micro | 16×128×64 | 35.1 → 31.5 | 59.2 → 54.4 | 62.3 → 54.6 | 114.9 → 48.4 | 63.9 → 53.6 |
| decode_long_k | 8×4096×512 | 45.4 → 42.2 | 64.7 → 61.4 | 71.1 → 64.0 | 130.4 → 64.4 | 64.3 → 53.6 |
| unaligned_k | 129×2051×257 | 58.5 → 55.3 | 78.6 → 74.6 | 91.6 → 84.2 | 145.5 → 96.9 | 85.2 → 76.3 |
| deep_k | 384×4096×1024 | 74.6 → 70.4 | 94.6 → 89.3 | 114.8 → 98.0 | 197.4 → 117.2 | 90.5 → 82.2 |
| multi_wave | 768×2048×1024 | 75.9 → 72.9 | 95.6 → 92.2 | 115.8 → 100.6 | 195.1 → 117.0 | 90.8 → 82.9 |

TileLang FP32 的加速比中位数为 1.95×。long_k 从 193.18 降至 114.02 微秒，分配器峰值增量从 10,488,832 降至 2,097,664 字节，少用约 8 MiB，与省去的权重副本相符。此处仍比 raw 慢 54.22 微秒，是最大的剩余差距。可在固定 KN 路径和启动方式后单独对照 Cube 的搬运与计算重叠。

[汇总脚本](../../benchmarks/tuning_report.py)对 FP32 另记转换成本 P、预排布调用 P50 和 P95。若常规调用比预排布多耗时 D，且 D>0，则首次有严格收益的调用次数为 `floor(P / D) + 1`，假定期间权重不变。D≤0 时留空。旧版 TileLang 的 11 项均需两次。新版 11 项预排布均未更快，long_k 的单次预排布调用为 119.55 微秒。Ascend C 两版均未观察到预排布收益。保留上游已有 NK 布局的兼容性，当前数据不支持为此额外复制权重。

### 跨精度加速比中位数

| 形状名 | raw PyTorch | torch-npu | Triton-Ascend | TileLang-Ascend | Ascend C |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode | 1.097× | 1.063× | 1.106× | 1.263× | 1.195× |
| small | 1.168× | 0.961× | 1.039× | 1.148× | 1.085× |
| tail | 1.169× | 0.947× | 1.096× | 1.144× | 1.099× |
| prefill | 1.141× | 1.043× | 1.106× | 1.268× | 1.164× |
| projection | 1.095× | 1.056× | 1.151× | 1.197× | 1.305× |
| long_k | 1.078× | 1.051× | 1.157× | 1.213× | 1.310× |
| micro | 1.173× | 1.075× | 1.133× | 1.180× | 1.196× |
| decode_long_k | 1.093× | 1.071× | 1.163× | 1.241× | 1.198× |
| unaligned_k | 1.093× | 1.068× | 1.093× | 1.098× | 1.128× |
| deep_k | 1.060× | 1.060× | 1.191× | 1.208× | 1.278× |
| multi_wave | 1.049× | 1.037× | 1.152× | 1.210× | 1.288× |

### 精度

以舍入至目标类型后的输入在 CPU 上做 FP64 矩阵乘法作为独立参考。下表为 11 个形状中最坏相对 L2 误差，显示 4 位有效数字。末列独立比较两个版本的自定义算子输出。主实验 99 项新旧最大绝对差和相对 L2 均为零。此结果仅覆盖所测输入，改变分块后仍应检查舍入误差。

| 实现 | FP16 | BF16 | FP32 | 新旧相对 L2 最大值 |
| --- | ---: | ---: | ---: | ---: |
| raw PyTorch | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.725e-07 → 5.725e-07 | — |
| torch-npu | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.725e-07 → 5.725e-07 | — |
| Triton-Ascend | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.714e-07 → 5.714e-07 | 0 |
| TileLang-Ascend | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.714e-07 → 5.714e-07 | 0 |
| Ascend C | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.714e-07 → 5.714e-07 | 0 |

## 反序复测

主实验中未改动的 raw 和 torch-npu 加速比中位数也达到 1.095× 和 1.056×，说明环境波动不可忽略。额外按新、旧、旧、新顺序重跑四个独立进程，保留单独的 165 条记录。两组实验都保留，不择优合并。

| 实现 | 主实验加速比 | 反序加速比 | 反序 P50 降低 | 反序差距缩小 | 两组差距均缩小 |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw PyTorch | 1.095× | 1.026× | 28 | — | — |
| torch-npu | 1.056× | 1.001× | 17 | 6 | 5 |
| Triton-Ascend | 1.125× | 1.101× | 32 | 29 | 26 |
| TileLang-Ascend | 1.213× | 1.196× | 33 | 31 | 29 |
| Ascend C | 1.187× | 1.178× | 33 | 32 | 29 |

- 反序复测中，99 项自定义 GEMM 有 98 项 P50 降低、98 项 P95 降低、92 项与 raw 的绝对差距缩小，差距中位数从 29.18 降至 21.27 微秒。仍有 99 项慢于 raw。Triton FP32 decode 的 P50 从 58.79 升至 58.95，FP16 long_k 的 P95 从 83.66 升至 88.75 微秒。后者的 P50 从 80.88 降至 78.81 微秒，尾延迟需要继续关注。
- 两组实验的交集有 84 项差距都缩小，涵盖全部 36 项对齐长 K。两组均未缩小的 4 项为 Triton 的 FP16 和 BF16 tail、FP16 prefill，以及 TileLang 的 FP16 tail。其余 11 项对运行顺序敏感。不能把整体 P50 下降解读成每项都稳定接近 raw。
- 反序的 TileLang FP32 加速比中位数是 2.03×。TileLang 和 Ascend C 同样未发现值得额外排布的权重。全部 99 项自定义输出相对主实验首轮旧版的最大绝对差为零。

## 复现

使用 AArch64、Ascend910_9392，镜像 ID 前缀 `3517e0942670`。CANN 9.1.0，Python 3.12.13，torch 2.14.0+cpu，torch-npu 2.14.0，triton-ascend 3.2.1，实际导入 Triton 3.2.0，TileLang 0.1.4+ubuntu.24.3.cann910，毕昇 15.0.5，目标 dav-2201。镜像里 Triton 的 pip 元数据为 3.5.0，实测及启动特化以导入版本为准。TileLang 采用[离线安装流程](tilelang_ascend.md#离线环境)。可选 ms-service-profiler 有缺失和不匹配的依赖，本次测量不使用它。

新版内核对应 `3403799`、`a86d902`，专项测试为 `2bdf12c`，两边使用 `03a8177` 的测量脚本。按 [AGENTS.md](../../AGENTS.md) 及最新共享规则排队申请和核验资源。在本轮仓库根目录准备旧版。

```bash
mkdir -p reports
out=$(mktemp -d "$PWD/reports/round4.XXXXXXXX")
mkdir "$out/before"
git archive 5cf1e2cf9c492e8f44f388a49934ea8ffbbf6ebc | tar -x -C "$out/before"
cp benchmarks/llm_tuning.py "$out/before/benchmarks/"
printf '%s\n' "$out"
```

获得启动许可后，通过 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 进入容器，切换至同一仓库根目录，把 `out` 设为上一步打印的绝对路径。下列命令按一组作业顺序运行。若分两次启动或重试，须在每次启动前重新核验和申请许可。

```bash
set -eu
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
export TILELANG_CACHE_DIR=/tmp/tilelang-cache MPLCONFIGDIR=/tmp/mpl-tilelang
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0
args=(--round-four --warmup 40 --iterations 200 --seed 2026)
for run in old1 new1 new2 old2 new3 old3 old4 new4; do
    if [[ $run == old* ]]; then
        (cd "$out/before" && python-tl -m benchmarks.llm_tuning "${args[@]}" --output "$out/$run.jsonl")
    else
        python-tl -m benchmarks.llm_tuning "${args[@]}" --reference "$out/old1.jsonl" --output "$out/$run.jsonl"
    fi
done
```

完成所有验证后核实无残留，按原通道释放资源。宿主机执行以下命令。保留第一轮旧版 JSONL 及旁边的张量文件，供后续所有新版输出做同一参考的直接比对。两组 CSV 单独汇总，分别检查四轮输入签名、环境、形状、步幅、内核记录和计时参数。

```bash
python3 -B -m benchmarks.tuning_report --before "$out/old1.jsonl" "$out/old2.jsonl" \
    --after "$out/new1.jsonl" "$out/new2.jsonl" --output "$out/results.csv"
python3 -B -m benchmarks.tuning_report --before "$out/old3.jsonl" "$out/old4.jsonl" \
    --after "$out/new3.jsonl" "$out/new4.jsonl" --output "$out/reverse.csv"
```

## 正确性验证

[单元测试](../../tests/test_llm_tuning.py)对照 CPU FP64，覆盖三种数据类型、K 为 127/128/129 和 513 的边界、非整行块、4096 深度、小矩阵、不同行步幅、非默认流、错位基址和权重更新。另用行选择矩阵检查 FP32 的 K×N 与预排布视图是否取到完全相同的坐标。在已缓存的 Triton 内核上安装并移除启动钩子，检查记录次数及四次输出。[汇总测试](../../tests/test_triton_report.py)覆盖预排布无收益、恰好打平、测量缺失及步幅错误。

容器内 `ruff check .` 和 `ruff format --check .` 通过。单卡 `python-tl -m pytest -p no:cacheprovider -q --tb=short` 全仓回归 959 项通过、39 项需 torchrun。227 条警告来自多线程 fork、CANN 转义序列和旧线程接口。回归使用共享仓库已有的 `configs/tolerances/*.json` 本地文件，旧版归档的五方测量不依赖这些文件。

双卡使用 `python-tl -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 -m pytest` 隔离为 7 组进程，两个 Rank 各通过 39 项。包括 24 项 [torch-npu](../../tests/test_torch_npu_distributed.py)、8 项 [raw PyTorch](../../tests/test_raw_distributed.py)、1 项[基础通信](../../tests/test_distributed_communication.py)及 6 项[专家并行](../../tests/test_distributed_expert_parallel.py)。重复异步微批的两种配置及异步反向分别启动。双卡只做正确性验证。宿主机复核 8 卡及测试进程，临时容器正常退出后通过原队列主动归还，回查为 `released`。
