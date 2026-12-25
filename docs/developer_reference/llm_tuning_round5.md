# 第五轮 GEMM 优化

后续的[第六轮实验](llm_tuning_round6.md)继续复测 TileLang BF16 small 和 Triton FP32 decode，补充主机提交和跨进程波动分析。

基线为[第四轮](llm_tuning_round4.md)的 `7d609df989670a75798f0f37fa01e53e8599f695`。本轮重测同机同输入的五个后端。主实验与反序复测各有 240 项，包含每轮分位数、分块、显存和误差。

同进程五方交替复测中，Triton FP32 decode 的 P50、FP16 long_k 的 P95 和 TileLang FP32 long_k 的 P50 均在 8 对测量中下降。三种实现的 144 项平均 P50 与 raw 的差距从 21.26 降至 18.87 微秒，仍全部慢于 raw。主要收益来自非对齐长 K。小矩阵改善有限，Triton FP32 decode 在独立进程反序复测中仍有回退。

## 问题与约束

第四轮反序复测中，Triton FP32 decode 的 P50 从 58.79 升至 58.95 微秒，FP16 long_k 的 P95 从 83.66 升至 88.75 微秒。此次分别更改 N、K 分块，同时检查小矩阵和 K 末块的性能。跨轮主机和软件缓存状态可能不同，以下加速比均由本轮配对数据计算。

每个输出为 `C[m,n] = Σ_k A[m,k] B[k,n]`。M、N 分块各自独占输出区域，K 分段按原顺序累加，越界 K 以零补齐。所有部分和留在 FP32，最后写回一次输入类型。K 分块可能改变浮点运算分组，所以同时对照旧版输出和独立的 CPU FP64 乘积。没有新增全局部分和、跨核归并或对输入的原地写入。保留各后端原有布局、梯度路径、设备、流和权重更新契约。

### 分块与流水

- [Triton](../../ascendkernel/triton/matmul.py) 在 M≤16、N≥2048、K 为 128 的倍数时，把 FP32 的 N 块扩至 128。decode 的输出块从 32 减到 16，降低了行向量的逻辑重复读取，但也减少了独立任务数。若此时 K≥1024 且 K 是 256 的倍数，K 块也扩至 256。M≤16、256≤N<1024 通常采用 64 列，但 FP32 在 K 不能被 128 整除时保留 32 列。FP16/BF16 从 K≥2048 起采用 256 深度。long_k 的每块循环由 16 降为 8，panel_tail 从 33 降为 9，代价是后者最后一次只有 3 个有效 K。掩码仍用于读写边界。
- [TileLang 和 Ascend C 的共用入口](../../ascendkernel/llm/matmul.py) 对 17≤M≤32 且 N、K 均不超过 256 的形状采用 32×32 输出块。以 17×67×67 为例，覆盖输出的矩形区域从 8192 个位置降到 3072 个，任务数从 2 增至 3。小矩阵的主机开销占比高，这一变化不能按面积等比例折算成耗时。
- [Ascend C](../../ascendkernel/ascendc/cube.h) 在上述小块和 M 块小于 128 且 K≥512 的浮点路径采用 128 深度。半精度大块允许同样深度的非对齐末块。末块先清零再搬入有效数据。64 行 FP32 的两个 128 深度 L0A 槽恰好占 64 KiB，128 行 FP32 仍保持 64 深度。

- [TileLang](../../ascendkernel/tilelang/kernels.py) 将 L1 面板数和每个面板内的 L0 流水分开选择。FP32 在 K≥1024 且 K 是 256 的倍数时，L1 每次读 256，L0 每次读 64。128×128 输出块单次 L1 装入两个操作数共 256 KiB，内部四段 L0 双缓冲，每侧两个槽合计 64 KiB。更小的输出块可同时保留两组 L1 操作数。K=4096 时，每块装载 L1 的循环从 32 次减为 16 次，L0 计算次数仍为 64。
- 遇到不能整除 K 的双缓冲路径，先流水计算所有完整面板，再用独立面板处理尾段。生成代码对不完整面板的清零依赖缓冲区起始偏移。末段单独分配使两侧都从各自零偏移装载，矩阵乘加保留前面的累加器。以 384×2051×1024 的 FP32 为例，16 个完整面板加一个有效深度为 3 的末块。两组完整面板和一组尾段合计最多 384 KiB 的 L1 存储。少于两个完整面板时保留直接循环。

## 单变量试验

### TileLang FP32 面板

使用预分配的同一组输入和输出，预热 40 次并测量 250 次，每次调用后同步。表中为 P50 微秒。列首数字为 L1 深度。对照项 128 双缓冲在试验开始和结束各测一次，表中取均值。各方案均保留 64 深度的 L0 分块，并和 CPU FP64 对照。

| 形状 | 128 双缓冲 | 128 三级 | 256 单缓冲 | 256 双缓冲 |
| --- | ---: | ---: | ---: | ---: |
| 1×1024×2048 | 30.37 | — | — | 29.37 |
| 8×4096×512 | 43.87 | — | — | 40.72 |
| 128×2048×256 | 37.70 | — | — | 36.32 |
| 512×2048×1024 | 93.90 | 94.21 | 86.58 | 编译失败 |
| 384×4096×1024 | 97.94 | 97.68 | 88.80 | — |
| 512×1024×2048 | 77.92 | 78.77 | 73.42 | — |
| 768×2048×1024 | 95.46 | 96.18 | 90.13 | — |

128×128 块以 256 深度进行 L1 双缓冲时，两个操作数共需 512 KiB。试编译过程中工作进程异常退出，未取得更具体的诊断。表中横线为未测，不能据此推断其他硬件的容量上限。三级流水在四个大矩阵上没有稳定收益。

### 固定缓冲区的 Triton 试验

同一进程和张量地址下用旧、新、新、旧、新、旧、旧、新的顺序调用 [GEMM 内核启动器](../../ascendkernel/triton/static_launch.py)。每轮预热 50 次，测量 500 次，每次同步。取每个版本四轮分位数的中位数。三元组是 M、N、K 块大小。计时包含启动和同步，省去输出分配和部分公开接口开销，单位为微秒。

| 输入 | 类型 | 分块 | P50 | P95 |
| --- | --- | --- | ---: | ---: |
| decode | FP32 | 16×64×128 → 16×128×256 | 38.68 → 35.68 | 41.34 → 38.48 |
| long_k | FP16 | 128×128×128 → 128×128×256 | 57.53 → 53.51 | 59.31 → 55.31 |
| small | FP16 | 16×32×128 → 16×64×128 | 37.97 → 37.47 | 39.38 → 38.93 |
| tail | FP16 | 32×64×64 → 32×64×128 | 38.20 → 38.08 | 39.78 → 39.70 |
| unaligned_k | FP16 | 64×64×64 → 64×64×256 | 56.45 → 51.74 | 58.38 → 53.76 |
| panel_tail | FP16 | 128×128×64 → 128×128×256 | 61.97 → 49.72 | 64.65 → 53.56 |

小矩阵在这里仅节省约 0.1 到 0.5 微秒。以 FP32 的 17×67×67 为例，仅调用 `new_empty` 分配结果并同步即需约 23 微秒。用缓存好的设备和类型调用 `torch.empty` 测得 23.52 微秒，保留原分配方式。

### Triton 同进程公开接口

在首版候选中，FP32 decode_tail 选择 16×64×128，12 次配对 P50 全部慢于旧版。固定旧版启动代码，在同一进程只替换分块选择函数，测量 16×32×64、16×64×128、16×32×128、16×128×128 的 P50 中位数分别为 54.57、56.45、53.45、59.11 微秒。最终为该类形状保留窄列块。对齐 decode 的 16×128×128 与 16×128×256 同法测得 52.82 和 52.29 微秒。

下表为最终代码的独立交替试验。A 为归档版 Triton，B 为新版，R 为 raw 的 `torch.mm`。新旧两个模块共用未修改的启动器和输入，每个形状依次运行三遍 `RABRBARBARAB`，每遍每种实现各四轮。每轮预热 50 次，测量 500 次，分别取 12 轮 P50 和 P95 的中位数，单位为微秒。最后两列统计按原顺序配对的 12 次中新版更快的次数。

| 输入 | 类型 | raw P50 | Triton P50 | Triton P95 | P50 更快 | P95 更快 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| decode | FP32 | 39.94 | 55.51 → 53.88 | 57.55 → 55.57 | 12 | 12 |
| long_k | FP16 | 43.27 | 71.23 → 67.24 | 73.47 → 68.99 | 12 | 12 |
| small | FP16 | 34.47 | 53.75 → 53.78 | 55.22 → 55.47 | 5 | 5 |
| small | BF16 | 34.61 | 53.88 → 54.22 | 55.50 → 55.80 | 2 | 3 |
| tail | FP16 | 34.39 | 53.48 → 53.69 | 55.19 → 55.57 | 4 | 4 |
| small_tail | FP16 | 34.76 | 53.41 → 53.56 | 54.91 → 55.28 | 4 | 3 |
| decode_tail | FP32 | 40.61 | 56.10 → 55.24 | 57.88 → 56.88 | 12 | 11 |

两项指定回退在这组试验中均改善。小矩阵在公开接口上未表现出稳定加速。单看固定输出的结果会高估分块对这类请求的影响。

## 五方端到端对照

[测量入口](../../benchmarks/llm_tuning.py) 保留第四轮的 11 个 GEMM 形状，增加 decode_tail、small_tail、row_edge、short_panel、panel_tail。每个形状使用 FP16、BF16、FP32 三种输入。每个版本独立启动进程，输入按相同种子从 CPU 生成。默认用连续 K×N 权重，另测 FP32 预排布 N×K 转置视图。时间含公开接口检查、分配、启动、计算与每次结束后的同步，排除 JIT、生成样本、精度检查和预排布实验。

主实验顺序为旧、新、新、旧，反序复测为新、旧、旧、新。每个进程每项预热 50 次、测量 300 次。每组的 P50 与 P95 分别对同版本两轮取算术平均。差距为同轮实现耗时减 raw 耗时，缩小量为旧差距减新差距。加速比为旧耗时除以新耗时。新增 `p50_faster_both` 与 `p95_faster_both` 按两版各自的第 1、2 次运行分别配对，两次均严格更快才记为真。量化每项之前先在[汇总脚本](../../benchmarks/tuning_report.py)核对输入摘要、硬件、版本、测量参数、分块和布局。

### 主实验

每列单独取该后端 48 项的中位数。耗时单位为微秒，箭头从旧版指向新版。最后两列为项数。raw 和 torch-npu 代码未改动，用于观察测量波动。

| 实现 | P50 | 多于 raw 的时间 | 耗时 / raw | 加速比 | P50 降低 | 差距缩小 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw PyTorch | 37.8 → 37.9 | 0.0 → 0.0 | 1.00 → 1.00 | 1.001× | 25 | 0 |
| torch-npu | 60.3 → 60.8 | 21.4 → 21.7 | 1.51 → 1.54 | 0.993× | 17 | 19 |
| Triton-Ascend | 58.9 → 60.2 | 22.5 → 23.4 | 1.64 → 1.61 | 0.993× | 20 | 18 |
| TileLang-Ascend | 56.8 → 56.7 | 17.7 → 18.6 | 1.55 → 1.53 | 1.011× | 28 | 29 |
| Ascend C | 55.8 → 57.0 | 19.7 → 20.0 | 1.55 → 1.51 | 0.991× | 13 | 18 |

### 反序复测

| 实现 | P50 | 多于 raw 的时间 | 耗时 / raw | 加速比 | P50 降低 | 差距缩小 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw PyTorch | 38.2 → 38.7 | 0.0 → 0.0 | 1.00 → 1.00 | 0.990× | 14 | 0 |
| torch-npu | 61.4 → 60.0 | 22.6 → 20.9 | 1.53 → 1.54 | 1.010× | 33 | 39 |
| Triton-Ascend | 60.4 → 58.2 | 24.2 → 21.6 | 1.67 → 1.54 | 1.037× | 44 | 44 |
| TileLang-Ascend | 57.0 → 56.4 | 18.0 → 17.5 | 1.53 → 1.48 | 1.023× | 42 | 43 |
| Ascend C | 56.8 → 56.9 | 20.9 → 19.3 | 1.58 → 1.47 | 0.997× | 22 | 32 |

144 项自定义实现中，主实验有 61 项 P50 降低，65 项与 raw 的差距缩小。反序复测分别为 108 和 119 项。两种顺序下都更快的有 54 项，都变慢的有 29 项，都缩小差距的有 57 项。仍没有一项的 P50 低于同组 raw。

整体结果取决于形状分布。主实验的差距中位数从 21.43 升到 21.51，反序从 22.45 降到 20.47。若每种形状、类型和自定义后端各调用一次，对 144 项等权取算术平均，差距在主实验从 22.70 降到 21.40，在反序从 23.14 降到 20.06。大矩阵节省的绝对时间较多，平均值与中位数的方向可能不同。不能把等权平均当作具体模型的吞吐量变化。

### 重点形状的 P50 和 P95

| 实现 | 形状 | 类型 | 主实验 P50 | 主实验 P95 | 反序 P50 | 反序 P95 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Triton-Ascend | decode | FP32 | 54.59 → 54.41 | 56.60 → 58.52 | 54.89 → 58.00 | 58.48 → 61.88 |
| Triton-Ascend | decode_tail | FP32 | 57.85 → 58.16 | 60.15 → 59.98 | 59.37 → 54.17 | 61.47 → 55.66 |
| Triton-Ascend | long_k | FP16 | 70.55 → 67.03 | 73.53 → 68.68 | 70.55 → 66.40 | 72.17 → 68.15 |
| TileLang-Ascend | long_k | FP32 | 113.52 → 107.41 | 115.28 → 109.01 | 112.98 → 106.79 | 118.60 → 108.69 |
| TileLang-Ascend | deep_k | FP32 | 120.30 → 109.58 | 123.72 → 112.00 | 115.42 → 107.01 | 117.86 → 108.92 |
| TileLang-Ascend | decode_long_k | FP32 | 62.88 → 59.84 | 64.51 → 61.15 | 62.34 → 58.86 | 63.64 → 60.22 |
| TileLang-Ascend | panel_tail | FP32 | 111.32 → 101.48 | 113.67 → 104.14 | 112.92 → 98.51 | 116.18 → 100.92 |
| Triton-Ascend | panel_tail | FP16 | 81.39 → 69.63 | 84.11 → 72.10 | 82.11 → 70.27 | 84.35 → 73.03 |
| Ascend C | unaligned_k | FP16 | 66.26 → 57.93 | 67.93 → 59.76 | 65.00 → 57.00 | 67.07 → 59.40 |

- Triton FP16 long_k 的 P95 在两个顺序的四对运行中均降低。与 raw 的 P95 差距分别从 28.92 降到 24.35、从 28.08 降到 23.37 微秒。
- Triton FP32 decode 的 P50 主实验略降，反序升高。反序新版两次分别为 54.47 和 61.53 微秒。同期 torch-npu 从 59.09 到 63.60、TileLang 从 48.67 到 54.20、Ascend C 从 52.54 到 60.93。多后端同时变化，无法把慢轮次单独归因于 Triton。未剔除这次测量。当前证据支持同进程收益，跨进程回退风险仍在。
- TileLang FP32 long_k 的 P50 与 raw 差距从 55.22 降到 49.00，反序从 54.23 降到 47.92 微秒。两个顺序下，TileLang 和 Ascend C 的 16 项 FP32 预排布实验均未发现新版 NK 调用比 KN 更快，额外复制没有回本证据。

### 按形状检查稳定性

每行汇总三种自定义实现和三种类型共 9 项。加速比取中位数。最后三列只统计两个顺序均改善的项数。

| 形状 | 主实验加速比 | 反序加速比 | P50 降低 | P95 降低 | 差距缩小 |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode | 0.989× | 0.953× | 0 | 0 | 1 |
| small | 0.991× | 1.011× | 0 | 0 | 4 |
| tail | 0.996× | 0.994× | 2 | 2 | 2 |
| prefill | 1.003× | 1.096× | 6 | 5 | 4 |
| projection | 0.990× | 1.005× | 1 | 1 | 2 |
| long_k | 1.003× | 0.999× | 3 | 3 | 5 |
| micro | 0.995× | 1.005× | 0 | 0 | 4 |
| decode_long_k | 0.999× | 1.003× | 4 | 3 | 1 |
| unaligned_k | 1.186× | 1.167× | 9 | 9 | 9 |
| deep_k | 1.032× | 1.038× | 8 | 8 | 5 |
| multi_wave | 1.023× | 1.041× | 5 | 5 | 4 |
| decode_tail | 0.960× | 1.079× | 1 | 2 | 1 |
| small_tail | 0.977× | 1.023× | 0 | 1 | 0 |
| row_edge | 0.932× | 1.002× | 0 | 0 | 0 |
| short_panel | 1.050× | 1.069× | 7 | 7 | 7 |
| panel_tail | 1.076× | 1.070× | 8 | 6 | 8 |

unaligned_k、short_panel、panel_tail 的 27 项中有 24 项的 P50 在两个顺序均下降。两组加速比中位数分别为 1.102×、1.119×。micro、small、tail、small_tail 和 row_edge 的 45 项中，仅 2 项在两个顺序均更快，14 项均变慢，加速比中位数分别为 0.987×、1.006×。下一步应分别量化小矩阵的设备执行、主机分配和同步成本，再评估是否需要面向多次调用的接口。

### FP32 五方主实验

每个输入按 M×K×N 列出，数值为 P50 微秒。

| 形状 | M×K×N | raw PyTorch | torch-npu | Triton | TileLang | Ascend C |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| decode | 1×1024×2048 | 38.0 → 38.4 | 56.8 → 58.1 | 54.6 → 54.4 | 50.6 → 50.0 | 52.4 → 53.2 |
| small | 8×256×512 | 32.1 → 32.1 | 54.8 → 55.1 | 53.5 → 54.2 | 48.4 → 48.6 | 52.6 → 53.3 |
| tail | 17×67×67 | 32.3 → 32.3 | 55.1 → 54.9 | 53.5 → 54.0 | 48.7 → 48.1 | 52.7 → 53.0 |
| prefill | 256×512×512 | 35.8 → 36.5 | 56.1 → 55.6 | 55.5 → 55.4 | 50.0 → 49.3 | 53.0 → 53.5 |
| projection | 512×1024×2048 | 58.1 → 58.6 | 77.5 → 78.0 | 87.2 → 87.9 | 97.4 → 93.5 | 71.5 → 72.6 |
| long_k | 512×2048×1024 | 58.3 → 58.4 | 77.4 → 77.9 | 97.4 → 98.4 | 113.5 → 107.4 | 81.3 → 81.4 |
| micro | 16×128×64 | 30.9 → 31.3 | 54.9 → 55.2 | 53.7 → 53.9 | 48.3 → 48.5 | 52.4 → 53.1 |
| decode_long_k | 8×4096×512 | 40.3 → 39.9 | 60.1 → 59.5 | 61.5 → 61.3 | 62.9 → 59.8 | 52.9 → 53.4 |
| unaligned_k | 129×2051×257 | 54.6 → 53.3 | 77.3 → 73.2 | 84.9 → 77.1 | 99.0 → 77.1 | 76.9 → 64.8 |
| deep_k | 384×4096×1024 | 72.1 → 71.5 | 96.6 → 93.0 | 102.0 → 100.0 | 120.3 → 109.6 | 85.9 → 83.3 |
| multi_wave | 768×2048×1024 | 69.9 → 70.9 | 88.8 → 92.5 | 97.7 → 100.7 | 114.8 → 110.9 | 81.0 → 84.4 |
| decode_tail | 1×1025×513 | 41.1 → 40.3 | 63.5 → 62.0 | 57.8 → 58.2 | 55.1 → 53.5 | 55.9 → 56.6 |
| small_tail | 15×255×127 | 33.8 → 33.2 | 60.5 → 60.9 | 57.2 → 59.1 | 51.5 → 51.9 | 55.9 → 56.7 |
| row_edge | 33×129×65 | 33.6 → 34.3 | 54.6 → 60.8 | 53.7 → 58.7 | 48.7 → 52.2 | 52.7 → 57.2 |
| short_panel | 128×2047×256 | 46.7 → 47.0 | 66.0 → 68.8 | 68.0 → 66.0 | 85.4 → 66.3 | 65.1 → 57.4 |
| panel_tail | 384×2051×1024 | 59.3 → 61.1 | 78.5 → 85.8 | 94.7 → 85.9 | 111.3 → 101.5 | 85.8 → 91.0 |

### 精度

主实验中各列为相对 CPU FP64 的最大相对 L2 误差，最后一列直接对照旧版自定义算子。raw 和 torch-npu 作为未修改的对照组只记录 CPU 误差。两种顺序的 144 项自定义实现与旧版输出的相对 L2 及最大绝对差均为 0，所有记录的峰值额外显存不变。

| 实现 | FP16 | BF16 | FP32 | 对旧版最大相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| raw PyTorch | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.725e-07 → 5.725e-07 | — |
| torch-npu | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.725e-07 → 5.725e-07 | — |
| Triton-Ascend | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.714e-07 → 5.714e-07 | 0 |
| TileLang-Ascend | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.714e-07 → 5.714e-07 | 0 |
| Ascend C | 0.00021 → 0.00021 | 0.00169 → 0.00169 | 5.714e-07 → 5.714e-07 | 0 |

### 同进程五方交替复测

[交替测量入口](../../benchmarks/gemm_interleaved.py)将可信归档中的包改用独立模块名载入。两版使用相同输入地址和相同设备流，逐个后端交替执行 8 对，每对交换先后顺序。每次预热 50 次、测量 300 次，先校验两版相对 CPU FP64 的误差。每组取 8 轮 P50、P95 的中位数。配对更快次数以原始未舍入的分位数作严格比较。与独立进程的结果分开报告。

交替测量的 240 项记录提供各轮分位数、输入摘要、精度和胜出次数。交替顺序有助于减少进程间差异，仍可能受相邻调用的缓存状态和主机负载影响。

| 实现 | 形状 | 类型 | P50 | P95 | P50 更快 | P95 更快 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Triton | decode | FP32 | 62.08 → 59.57 | 64.35 → 61.67 | 8 | 8 |
| Triton | decode_tail | FP32 | 61.72 → 60.67 | 63.53 → 62.48 | 8 | 8 |
| Triton | long_k | FP16 | 81.84 → 77.65 | 84.51 → 80.58 | 8 | 8 |
| TileLang | long_k | FP32 | 118.64 → 112.36 | 121.08 → 114.85 | 8 | 8 |
| TileLang | deep_k | FP32 | 126.17 → 117.57 | 130.01 → 121.12 | 8 | 8 |
| TileLang | panel_tail | FP32 | 115.97 → 100.80 | 118.93 → 103.13 | 8 | 8 |
| Triton | panel_tail | FP16 | 84.42 → 72.16 | 86.24 → 74.10 | 8 | 8 |
| Triton | small | FP16 | 54.79 → 53.98 | 56.35 → 55.53 | 8 | 7 |
| TileLang | small | BF16 | 48.80 → 52.24 | 52.84 → 53.61 | 0 | 3 |
| Ascend C | tail | FP32 | 52.40 → 52.44 | 53.30 → 53.43 | 3 | 1 |

- 144 项自定义实现中，97 项 P50 中位数降低，98 项 P95 中位数降低。107 项 P50 与 raw 的差距缩小，平均差距从 21.26 降至 18.87 微秒。Triton、TileLang、Ascend C 的平均差距分别从 24.34 降至 22.05、23.55 降至 20.19、15.90 降至 14.38。没有一项比同组 raw 快。
- 三个非对齐长 K 形状中，26/27 项在全部 8 对中 P50 均降低，例外是 Ascend C 的 FP32 panel_tail。27 项的 P50 加速比中位数为 1.149×，平均差距从 30.36 降至 20.84 微秒。五个小矩阵形状中，24/45 项的 P50 中位数降低，平均差距从 17.73 降到 17.53 微秒。对照组 raw、torch-npu 的 P50 加速比中位数分别为 0.9993× 和 0.9995×。
- 分位数之差与配对差的中位数不等价。TileLang 的 BF16 small 在两轮之间从约 49 微秒切换至约 55 微秒，旧版 3 轮、新版 4 轮处在较慢区间。两版 P50 中位数相差 3.44 微秒，逐对计算新版减旧版后取中位数为 +0.28 微秒。8 对均为正，仍需关注该回退。对应地，Triton FP32 decode 的 P50 配对差中位数为 −2.45，FP16 long_k 的 P95 为 −4.01 微秒。


## 复现

使用 AArch64、Ascend910_9392，镜像 ID 前缀 `3517e0942670`。CANN 9.1.0，Python 3.12.13，torch 2.14.0+cpu，torch-npu 2.14.0，triton-ascend 3.2.1，实际导入 Triton 3.2.0，TileLang 0.1.4+ubuntu.24.3.cann910，毕昇 15.0.5，目标 dav-2201。镜像里 Triton 的 pip 元数据为 3.5.0，实测及启动特化以导入版本为准。TileLang 采用[离线安装流程](tilelang_ascend.md#离线环境)。可选 ms-service-profiler 有缺失和不匹配的依赖，本次测量不使用它。

新版内核对应 `c4dc155`、`55234e1`，专项测试为 `dcf21a3`、`2e38e4c`。独立进程使用 `64484f6` 的测量脚本，交替测量为 `90877ea`。按 [AGENTS.md](../../AGENTS.md) 及最新共享规则排队申请和核验资源。完成全部验证后核实无残留，按原通道主动释放。在本轮仓库根目录准备旧版。

```bash
mkdir -p reports
out=$(mktemp -d "$PWD/reports/round5.XXXXXXXX")
mkdir "$out/before"
git archive 7d609df989670a75798f0f37fa01e53e8599f695 | tar -x -C "$out/before"
cp benchmarks/llm_tuning.py "$out/before/benchmarks/"
printf '%s\n' "$out"
```

获得启动许可后，通过 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 进入容器，切换至同一仓库根目录，把 `out` 设为上一步打印的绝对路径。下列命令按一组作业顺序运行。若分两次启动或重试，须在每次启动前重新核验和申请许可。

```bash
set -eu
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
export TILELANG_CACHE_DIR=/tmp/tilelang-cache MPLCONFIGDIR=/tmp/mpl-tilelang
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0
args=(--round-five --warmup 50 --iterations 300 --seed 2026)
for run in old1 new1 new2 old2 new3 old3 old4 new4; do
    if [[ $run == old* ]]; then
        (cd "$out/before" && taskset -c 16-23 python-tl -m benchmarks.llm_tuning "${args[@]}" --output "$out/$run.jsonl")
    else
        taskset -c 16-23 python-tl -m benchmarks.llm_tuning "${args[@]}" --reference "$out/old1.jsonl" --output "$out/$run.jsonl"
    fi
done
```

宿主机执行以下命令汇总。保留第一轮旧版 JSONL 及旁边的张量文件，供后续所有新版输出做同一参考的直接比对。两组 CSV 单独汇总，分别检查四轮输入签名、环境、形状、步幅、内核记录和计时参数。

```bash
python3 -B -m benchmarks.tuning_report --before "$out/old1.jsonl" "$out/old2.jsonl" \
    --after "$out/new1.jsonl" "$out/new2.jsonl" --output "$out/results.csv"
python3 -B -m benchmarks.tuning_report --before "$out/old3.jsonl" "$out/old4.jsonl" \
    --after "$out/new3.jsonl" "$out/new4.jsonl" --output "$out/reverse.csv"
```



若要复现交替测量，在宿主机将上文归档的包复制到单独目录，仅替换包内的绝对导入前缀。保留原始归档用于独立进程对照。

```bash
cp -R "$out/before/ascendkernel" "$out/baseline_kernel"
find "$out/baseline_kernel" -name '*.py' -type f -exec sed -i -E 's/^([[:space:]]*(from|import) )ascendkernel\./\1baseline_kernel./' {} +
```

在相同的已授权容器环境中运行，保持 `out`、编译器和线程环境与主实验一致。

```bash
PYTHONPATH="$out:$PWD" taskset -c 16-23 python-tl -m benchmarks.gemm_interleaved \
    --baseline-package baseline_kernel --output "$out/interleaved.csv"
```

如需复测同进程的 Triton 对照，在上述准备步骤后、同一容器环境和启动授权内执行。归档目录必须来自可信的基线提交。每行输出形状和类型、旧版与新版 Triton 及 raw 的 P50/P95、两种分位数的胜出次数。

```bash
taskset -c 16-23 python-tl - "$out" <<'PY'
import importlib.util
import sys
from functools import partial
from pathlib import Path
from statistics import median

import torch

from ascendkernel.triton.matmul import gemm
from validation.benchmark import measure_latency

source = Path(sys.argv[1]) / "before/ascendkernel/triton/matmul.py"
spec = importlib.util.spec_from_file_location("previous_matmul", source)
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)
torch.manual_seed(2026)
torch.npu.set_device(0)
cases = [
    (1, 1024, 2048, torch.float32),
    (512, 2048, 1024, torch.float16),
    (8, 256, 512, torch.float16),
    (8, 256, 512, torch.bfloat16),
    (17, 67, 67, torch.float16),
    (15, 255, 127, torch.float16),
    (1, 1025, 513, torch.float32),
]
with torch.no_grad():
    for m, k, n, dtype in cases:
        a, b = torch.randn(m, k, dtype=dtype), torch.randn(k, n, dtype=dtype)
        reference = a.double() @ b.double()
        x, w = a.to("npu"), b.to("npu")
        operations = {"A": old.gemm, "B": gemm, "R": torch.mm}
        samples = {key: [] for key in operations}
        for key in "RABRBARBARAB" * 3:
            call = partial(operations[key], x, w)
            result = call()
            torch.npu.synchronize()
            error = (result.cpu().double() - reference).norm() / reference.norm()
            assert error < max(2e-5, torch.finfo(dtype).eps)
            t = measure_latency(call, "npu", 50, 500)
            samples[key].append((t.p50_microseconds, t.p95_microseconds))
        print(m, k, n, dtype, *[list(map(median, zip(*s))) for s in samples.values()],
              *[sum(o[p] > v[p] for o, v in zip(samples["A"], samples["B"])) for p in (0, 1)])
PY
```

## 正确性验证

[专项测试](../../tests/test_llm_tuning.py)用 CPU FP64 独立计算结果，覆盖三种浮点类型、32 行分块两侧、跨面板的 2047 和 2051、长 K、偏移基址、非默认流、KN 和 NK 视图及权重更新。K 取 255、256、257、383、384、385、513 时，构造只有最后一项参与乘积的输入，然后原地清零最后一列再计算，检查两次结果和首次输出是否保持独立。[报告测试](../../tests/test_triton_report.py)覆盖均值加速但有一轮变慢、raw 自身波动、缺失基线和预排布成本。

单卡首轮回归的导出测试仍断言旧分块 64×64×32。更新为 32×32×128 后，补查 CSV 中的分块，并通过 18 项专项测试。容器内 `ruff check .` 和 `ruff format --check .` 均通过。全仓 `python-tl -m pytest -p no:cacheprovider -q --tb=short` 复跑 1117 项通过，39 项需 torchrun。227 条警告来自多线程 fork、CANN 代码的转义序列和已弃用的线程接口。全仓回归使用共享仓库已有的 `configs/tolerances/*.json` 本地文件。

双卡以 `python-tl -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 -m pytest` 分七组启动。每个 Rank 通过 24 项 [torch-npu](../../tests/test_torch_npu_distributed.py)、8 项 [raw PyTorch](../../tests/test_raw_distributed.py)、1 项[基础通信](../../tests/test_distributed_communication.py)及 6 项[专家并行](../../tests/test_distributed_expert_parallel.py)，合计 39 项。双卡只验证正确性。宿主机复核测试进程和 8 张卡，临时容器退出码为 0，队列主动释放后查得 `released`。
