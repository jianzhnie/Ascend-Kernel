# 阶段 4 · TileLang-Ascend 四方对比

本文记录该阶段的实现和数据。GEMM、RMSNorm 和 SwiGLU 的后续改动见[推理优化和同机复测](llm_tuning.md)。

[算子清单](llm_operator_inventory.md) 中，本阶段覆盖[阶段 2](torch_npu.md) 和[阶段 3](triton_ascend.md) 可共同测量的 76 个场景。四条路径在同一轮运行中使用相同的输入。72 个单卡场景产生 381 条记录，4 个双卡场景产生 16 组用例、32 条分 Rank 记录。合计 397 组用例、413 条结果。按算子、方向、形状档、输入形状、dtype、原生接口、单卡或双卡、进程数和 Rank 与阶段 3 逐项核对，无缺失或重复。

[注册表](../../validation/tilelang_ascend.py) 给出全部场景的实现。例如 `gqa`、`prompt` 和 `inference` 共享注意力，`cache_write` 和 `mla_cache` 共享散写。本次实测捕获 14 个不同的 TileLang 内核名。场景数包括别名和组合执行。清单中没有四方配对的 raw 原语、模拟格式、独立 Split-KV 合并、Ring Attention、MegaMoE 和策略损失等仍见[阶段 1B](raw_torch_extended.md)。当前设备缺少原生 Sinkhorn 内核。61 项融合目标中还有多项仅有数学参考或组合实现。

## 速度

速度比为各对照路径的 P50 除以 TileLang P50，大于 1 表示 TileLang 更快。每条记录等权，逐列取中位数。单卡有 13 条快于 raw、5 条快于 torch-npu、12 条快于 Triton。双卡全部记录都慢于三条对照路径。没有一条记录同时快于其余三方。该统计受测试形状和别名数量影响，无法外推整网加速比。

| 范围 | 记录数 | 对 raw | 对 torch-npu | 对 Triton |
| --- | ---: | ---: | ---: | ---: |
| 单卡标准 FP16 | 71 | 0.474 | 0.329 | 0.530 |
| 单卡标准 BF16 | 72 | 0.461 | 0.327 | 0.541 |
| 单卡标准 FP32 | 49 | 0.398 | 0.348 | 0.657 |
| 单卡边界，全部精度 | 189 | 0.415 | 0.297 | 0.522 |
| 单卡合计 | 381 | 0.421 | 0.314 | 0.544 |
| 双卡标准 FP16 / BF16 | 16 | 0.525 | 0.509 | 0.861 |
| 双卡边界 FP16 / BF16 | 16 | 0.500 | 0.495 | 0.798 |
| 双卡合计 | 32 | 0.525 | 0.500 | 0.849 |

以下为标准形状 BF16、Rank 0 的端到端 P50，单位为微秒。

| 场景 | raw | torch-npu | Triton | TileLang |
| --- | ---: | ---: | ---: | ---: |
| gemm | 36.73 | 59.07 | 132.39 | 176.32 |
| bmm | 37.66 | 70.87 | 122.25 | 148.77 |
| rms_norm | 173.16 | 70.36 | 141.43 | 209.53 |
| swiglu | 117.11 | 100.29 | 111.55 | 249.11 |
| scaled_masked_softmax | 226.59 | 203.89 | 129.83 | 309.39 |
| gqa | 438.91 | 159.31 | 179.57 | 905.55 |
| attention_backward | 615.46 | 171.93 | 662.23 | 2266.41 |
| paged_decode | 853.81 | 230.17 | 162.35 | 1149.81 |
| sparse_attention | 1190.79 | 165.76 | 160.78 | 1392.23 |
| mla_prolog | 1139.39 | 416.45 | 1496.14 | 2752.74 |
| grouped_topk | 463.02 | 144.22 | 115.16 | 580.71 |
| moe_ffn | 492.20 | 623.98 | 974.78 | 4971.21 |
| adamw | 303.14 | 232.11 | 205.51 | 304.84 |
| w8a8 | 159.92 | 83.78 | 118.85 | 226.13 |
| w8a16 | 134.65 | 90.49 | 312.70 | 248.40 |
| rms_norm_quant | 496.29 | 153.29 | 120.66 | 740.15 |
| gemm_all_reduce，双卡 | 172.91 | 242.63 | 321.40 | 361.68 |
| expert_parallel，双卡 | 835.44 | 382.48 | 1056.04 | 1241.51 |

标准 BF16 的 W8A16 相对 Triton 达到 1.26 倍，torch-npu 在该组最快。Top-K / Top-P 的 6 条记录相对 raw 都有改善。接近 1 的速度比需要重复运行并结合 P95、P99 判断。优先优化的路径包括逐专家循环和同步、分页与稀疏 KV 的中间张量、量化的多次逐元素调度。各步骤的贡献还需要设备侧分析才能量化。

## 精度

全部记录通过[独立参考检查](../../validation/raw_torch.py)。通常用 CPU FP64 计算参考值，按算子约定保留中间舍入。逐个输出检查 shape、dtype、设备、非有限值位置，检查输入未被修改。索引、整数码和要求精确的搬运结果逐值一致，浮点相对 L2 限值为 `max(torch.finfo(输出类型).eps, 2e-5)`。随后计算四条路径间的两两误差。以下按输入档列出逐输出和逐记录的最大相对 L2，各列最大值可来自不同场景。

| 输入档 | raw 对 CPU | torch-npu 对 CPU | Triton 对 CPU | TileLang 对 CPU | TileLang 对 raw | TileLang 对 torch-npu | TileLang 对 Triton |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 3.1273e-4 | 5.6349e-4 | 5.3161e-4 | 3.1273e-4 | 1.3193e-5 | 6.6014e-4 | 6.6014e-4 |
| BF16 | 2.4609e-3 | 4.3192e-3 | 4.1118e-3 | 2.4609e-3 | 3.6356e-4 | 4.6763e-3 | 4.4295e-3 |
| FP32 | 2.0376e-7 | 2.0376e-7 | 2.0376e-7 | 2.0376e-7 | 1.4247e-7 | 1.5239e-7 | 1.4247e-7 |

TileLang 对 CPU 的最大相对 L2 出现在边界 BF16 的 `gemm_reduce_scatter`。对 torch-npu 的最大差异在边界 BF16 的 `expert_parallel`，对 Triton 的最大差异在边界 BF16 的 `moe_ffn`。不同实现对中间投影、激活和通信结果的舍入位置可能不同。

## 实现与适用范围

[TileLang 定义](../../ascendkernel/tilelang/kernels.py) 使用 Ascend 的 Cube、向量指令和片上缓冲区。通用浮点入口接受同一块 NPU 的非空 FP16、BF16 或 FP32 张量。具体场景的 dtype、形状和适用范围见[配对条件](../../validation/torch_npu.py)及结果表。输出保留接口约定的精度，残差、缓存和优化器状态返回新结果，输入保持不变。

| 清单范围 | 入口 | 执行路径与限制 |
| --- | --- | --- |
| §3、B 组投影 | [matmul](../../ascendkernel/tilelang/matmul.py) | GEMM、GEMV、BMM 和反向共用 64×64×32 Cube 分块，浮点输入用 FP32 累加。支持跨步矩阵，计入连续化、补零、裁剪和转置开销。FP32 与 INT8 采用转置右矩阵。分组乘先读取行数，再逐组调用，跳过空组。多投影先拼权重再拆输出 |
| §4–6、A 组归一化与损失 | [normalization](../../ascendkernel/tilelang/normalization.py) | 将单行 FP32 RMSNorm 扩展至多行、跨步、尾块和梯度。每个向量单元处理 8×512 或 2×2048 的 FP32 块。宽度超过 2048 时由 TileLang 计算分块统计量，PyTorch 合并。LayerNorm 先去均值。交叉熵和目标 LogProb 复用行求和，线性投影会物化 logits |
| §5、A 组门控、B11、E 组更新 | [vector](../../ascendkernel/tilelang/vector.py) | SiLU、Sigmoid、近似 GELU、SwiGLU 和 AdamW 按 2048 元素分块。门控顺序为值、门。GeGLU 通过 PyTorch erf 与 TileLang 加权组合。AdamW 在一次内核调用中写入新参数和两个 FP32 矩。转置 32×32，索引搬运按 32 个元素分块。散写要求有效且唯一的目标位置 |
| A05、A06、A12 和量化投影 | [quantization](../../ascendkernel/tilelang/quantization.py) | 动态量化以 TileLang 归约绝对最大值，PyTorch 实现半步取偶，零行比例为 1。量化转置同步转置比例。W8A8 在 Cube 用 INT32 累加，FP32 缩放。W4A16 复用低半字节优先的有符号 INT4 解包，和 W8A16 一样先物化 FP32 权重再投影 |
| A07–A09、C 组注意力 | [attention](../../ascendkernel/tilelang/attention.py) | BSHD 布局，FP32 BMM、Softmax、BMM，显式保存分数矩阵，最多 2048 个键。因果掩码右对齐，布尔 True 表示保留，全遮蔽行的输出和梯度为零。反向包含重算。分页单 token 解码与稀疏注意力先由 PyTorch 收集 KV。RoPE 用前后半维旋转。MLA Prolog 限单批 BF16，含投影、归一化、旋转和缓存写入 |
| D 组路由、E 组采样 | [routing](../../ascendkernel/tilelang/routing.py) | Top-2 同分优先较小编号。分组模式为 8 个专家分 4 组，取 2 组，偏置仅影响排序。每次计数最多 2048 个有效路由 ID。TileLang 执行概率、计数归约、重排、加权合并和专家投影。稳定排序、前缀和及 Top-P 截断使用 PyTorch |
| §13 跨卡 | [共享通信](../../ascendkernel/distributed/llm.py) | 复用 HCCL 集合通信，分别接入 Triton 和 TileLang 的矩阵乘与门控。每 Rank 一个专家，含两次交换和容量填充。无通信重叠假设。原生 GEMM-AllReduce 沿用阶段 2 的 ReduceScatter 加 AllGather 路径 |

矩阵乘、归一化、激活和稠密注意力等可微入口另测梯度。缓存搬运、旋转、路由、量化、优化器和通信组合仅验证前向或显式更新。注意力采用显式分数矩阵，长序列显存占用会随查询长度和键长度的乘积增加。

## 计时与编译

[运行时](../../ascendkernel/tilelang/runtime.py) 在独立的 Python 子进程加载 TileLang，避免其 TVM 注册表和 CANN TBE 在同一进程内冲突。使用 `ascendc` 目标，开启自动同步、Cube 与向量组合和内存规划。每种特化首次加载时将编译后的动态库及符号维度映射交给主进程。后续从进程缓存取出调用入口，在当前 NPU 流提交。子进程只编译，自定义 Python 入口需要保存成文件并使用 `if __name__ == "__main__"` 保护启动代码。未安装 TileLang 时仍可导入包和运行其他后端。

[测量入口](../../benchmarks/torch_npu.py) 先做独立精度检查并捕获两种编译后端的实际调用。任何一方缺少内核记录都会报错。捕获的名称和分块只描述自定义内核，组合中的 ATen、CANN 和 HCCL 调用仍计入端到端延迟。测量期间关闭调用记录，顺序为 raw、原生、Triton、TileLang。随机种子 2026，eager 模式，2 个 CPU 线程，预热 10 次、测量 50 次。计时前与每次停止计时前同步设备，双卡在各路径开始前执行 barrier。造数、编译和检查不计入延迟。

[汇总器](../../benchmarks/triton_report.py) 保留分 Rank 结果并核验版本、采样设置、Rank 完整性、内核记录、精度字段和速度比。CSV 中 `tilelang_jit_ms` 按调用顺序列出各特化首次执行 `tilelang.compile` 的耗时，可能包含磁盘缓存命中。重复调用同一特化会重复展示同一数值，不能求和或用作冷启动总时间。各后端的 `peak_bytes` 为预热与测量期间相对起点的 PyTorch 分配器峰值增量，未包含分配器外内存。每秒调用数按 10⁶ / P50 微秒换算。双卡不能把两个 Rank 的速率相加。JSONL 另含每个输入的步幅、设备、类型和各输出的余弦、绝对误差分位数等信息。

以标准 BF16 为例，GQA 的 TileLang 分配器峰值增量为 6,574,592 字节，Triton 为 792,064 字节。稀疏注意力分别为 62,075,904 和 66,048 字节。这两项适合优先验证分块读取和在线归约能节省多少临时空间。

## 离线环境

实测为 AArch64、Ascend910_9392、镜像 `hyper-parallel-npu:cann9.1.0-torch214`（ID 前缀 `3517e0942670`）、CANN 9.1.0、Python 3.12.13、torch 2.14.0+cpu、torch_npu 2.14.0、triton-ascend 3.2.1 和 Triton 3.2.0。使用 [TileLang-Ascend 官方发布页](https://github.com/tile-ai/tilelang-ascend/releases/tag/TileLang-ascend-v0.1.2.000-release) 的 CPython 3.12、AArch64、CANN 9.1 wheel，包版本 `0.1.4+ubuntu.24.3.cann910`，模块构建版本 `0.1.4+d182ae8fea4cdf809ecd2e37187a0b2489f1e30b`。安装通用 GPU 版 TileLang 无法提供此处使用的 Ascend 指令。

本轮由宿主机准备离线文件，保存在 `/home/jianzhnie/llmtuner/wheels/tilelang-ascend`。镜像的 glibc 2.35 无法直接加载该 wheel。仅在本次临时容器中解包 Ubuntu arm64 的 libc6 2.39，并为单独复制的 Python 可执行文件设置加载器和库搜索路径。系统 glibc、原 Python 可执行文件和基础镜像均保持原样。已具备兼容环境时可直接使用相应的 Python 解释器。

按 [AGENTS.md](../../AGENTS.md) 与共享规则排队、核验宿主机和容器、取得当次启动许可。以下准备步骤仅适用于上述镜像的新临时容器，使用 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 执行。容器内安装禁用索引。此处为防止覆盖，已存在同名解释器时停止创建。

```bash
set -e
cd /home/jianzhnie/llmtuner/wheels/tilelang-ascend
sha256sum --check <<'SUMS'
6545d48550959eef4208c934d09c5a529ce720ff8a8bcd3e0f9e5a7687138922  tilelang-0.1.4+ubuntu.24.3.cann910-cp312-cp312-linux_aarch64.whl
04d7cb73e608b41713b63ef915577f7f5d75e95b1b33174e82e05687fdb6cfaf  libc6_2.39-0ubuntu8_arm64.deb
SUMS
base=$(readlink -f "$(command -v python)")
f="$(dirname "$base")/python-tl"
test ! -e "$f"
test ! -e /usr/local/bin/python-tl
python -m pip install --disable-pip-version-check --no-index --find-links=. tilelang-0.1.4+ubuntu.24.3.cann910-cp312-cp312-linux_aarch64.whl patchelf==0.17.2.4
runtime_dir=$(mktemp -d)
dpkg-deb -x libc6_2.39-0ubuntu8_arm64.deb "$runtime_dir"
private_lib="$runtime_dir/usr/lib/aarch64-linux-gnu"
cp "$base" "$f"
patchelf --set-interpreter "$private_lib/ld-linux-aarch64.so.1" --force-rpath --set-rpath "$private_lib" "$f"
ln -s "$f" /usr/local/bin/python-tl
python-tl -c 'import sys, platform; print(sys.executable, platform.libc_ver())'
```

## 复现与回归

以下为容器内命令。每次启动前按共享规则复核分配及许可。单卡和双卡分别执行，将 `profile` 设为 `standard` 和 `boundary` 各测一次。使用新的输出目录以免覆盖旧记录。分布式命令会自动按 Rank 生成两个文件。日志中已有的 profiler 可选依赖告警与本次测量无关，未运行该 profiler。

```bash
cd /home/jianzhnie/llmtuner/llm/Ascend-Kernel
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
export TILELANG_CACHE_DIR=/tmp/tilelang-cache MPLCONFIGDIR=/tmp/mpl-tilelang
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120
profile=standard
out=reports/tilelang-comparison
mkdir -p "$out"
ASCEND_RT_VISIBLE_DEVICES=0 python-tl -m benchmarks.torch_npu --tilelang --profile "$profile" --output "$out/local-$profile.jsonl"
ASCEND_RT_VISIBLE_DEVICES=0,1 python-tl -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 -m benchmarks.torch_npu --tilelang --suite distributed --profile "$profile" --output "$out/distributed-$profile.jsonl"
```

单项测量可追加 `--operator w8a16 --dtype bfloat16`。`--tilelang` 自动启用 Triton 对照。仅传 `--triton` 保留阶段 3 三方行为，两者都省略则保留阶段 2 双方行为。四方汇总只依赖 Python 标准库，在两个形状档都完成后执行。

```bash
python3 -B -m benchmarks.triton_report "$out"/local-{standard,boundary}.jsonl "$out"/distributed-{standard,boundary}-rank{0,1}.jsonl --output "$out/comparison.csv"
```

[单卡测试](../../tests/test_tilelang_llm.py) 覆盖四方配对、宽度 67、2049 和 4097 的尾块与跨步、BMM 和 GQA 梯度、全遮蔽行、空索引和零长度解码、INT8 非对齐内积、量化半步取偶、路由并列、输入保持、缺少真实内核调用时的拒绝和 CLI 导出。[双卡测试](../../tests/test_torch_npu_distributed.py) 对 4 个跨卡场景检查 FP16、BF16 和两种形状。[离线测试](../../tests/test_triton_report.py) 验证分 Rank 汇总、版本一致性、调用记录和速度比。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python-tl -m pytest -p no:cacheprovider -q --tb=short
ASCEND_RT_VISIBLE_DEVICES=0,1 python-tl -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 -m pytest -p no:cacheprovider -svx --tb=short tests/test_torch_npu_distributed.py
```

本轮全仓单进程测试通过 607 项，跳过 27 项需要 torchrun 的测试。随后核对独立双卡运行结果，每个 Rank 均通过 27 项，其中配对测试 12 项、raw 通信 8 项、基础通信 1 项及专家并行 6 项。可能重建 HCCL 组的回归用例分进程执行。
