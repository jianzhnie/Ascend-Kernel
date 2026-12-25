# 基准测试

从仓库根目录使用 `python -m benchmarks.<模块>`。每个命令可追加 `--help` 查看参数。测量结果、日志和张量保存在本地 `reports/`。

## 选择入口

| 目的 | 模块 | 说明 |
| --- | --- | --- |
| 检查单个基线用例 | [raw_torch](raw_torch.py) | CPU 或 NPU，支持标准形状、边界形状和分布式用例 |
| 在相同输入上比较后端 | [torch_npu](torch_npu.py) | 可选 `--triton`、`--tilelang`、`--ascendc`，分别对比三方、四方、五方 |
| 单独测量 Triton 内核 | [triton_kernels](triton_kernels.py) | 按内核选择测试 |
| 检查统一接口和单项算子 | [operators](operators/) | GEMM、路由、DSA、mHC、Mini MoE 等 |
| 测量跨卡通信 | [distributed](distributed/) | HCCL 对称内存、专家并行和通算重叠 |
| 比较不同版本 | [llm_tuning](llm_tuning.py) · [gemm_interleaved](gemm_interleaved.py) | 独立进程和交替顺序测量 |

## 从单项到五方

只安装了 PyTorch 时，可以用 CPU 检查基线。输出包括输入布局、精度和延迟分位数。

```bash
mkdir -p reports
python -m benchmarks.raw_torch --device cpu --profile boundary \
    --operator gemm --dtype float32 --output reports/raw_gemm.jsonl
```

下列命令需要按 [AGENTS.md](../AGENTS.md) 取得资源分配和启动许可。先核对[环境](../docs/guides/environment.md)和[五方对比步骤](../docs/operators/backends.md#运行五方对比)，选择已安装相应后端的 Python 解释器。

```bash
mkdir -p reports
export CC="$PWD/scripts/triton_cxx20_compiler.sh"
export TRITON_CACHE_DIR="$PWD/.triton-agent"
python -m benchmarks.torch_npu --ascendc --operator gemm \
    --dtype bfloat16 --output reports/five_way.jsonl
python -m benchmarks.triton_report reports/five_way.jsonl --output reports/five_way.csv
```

分布式用例须在分配的设备上单独运行。以下命令使用两个进程，每个 Rank 分别保存记录。

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.torch_npu \
    --suite distributed --output reports/hccl.jsonl
```

## 解读结果

- [triton_report](triton_report.py) 检查输入、后端和 Rank 是否匹配，再导出逐项对比。
- [tuning_report](tuning_report.py) 配对新旧版本。[gemm_process_report](gemm_process_report.py) 对比不同进程的波动。具体命令见[第六轮复现](../docs/tuning/reproduce.md)。
- [基准工具测试](../tests/benchmarks/) 覆盖计时顺序、精度判定和报告汇总。

## 验证逻辑

| 任务 | 代码 |
| --- | --- |
| 构造可重复的输入 | [样例生成](validation/raw_torch/examples.py) · [基线用例](validation/raw_torch/baseline.py) |
| 在相同输入上配对 | [torch-npu](validation/torch_npu/pairs.py) · [Triton](validation/triton.py) · [TileLang](validation/tilelang.py) · [Ascend C](validation/ascendc.py) |
| 比较误差和延迟 | [误差计算](validation/comparator.py) · [精度阈值](validation/tolerances.py) · [同步计时](validation/timing.py) |

## 旧命令迁移

常用的基线、五方对比和调优入口保持原名。单项与通信脚本按用途分组，旧脚本路径需更新。

| 旧模块 | 当前模块 |
| --- | --- |
| `benchmarks.<算子>_validation` | `benchmarks.operators.<算子>`，例如 [gemm](operators/gemm.py) |
| `benchmarks.tilekernels_validation` | [benchmarks.operators.moe_routing](operators/moe_routing.py) |
| `benchmarks.distributed_overlap` | [benchmarks.distributed.overlap](distributed/overlap.py) |
| `benchmarks.distributed_expert_parallel` | [benchmarks.distributed.expert_parallel](distributed/expert_parallel.py) |
| `benchmarks.hccl_symmetric_memory` | [benchmarks.distributed.hccl_symmetric_memory](distributed/hccl_symmetric_memory.py) |
