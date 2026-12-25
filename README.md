# Ascend-Kernel

在华为昇腾 NPU 上实现、验证和比较 LLM 算子。以 PyTorch 为基线，在相同输入上对照 torch-npu、Triton-Ascend、TileLang-Ascend 和 Ascend C 的精度与延迟。

[算子清单](docs/operators/inventory.md) · [接口与布局](docs/operators/api.md) · [运行基准](benchmarks/README.md) · [调优记录](docs/README.md#性能调优) · [开发指南](docs/contributing.md)

## 项目结构

```text
ascendkernel/              算子库
├── api/                   统一接口
├── core/                  输入契约、后端选择、通信与共享算子
├── raw_torch/             PyTorch 基线
├── torch_npu/             昇腾原生算子
├── triton/                Triton-Ascend
├── tilelang/              TileLang-Ascend
├── ascendc/               Ascend C
└── catlass/               CATLASS 示例
benchmarks/                性能测量与报告
├── operators/             单算子
├── distributed/           多卡通信
└── validation/            独立参考、精度检查与计时
tests/                     单元测试与集成测试
examples/                  调用示例
docs/                      接口、环境和调优记录
scripts/                   开发与检查工具
```

从 [GEMM 入口](ascendkernel/api/gemm.py) 可以依次查看[输入契约](ascendkernel/core/contracts/gemm.py)、[后端选择](ascendkernel/core/dispatch/gemm.py)和[数值测试](tests/api/test_unified_gemm.py)。跨卡计算从 [HCCL 接口](ascendkernel/distributed.py) 进入[通信实现](ascendkernel/core/distributed/)。

## 从 CPU 开始

在装有 PyTorch 的 Python 3.10+ 环境中，从仓库根目录执行。基础安装会保留已有的 PyTorch 与昇腾软件栈。

```bash
python -m pip install -e '.[dev]'
python -m ascendkernel.cli doctor
python -m pytest -q tests/llm/test_raw_torch.py -m "not npu"
```

下面的前向计算将 17 行输入归一化，再投影到 128 列。SwiGLU 将最后一维均分为两组，输出 64 列。

```python
import torch
from ascendkernel import raw_torch

states = torch.randn(17, 67)
normalized = raw_torch.rms_norm(states, torch.ones(67))
packed = raw_torch.gemm(normalized, torch.randn(67, 128))
output = raw_torch.swiglu(packed)
assert output.shape == (17, 64)
```

## 五方对比

| 后端 | 源码 | 重点 | 说明 |
| --- | --- | --- | --- |
| PyTorch | [raw_torch](ascendkernel/raw_torch/) | 基线、梯度、通信 | [用例覆盖](docs/operators/raw_torch.md) |
| torch-npu | [torch_npu](ascendkernel/torch_npu/) | 原生算子与组合调用 | [接口限制](docs/operators/backends.md#torch-npu) |
| Triton-Ascend | [triton](ascendkernel/triton/) | 训练、推理与 [LLM 组合](ascendkernel/triton/llm/) | [分块与约束](docs/operators/backends.md#triton-ascend) |
| TileLang-Ascend | [tilelang](ascendkernel/tilelang/) | 矩阵分块、流水与向量融合 | [执行路径](docs/operators/backends.md#tilelang-ascend) |
| Ascend C | [ascendc](ascendkernel/ascendc/) | Cube、向量内核与运行时绑定 | [设备入口](docs/operators/backends.md#ascend-c) |

TileLang 和 Ascend C 复用[共享算子](ascendkernel/core/ops/)中的布局检查、组合逻辑与梯度公式。[CATLASS 示例](ascendkernel/catlass/) 单独维护。

## 运行与验证

```bash
# 在 CPU 上运行可用测试
python -m pytest -q -m "not npu"

# 用边界形状检查单个 GEMM
python -m benchmarks.raw_torch --device cpu --dtype float32 --profile boundary --operator gemm
```

使用 NPU 前，请按 [资源使用规则](AGENTS.md) 获取分配和启动许可，并按[环境指南](docs/guides/environment.md)核对 CANN、torch-npu 和编译器。五方对比还需要相匹配的 Triton-Ascend 与 TileLang-Ascend。

| 任务 | 从这里开始 |
| --- | --- |
| 检查数值和计时口径 | [独立参考](benchmarks/validation/raw_torch/) · [精度阈值](benchmarks/validation/tolerances.py) · [同步计时](benchmarks/validation/timing.py) |
| 按模块运行测试 | [统一接口](tests/api/) · [LLM 后端](tests/llm/) · [Triton](tests/triton/) · [通信](tests/distributed/) · [基准工具](tests/benchmarks/) |
| 测量速度、精度及跨进程波动 | [基准命令](benchmarks/README.md) · [性能调优](docs/README.md#性能调优) |
| 新增算子或查阅既有实现 | [示例](examples/) · [文档索引](docs/README.md) · [编码规范](.agents/skills/code-review/coding-style.md) |

原始测量数据、日志和输出张量请保存在本地 `reports/`。提交时保留复现命令、测量条件和 Markdown 汇总。
