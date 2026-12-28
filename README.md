# Ascend-Kernel

<p align="center">
  <strong>在华为昇腾 NPU 上实现、验证并对比 LLM 算子</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-0F766E"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Ascend%20NPU-C5002D">
  <img alt="CANN" src="https://img.shields.io/badge/CANN-9.1-1F6FEB">
  <img alt="Backends" src="https://img.shields.io/badge/backends-Triton%20%7C%20TileLang%20%7C%20Ascend%20C-7C3AED">
  <a href="https://github.com/jianzhnie/Ascend-Kernel/actions/workflows/cpu-validation.yml"><img alt="CPU validation" src="https://github.com/jianzhnie/Ascend-Kernel/actions/workflows/cpu-validation.yml/badge.svg"></a>
</p>

<p align="center">
  <em>同一输入 → 对齐契约 → 五方对照 → 精度与延迟 → 可复现报告</em>
</p>

---

以 PyTorch 为基线，在相同输入上对照 torch-npu、Triton-Ascend、TileLang-Ascend 和 Ascend C 的精度与延迟。

## 亮点

- **统一接口**：`ascendkernel/api` 提供 GEMM、MoE、专家并行、DSA 等统一入口，后端分发与输入契约集中在 `ascendkernel/core`。
- **五方对照**：同一输入、同一同步计时口径下比较五种实现，避免跨轮次结果不可比。
- **验证优先**：独立参考 + 边界形状 + 每个受支持 dtype/后端的配对，精度阈值集中管理。
- **可复现**：测量条件、复现命令与 Markdown 汇总随仓库留存，原始数据只落在本地 `reports/`。

## 五方对比

| 后端 | 源码 | 重点 | 说明 |
| --- | --- | --- | --- |
| PyTorch | [raw_torch](ascendkernel/raw_torch/) | 基线、梯度、通信 | [用例覆盖](docs/operators/raw_torch.md) |
| torch-npu | [torch_npu](ascendkernel/torch_npu/) | 原生算子与组合调用 | [接口限制](docs/operators/backends.md#torch-npu) |
| Triton-Ascend | [triton](ascendkernel/triton/) | 训练、推理与 [LLM 组合](ascendkernel/triton/llm/) | [分块与约束](docs/operators/backends.md#triton-ascend) |
| TileLang-Ascend | [tilelang](ascendkernel/tilelang/) | 矩阵分块、流水与向量融合 | [执行路径](docs/operators/backends.md#tilelang-ascend) |
| Ascend C | [ascendc](ascendkernel/ascendc/) | Cube、向量内核与运行时绑定 | [设备入口](docs/operators/backends.md#ascend-c) |

TileLang 与 Ascend C 复用[共享算子](ascendkernel/core/ops/)中的布局检查、组合逻辑与梯度公式；[CATLASS 示例](ascendkernel/catlass/) 单独维护。

## 项目结构

```text
Ascend-Kernel/
├── ascendkernel/          # 算子库：统一接口 + 各后端实现
│   ├── api/               统一接口（GEMM、MoE、专家并行、DSA…）
│   ├── core/              输入契约、后端分发、通信与共享算子
│   ├── raw_torch/         PyTorch 参考基线
│   ├── torch_npu/         torch-npu 原生算子
│   ├── triton/            Triton-Ascend 内核
│   ├── tilelang/          TileLang-Ascend 内核
│   ├── ascendc/           Ascend C 内核与运行时绑定
│   └── catlass/           CATLASS 示例
├── benchmarks/            # 性能测量与五方对比
│   ├── operators/         单算子基准
│   ├── distributed/       多卡通信
│   └── validation/        独立参考、精度阈值与同步计时
├── tests/                 # 单元测试与集成测试
├── examples/              # 调用示例
├── docs/                  # 接口、环境、调优与计划文档
├── scripts/               # 开发与检查工具
└── pyproject.toml
```

从 [GEMM 入口](ascendkernel/api/gemm.py) 可依次查看[输入契约](ascendkernel/core/contracts/gemm.py)、[后端选择](ascendkernel/core/dispatch/gemm.py)与[数值测试](tests/api/test_unified_gemm.py)。跨卡计算从 [HCCL 接口](ascendkernel/distributed.py) 进入[通信实现](ascendkernel/core/distributed/)。

## 快速开始

在装有 PyTorch 的 Python 3.10+ 环境中，从仓库根目录执行。基础安装保留已有的 PyTorch 与昇腾软件栈。

```bash
python -m pip install -e '.[dev]'
python -m ascendkernel.cli doctor
python -m pytest -q tests/llm/test_raw_torch.py -m "not npu"
```

下面的前向将 17 行输入归一化后投影到 128 列，SwiGLU 把最后一维均分为两组，输出 64 列。

```python
import torch
from ascendkernel import raw_torch

states = torch.randn(17, 67)
normalized = raw_torch.rms_norm(states, torch.ones(67))
packed = raw_torch.gemm(normalized, torch.randn(67, 128))
output = raw_torch.swiglu(packed)
assert output.shape == (17, 64)
```

## 运行与验证

```bash
# 在 CPU 上运行可用测试
python -m pytest -q -m "not npu"

# 用边界形状检查单个 GEMM
python -m benchmarks.raw_torch --device cpu --dtype float32 --profile boundary --operator gemm
```

使用 NPU 前请按 [资源使用规则](AGENTS.md) 取得分配与启动许可，并按[环境指南](docs/guides/environment.md)核对 CANN、torch-npu 与编译器。五方对比还需安装相匹配的 Triton-Ascend 与 TileLang-Ascend。

## 文档导航

| 目标 | 从这里开始 |
| --- | --- |
| 查找算子 | [LLM 算子清单](docs/operators/inventory.md) — 19 个类别、61 个融合编号 |
| 调用接口 | [接口与布局](docs/operators/api.md) |
| 核对数值与计时口径 | [独立参考](benchmarks/validation/raw_torch/) · [精度阈值](benchmarks/validation/tolerances.py) · [同步计时](benchmarks/validation/timing.py) |
| 运行基准与五方对比 | [基准命令](benchmarks/README.md) · [五方对比步骤](docs/operators/backends.md#运行五方对比) |
| 查看调优记录 | [六轮结果](docs/tuning/results.md) · [复现指南](docs/tuning/reproduce.md) |
| 按模块运行测试 | [统一接口](tests/api/) · [LLM 后端](tests/llm/) · [Triton](tests/triton/) · [通信](tests/distributed/) · [基准工具](tests/benchmarks/) |
| 新增算子或查阅既有实现 | [示例](examples/) · [文档索引](docs/README.md) · [贡献指南](docs/contributing.md) |

## 运行环境

主要开发环境为 CANN 9.1.0（Ascend910 / AArch64，Python 3.12），配合 torch 2.14、torch_npu 2.14、triton-ascend 3.2.1。完整依赖清单见 [env.md](env.md)；运行 NPU 测试前先在[环境指南](docs/guides/environment.md)核对节点与容器状态。

## 许可

本项目基于 Apache-2.0 协议开源，详见 [LICENSE](LICENSE)。
