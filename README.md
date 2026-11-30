# Ascend-Kernel

面向华为昇腾（Ascend）NPU 的高性能 Kernel 开发仓库，支持 Triton、TileLang 和 CATLASS 三种实现方式。

## 目录结构

```text
ascendkernel/
├── triton/       # Triton kernels
├── tilelang/     # TileLang kernels
├── catlass/      # CATLASS kernels and Python bindings
├── cli.py        # 环境检查命令
benchmarks/       # 正确性与性能基准
examples/         # 使用示例
tests/            # 测试
```

## 环境准备

建议使用 Python 3.10 或更高版本，并为每个 Ascend 软件栈创建独立的虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

基础安装不自动安装 `torch`、`torch_npu`、Triton、TileLang 或 CATLASS，避免用 PyPI 的通用版本覆盖 Ascend 专用版本。请根据设备的 CANN 版本安装与之匹配的 Ascend 软件包，然后按需配置 Triton-Ascend、TileLang 和 CATLASS。

如果 CANN 已安装在非默认位置，请先加载其环境脚本，例如：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 检查环境

```bash
ascend-kernel doctor
# 未安装命令时也可运行：
python -m ascendkernel.cli doctor
```

该命令检查 Python、Torch、torch_npu、Triton、TileLang、CATLASS 和 CANN 的可见性，并在可用时列出 NPU 设备。

## 已实现算子

Triton-Ascend 后端提供矩阵计算、Attention、归一化、激活函数、RoPE、Loss、MoE 和 Causal Conv1D 算子，公开训练接口均支持自动微分。阶段二新增 LayerNorm、Softmax、Gated/Dropout RMSNorm、CrossEntropy、词表分块 FLCE、MoE 重排、Causal Conv1D，以及 GEMM、Grouped GEMM、FlashAttention 的反向：

```python
from ascendkernel.triton import (
    add_rms_norm,
    clipped_swiglu,
    flash_attention,
    gemm,
    grouped_gemm,
    l2_norm,
    rms_norm,
    rotary_position_embedding,
    rotary_position_embedding_qk,
    swiglu,
)

output = gemm(left_npu, right_npu)
normalized = rms_norm(hidden_npu, weight_npu)
normalized.sum().backward()
```

输入契约、昇腾官方文档、DeepSeek 开源实现链接及测试方法见[核心算子参考](docs/developer_reference/operator_references.md)。训练与推理基础设施的可移植算子清单和实施顺序见[算子移植规划](docs/developer_reference/portable_operator_roadmap.md)。阶段一、二、四的实现证据、验收标准和未覆盖项见[交付记录](docs/developer_reference/stage_four_delivery.md)。

## 开发规范

完整规范见 [开发指南](docs/developer_reference/contribution_guide.md) 和 [编码规范](.agent/skills/code-review/coding-style.md)。

新增 Kernel 时，建议同时提供：

- 对应后端目录下的实现；
- 与 PyTorch 参考结果的数值正确性对比；
- 明确的输入 shape、dtype、布局和硬件要求；
- 可复现的 benchmark，包括预热、同步和耗时统计。

常用检查命令：

```bash
ruff check .
ruff format --check .
pytest
pre-commit run --all-files
```

首次配置 Git hooks：

```bash
pre-commit install
```
