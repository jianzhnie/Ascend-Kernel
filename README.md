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

## Ascend 910C 训练推理统一接口

`ascendkernel.api` 提供独立 Reference、CANN 和 Native 后端。CPU AUTO 使用高精度 Reference；NPU AUTO 根据当前实测性能优先 CANN。显式 `backend="native", strict=True` 不会静默回退到 CANN。

```python
from ascendkernel.api import gemm, grouped_gemm, k_grouped_gemm, masked_grouped_gemm
from ascendkernel.api.dsa import lightning_indexer_sparse_mla

output = gemm(input_npu, weight_npu, backend="native", strict=True)
packed = grouped_gemm(input_npu, expert_weights, group_sizes, backend="native")
per_expert = k_grouped_gemm(input_npu, padded_weights, k_group_sizes, backend="native")
masked = masked_grouped_gemm(padded_input_npu, expert_weights, valid_rows, backend="native")
```

- Dense/M-grouped/K-grouped/Masked GEMM 均提供 BF16 Forward、dX、dW。K-grouped 权重采用 `[experts,max_K,N]` Padded 布局，仅前 `K_e` 行有效，dW 在 `K_e` 后补零；Masked GMM 的无效行不影响输出和梯度。
- DSA 提供 Score-TopK 及 Score-TopK-Sparse MLA 组合，支持固定索引的 Q/K/权重梯度；组合接口不宣称单 Kernel 融合。
- `all_reduce_gemm_overlap_train` 提供 HCCL 通算重叠 Forward、局部 dX 和跨 Rank dW 归约。
- 当前仅验证 ND 连续布局；NZ 为 `unsupported`。INT8 QuantMatmul 仅限已测契约，FP8/FP4 为量化—反量化参考路径，不宣称原生低精度指令。
- Native 在部分 Shape 仍慢于 CANN，具体收益和失败候选以本地 Evidence 为准，不以接口存在推断性能优势。

完整回归使用 `python -m pytest -q`；分布式用例需通过 `torchrun` 单独执行。实机任务状态、限制和复现命令见 `docs/ascend910c_agent_execution_plan.md`，报告仅保存在本地 `reports/`，不纳入提交。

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
