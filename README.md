# Ascend-Kernel

面向华为昇腾（Ascend）NPU 的高性能 Kernel 开发仓库，支持 Triton、TileLang 和 CATLASS 三种实现方式。

## 目录结构

```text
ascendkernel/
├── raw_torch/    # PyTorch eager 基线
├── torch_npu/    # 显式调用 Ascend 原生算子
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

请将 benchmark 导出的 CSV、JSON、日志和输出张量保存在本地 `reports/` 目录。提交时保留复现命令、测量条件和 Markdown 汇总，原始结果留在本地。

### Raw PyTorch 基线

[LLM 算子清单与实施计划](docs/developer_reference/llm_operator_inventory.md) 对照分享原文的 19 类算子、61 个融合条目及仓库已有入口。[阶段 1B](docs/developer_reference/raw_torch_extended.md) 覆盖矩阵和向量、稀疏与递推注意力、量化、缓存、采样、专家、训练目标与优化器。单设备共有 218 个可复现场景，另有 18 个 torch.distributed 场景。

```python
import torch

from ascendkernel import raw_torch

states = torch.randn(17, 67)
normalized = raw_torch.rms_norm(states, torch.ones(67))
packed = raw_torch.gemm(normalized, torch.randn(67, 128))
output = raw_torch.swiglu(packed)
```

```bash
python -m pytest -q tests/test_raw_torch.py tests/test_raw_extended.py
python -m benchmarks.raw_torch --device cpu --profile boundary
python -m benchmarks.raw_torch --device npu --profile standard --dtype bfloat16
python -m benchmarks.raw_torch --device npu --suite quantization --operator nvfp4
torchrun --standalone --nproc-per-node=2 -m benchmarks.raw_torch --device npu --suite distributed
```

### torch-npu 原生算子

[阶段 2 接口与实测](docs/developer_reference/torch_npu.md) 对照 29 个接口族，列出直接调用、组合实现和芯片限制。同一份 NPU 输入分别与 CPU 参考比对，通过后记录延迟、显存增量和相对 raw 的误差。以下命令在按 [AGENTS.md](AGENTS.md) 取得分配并获准启动后执行。

```bash
python -m pytest -q tests/test_torch_npu.py
python -m benchmarks.torch_npu --dtype bfloat16 --profile standard --output pairs.jsonl
torchrun --standalone --nproc-per-node=2 -m pytest -q tests/test_torch_npu_distributed.py
torchrun --standalone --nproc-per-node=2 -m benchmarks.torch_npu --suite distributed --output hccl.jsonl
```

### Triton-Ascend

[LLM 阶段 3 三方对比](docs/developer_reference/triton_ascend.md) 复用阶段 2 的全部 76 个配对场景，新增跨步 BMM、分块注意力反向、直接分页及稀疏读取、动态量化和专家路由等实现。本地导出的明细包含两种形状、实际 Triton 分块、三方延迟及误差。取得资源和当次启动许可后，在 CANN 9.1 容器的仓库根目录运行单项对比。

```bash
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
OMP_NUM_THREADS=2 ASCEND_RT_VISIBLE_DEVICES=0 python -m benchmarks.torch_npu --triton --operator paged_decode --dtype bfloat16
```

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

### TileLang-Ascend

[阶段 4 四方对比](docs/developer_reference/tilelang_ascend.md) 在相同输入上测量 raw PyTorch、torch-npu、Triton-Ascend 和 TileLang-Ascend。共 72 个单卡及 4 个双卡场景。本地导出的明细包含延迟、精度、分块、编译信息及显存峰值增量。注意力、量化和 MoE 等场景含组合步骤，文档中列出各自的边界。

在按项目规则获得资源和当次启动许可、按阶段 4 文档准备好离线环境后，可在容器内运行单项对比。

```bash
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
OMP_NUM_THREADS=2 ASCEND_RT_VISIBLE_DEVICES=0 python-tl -m benchmarks.torch_npu --tilelang --operator rms_norm --dtype bfloat16
```

### Ascend C

[阶段 5 五方对比](docs/developer_reference/ascendc.md) 复用前四阶段的输入和参考，增加手写 [Cube 与向量内核](ascendkernel/ascendc/)、当前流调用和 HCCL 梯度检查。本地导出的明细给出每个场景的五方耗时、误差、分块、启动块数及分配器峰值。独立执行 Ascend C 只需要 PyTorch、torch-npu 和匹配的 CANN 编译环境。

按项目规则取得资源和当次许可、按阶段 4 文档准备好对照环境后，可在容器的仓库根目录执行单项测量。

```bash
export CC="$PWD/scripts/triton_cxx20_compiler.sh" TRITON_CACHE_DIR="$PWD/.triton-agent"
OMP_NUM_THREADS=2 ASCEND_RT_VISIBLE_DEVICES=0 python-tl -m benchmarks.torch_npu --ascendc --operator gemm --dtype bfloat16
```

### GEMM、RMSNorm 和 SwiGLU 推理优化

[第一轮瓶颈分析、分阶段计划和复现步骤](docs/developer_reference/llm_tuning.md) 基于阶段 5 的五方结果。同机复测覆盖标准、边界、大尺寸输入和 FP16、BF16、FP32，保留新旧版本各两轮 P50、P95 汇总、峰值内存与数值误差。

[第二轮优化和复现步骤](docs/developer_reference/llm_tuning_round2.md) 覆盖小矩阵 GEMM、FP32 权重布局、Cube 流水和宽行 RMSNorm。第二轮五方明细列出 10 档输入、3 种类型和 5 个后端的 150 条记录，单列预排布成本、退化项和旧版编译失败的情形。

[第三轮 GEMM 与 RMSNorm 优化](docs/developer_reference/llm_tuning_round3.md) 跟踪 GEMM 与 raw PyTorch 的延迟差，并复测 4096 列 RMSNorm 的单行、整批和奇数行。第三轮五方明细给出 195 组配对结果、两轮 P50 和 P95、CPU FP64 误差与新旧输出差异。

[第四轮 GEMM 优化](docs/developer_reference/llm_tuning_round4.md) 对照 FP32 权重直读、长 K 分块及启动成本。11 个形状、3 种类型、5 个后端的主实验和反序复测分别给出 165 条新旧配对记录。

[第五轮 GEMM 优化](docs/developer_reference/llm_tuning_round5.md) 对照小矩阵、非对齐末块、TileLang FP32 流水和 Triton decode 与 long_k 的延迟。16 个形状、3 种类型、5 个后端的主实验和反序复测各有 240 条记录，另做同进程五方交替测量。

[第六轮 GEMM 优化](docs/developer_reference/llm_tuning_round6.md) 聚焦小矩阵的主机调度、队列提交和显存复用。分别报告单次延迟、连续提交 16 次的均摊时间和跨进程波动。[五方数据离线复核](.agent/skills/ai-infra-optimization/references/measurement.md#离线复核)仅需 Python 标准库。

## Ascend 910C 训练推理统一接口

`ascendkernel.api` 提供独立 Reference、CANN 和 Native 后端。CPU AUTO 使用高精度 Reference；NPU AUTO 根据当前实测性能优先 CANN。显式 `backend="native", strict=True` 不会静默回退到 CANN。

```python
from ascendkernel.api import gemm, grouped_gemm, k_grouped_gemm, masked_grouped_gemm
from ascendkernel.api.dsa import lightning_indexer_sparse_mla

output = gemm(input_npu, weight_npu, backend="native", strict=True)
packed = grouped_gemm(input_npu, expert_weights, group_sizes, backend="native")
per_expert = k_grouped_gemm(input_npu, padded_weights, k_group_sizes, backend="native")
masked = masked_grouped_gemm(
    padded_input_npu, expert_weights, valid_rows, backend="native"
)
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
