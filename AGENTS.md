# Ascend Kernel development guidelines

Read [.agents/skills/code-review/coding-style.md](.agents/skills/code-review/coding-style.md) before changing code. The repository develops Triton, TileLang, and CATLASS kernels for Ascend NPUs; correctness and reproducible performance measurements take priority over abstraction.

For kernel optimization design, performance analysis, or rewrite review, see [AI Infra optimization](.agents/skills/ai-infra-optimization/SKILL.md) for algebraic checks, Ascend scheduling tradeoffs, and measurement examples.

For operator development with the CANNBot ecosystem followed by CANNBench submission, scoring, and leaderboard comparison, see [CANNBot CANNBench operator workflow](.agents/skills/cannbench-operator-workflow/SKILL.md).

## KernelBench isolation

`kernelbench/` is a standalone CANNBench delivery tree. Code under `kernelbench/` must not import `ascendkernel`, read source files from the main repository, or depend on runtime modules outside `kernelbench/`. Each Ascend C, TileLang-Ascend, and Triton-Ascend implementation must keep its own source, launcher, and optional dependency checks inside `kernelbench/`. Tests, benchmarks, and package builders must exercise the standalone tree so a clean archive has no hidden repository dependency.

## 参考运行环境

以下环境信息来自仓库中的 `env.md`，用于复现实验和排查依赖问题。执行实际验证前，仍以当前节点、容器和已安装组件为准。

### 容器与硬件

| 项目 | 记录值 |
| --- | --- |
| 镜像 | `hyper-parallel-npu:cann9.1.0-torch214` |
| 镜像 ID | `3517e0942670` |
| 完整镜像摘要 | `3517e09426708aad1fcc8f04e005341bd2e6dc79c2e8326718b93de27daabe06` |
| 镜像大小 | 15.3 GB、15.4 GB |
| CANN | 9.1.0、9.2.1 |
| Python | 3.12.13、3.12.16 |
| 硬件与架构 | Ascend910 / AArch64 |

### Python 与训练组件

| 组件 | 版本 |
| --- | --- |
| torch | 2.14.0+cpu |
| torch_npu | 2.14.0 |
| HyperParallel | 1.2.0.dev0 |
| HyperMulticore | 0.1.0.dev0+pt.2.14.0 |
| triton-ascend | 3.2.1 |
| Triton | 3.2.0 |
| Transformers | 5.19.0 |
| OmegaConf | 2.3.0 |
| ANTLR Python runtime | 4.9.3 |
| pytest | 8.3.2 |
| Ruff | 0.17.3 |

共享目录为 `/home/jianzhnie/llmtuner`，离线 Python 包位于 `/home/jianzhnie/llmtuner/wheels/local`。在 CANN 9.1 环境中使用 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 执行命令。容器离线安装依赖时，所需包由宿主机下载至 `/home/jianzhnie/llmtuner/wheels`。

For every kernel change:

- Preserve or update the public shape, dtype, layout, and in-place behavior contract.
- Compare numerical results with an independent reference, normally PyTorch.
- Cover boundary shapes and every supported dtype and backend.
- Synchronize the NPU before reading results or stopping a performance timer.
- Keep backend-specific dependencies optional and isolate them in their backend directories.
- Update tests, benchmarks, and documentation affected by the change.

Run checks relevant to the change before completion:

```bash
ruff check .
ruff format --check .
pytest
pre-commit run --all-files
```

## Shared superpod management

Before every start or retry, read and follow the shared management rules in
`/home/fdd/workspace/superpod_managements/AGENTS.md`. Run both commands below
from the current project before starting or retrying work:

```bash
python3 -B /home/fdd/workspace/superpod_managements/cluster.py mode
python3 -B /home/fdd/workspace/superpod_managements/cluster.py scope
```

Use the shared directory as the source of truth for management periods,
available resources, and operating procedures. Do not hard-code those values
in this project. If either query fails, pause any new start. After all tasks
finish, proactively release every queue allocation through the original
workflow.
