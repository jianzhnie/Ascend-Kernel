# Ascend Kernel development guidelines

Read [.agents/skills/code-review/coding-style.md](.agents/skills/code-review/coding-style.md) before changing code. The repository develops Triton, TileLang, and CATLASS kernels for Ascend NPUs; correctness and reproducible performance measurements take priority over abstraction.

For kernel optimization design, performance analysis, or rewrite review, see [AI Infra optimization](.agents/skills/ai-infra-optimization/SKILL.md) for algebraic checks, Ascend scheduling tradeoffs, and measurement examples.

For operator development with the CANNBot ecosystem followed by CANNBench submission, scoring, and leaderboard comparison, see [CANNBot CANNBench operator workflow](.agents/skills/cannbench-operator-workflow/SKILL.md).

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

Do not claim NPU validation when no Ascend device or backend is available. Report exactly which checks ran and which were unavailable. See [the contribution guide](docs/contributing.md) for the development workflow.

## 超节点管理

每次启动或重试前，读取并遵守 `/home/fdd/workspace/superpod_managements/AGENTS.md`，执行同目录下的 `python3 -B cluster.py mode` 和 `python3 -B cluster.py scope`。管理时段、可用资源和操作流程以共享目录为准，不在项目中写死。查询失败时暂停启动。任务全部结束后按原流程主动释放。
