# Ascend Kernel development guidelines

Read [.agent/skills/code-review/coding-style.md](.agent/skills/code-review/coding-style.md) before changing code. The repository develops Triton, TileLang, and CATLASS kernels for Ascend NPUs; correctness and reproducible performance measurements take priority over abstraction.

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

Do not claim NPU validation when no Ascend device or backend is available. Report exactly which checks ran and which were unavailable. See [the contribution guide](docs/developer_reference/contribution_guide.md) for the development workflow.
