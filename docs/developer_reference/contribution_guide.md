# Contribution Guide

## Development workflow

Create a virtual environment for the CANN and backend versions used by the target device, then install the project in editable mode:

```bash
python -m pip install -e '.[dev]'
pre-commit install
```

Do not install generic PyPI builds of `torch`, `torch_npu`, Triton, TileLang, or CATLASS over versions required by the Ascend software stack.

## Kernel changes

Each new or modified kernel should include, as applicable:

1. The implementation under the corresponding backend directory.
2. A public contract covering shape, dtype, layout, device, mutation, and accumulation behavior.
3. Numerical comparisons against an independent reference, normally PyTorch.
4. Boundary-shape and supported-dtype tests.
5. A reproducible benchmark with warmup and NPU synchronization.
6. Documentation for new compatibility requirements or tuning parameters.

Keep backend dependencies optional. An unavailable backend should produce a clear error when used, not a silent CPU fallback.

## Correctness and performance evidence

Pull requests should identify the device, CANN version, backend version, tested shapes and dtypes, and commands used. Performance claims should include the baseline, timing method, warmup and iteration counts, and median or another robust statistic.

If no Ascend device is available, report only the checks that actually ran. Static analysis and CPU-only tests do not establish NPU correctness or performance.

## Pre-submit checks

From the repository root, run:

```bash
ruff check .
ruff format --check .
pytest
pre-commit run --all-files
```

If a hook modifies files, review the changes and run the checks again. Also run the relevant NPU tests and benchmarks on supported hardware when available.
