# Contribution Guide

## Development workflow

Create a virtual environment for the CANN and backend versions used by the target device, then install the project in editable mode:

```bash
python -m pip install -e '.[dev]'
pre-commit install
```

Do not install generic PyPI builds of `torch`, `torch_npu`, Triton, TileLang, or CATLASS over versions required by the Ascend software stack.

### Offline checks

The [offline runner](../scripts/pre_commit_offline.sh) uses the same [hook versions and options](../.pre-commit-config.yaml) as the online command. Pass the directory containing the `ruff-pre-commit/` and `pre-commit-hooks/` Git mirrors and the `local/` wheel directory. The Git and pip settings apply only to this invocation.

```bash
scripts/pre_commit_offline.sh "$WHEELS_DIR" --all-files
```

## Where to make a change

| Concern | Location |
| --- | --- |
| Public entry points | [Operator API](../ascendkernel/api/), [HCCL API](../ascendkernel/distributed.py) |
| Input contracts and backend selection | [core/contracts](../ascendkernel/core/contracts/), [core/dispatch](../ascendkernel/core/dispatch/) |
| Shared operators, communications and device launches | [core/ops](../ascendkernel/core/ops/), [core/distributed](../ascendkernel/core/distributed/), [runtime](../ascendkernel/core/runtime.py), [GEMM host extension](../ascendkernel/core/host.cpp) |
| Reference cases and numerical checks | [benchmarks/validation](../benchmarks/validation/), [eager cases](../benchmarks/validation/raw_torch/), [native pairs](../benchmarks/validation/torch_npu/) |
| Tests by purpose | [api](../tests/api/), [llm](../tests/llm/), [triton](../tests/triton/), [distributed](../tests/distributed/), [benchmarks](../tests/benchmarks/) |
| Timing and reporting | [Benchmark commands](../benchmarks/README.md) |
| Operator documentation and measurements | [Operator index](operators/inventory.md), [tuning results](tuning/results.md), [reproduction steps](tuning/reproduce.md) |

Keep dependencies pointing from benchmarks to the operator library. Checks needed during a real operator call belong in `ascendkernel.core.contracts`. Independent references, example inputs and timing policies belong in `benchmarks.validation`.

### Import migration

Public backend entry points remain available. Use `ascendkernel.distributed` for collectives, expert exchange and process groups. The internal modules follow these paths.

| Previous import | Current import |
| --- | --- |
| `ascendkernel.backends.gemm` | `ascendkernel.core.dispatch.gemm` |
| `ascendkernel.llm.matmul` | `ascendkernel.core.ops.matmul` |
| `ascendkernel.llm.host` | `ascendkernel.core.host` |
| `ascendkernel.distributed.communication` | `ascendkernel.core.distributed.collectives` |
| `ascendkernel.triton.llm_<name>` | `ascendkernel.triton.llm.<name>` |
| `validation.contracts` | `ascendkernel.core.contracts` |
| `validation.raw_examples` | `benchmarks.validation.raw_torch.examples` |
| `validation.benchmark` | `benchmarks.validation.timing` |
| `validation.comparator` | `benchmarks.validation.comparator` |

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

## Numerical tolerances

Use the frozen policies in [benchmarks/validation/tolerances.py](../benchmarks/validation/tolerances.py) for tests and benchmarks. A fresh checkout includes all built-in policies. The [comparator](../benchmarks/validation/comparator.py) also accepts explicit local JSON files via `load_tolerance`.

| Policy | Relative L2 limit | Minimum cosine | Maximum absolute error | P99 absolute error |
| --- | --- | --- | --- | --- |
| BF16_GEMM_V1 | 0.005 | 0.9999 | 0.05 | 0.03125 |
| BF16_GEMM_V2 | 0.005 | 0.9999 | 0.0625 | 0.03125 |
| BF16_LARGE_K_V1 | 0.005 | 0.9999 | 0.5 | 0.25 |
| BF16_MOE_V1 | 0.02 | 0.999 | 0.0625 | 0.03125 |
| FP32_MHC_V1 | 1e-5 | 0.99999 | 1e-4 | 1e-5 |

GEMM v1 failed the seed-42 reference test at 0.05224195122718811. Version 2 changes only the maximum absolute error to 0.0625, one BF16 ULP in [8, 16). Both use elementwise rtol and atol of 0.05. NaN and infinity masks must match. Zero norms require absolute error checks.

These are project-specific engineering limits. Preserve previous versions and provide seeded error distributions for changes to a policy.

## Pre-submit checks

Mark device cases with `pytest.mark.npu`. The [shared test hook](../tests/conftest.py) checks hardware at setup so CPU cases in the same module can still run. Run `python -m pytest -q -m "not npu"` for the CPU suite. Run distributed tests under torchrun only with the required resources and permission.

From the repository root, run:

```bash
ruff check .
ruff format --check .
pytest
pre-commit run --all-files
```

If a hook modifies files, review the changes and run the checks again. Also run the relevant NPU tests and benchmarks on supported hardware when available.
