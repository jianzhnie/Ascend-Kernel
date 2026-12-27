# KernelBench workspace

This directory is a standalone CANNBench development workspace. Its source tree is independent from the main `ascendkernel` package and is packaged only through the submission tools below.

## Layout

```text
kernelbench/
├── official-tasks/              # Platform-aligned task contracts and golden references
├── submission_package/          # Local implementation package, with required cann_bench/ name
├── tests/                       # Contract and export tests
├── tools/
│   ├── benchmarks/              # Synchronized correctness and latency benchmarks
│   ├── packaging/               # Clean archive creation and archive verification
│   └── rsi/                     # RSI campaign generation and candidate evaluation adapters
├── docs/                        # CANNBench workflow and optimization notes
└── .artifacts/                  # Ignored local reports and generated campaign files
```

The `official-tasks` name matches the platform benchmark slug and is intentionally preserved. The submission package keeps the platform-required `cann_bench` package name. Local scripts and tests use descriptive names without level suffixes. Level selection is expressed by the task directory or the benchmark `--levels` argument.

## Common commands

```bash
python kernelbench/tools/packaging/build_submission_archive.py --output /tmp/cannbench-all-levels.zip
python kernelbench/tools/packaging/verify_submission_archive.py /tmp/cannbench-all-levels.zip
python kernelbench/tools/benchmarks/benchmark_all.py --device npu --levels level1 level2
pytest -q kernelbench/tests
```

Benchmark output and RSI reports stay under ignored paths. They must not be committed or included in a submission archive.
