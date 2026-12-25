"""Time old and new GEMM implementations back-to-back on identical buffers."""

import argparse
import csv
import hashlib
import os
import platform
from dataclasses import replace
from functools import partial
from importlib import import_module
from pathlib import Path
from statistics import median

import torch

from benchmarks.raw_torch import DTYPES
from benchmarks.validation.raw_torch import check_outputs
from benchmarks.validation.raw_torch.examples import Examples
from benchmarks.validation.timing import BenchmarkOperation, measure_latency

MODULES = {
    "raw": "raw_torch",
    "native": "torch_npu",
    "triton": "triton.matmul",
    "tilelang": "tilelang",
    "ascendc": "ascendc",
}


def submit_group(operation: BenchmarkOperation, count: int) -> torch.Tensor:
    """Submit independent calls with a single synchronization in measure_latency."""
    for _ in range(count - 1):
        operation()
    return operation()


def paired_latency(
    calls: list[BenchmarkOperation],
    pairs: int,
    warmup: int,
    iterations: int,
    calls_per_sample: int = 1,
) -> dict[str, float | int]:
    """Alternate which revision goes first and compare matching quantiles."""
    if calls_per_sample < 1:
        raise ValueError("calls per sample must be positive")
    if calls_per_sample > 1:
        calls = [partial(submit_group, call, calls_per_sample) for call in calls]
    timings = ([], [])
    for index in range(pairs):
        for revision in (0, 1) if index % 2 == 0 else (1, 0):
            timings[revision].append(
                measure_latency(calls[revision], "npu", warmup, iterations)
            )
    row = {}
    for percentile in ("p50", "p95"):
        field = f"{percentile}_microseconds"
        before = [getattr(t, field) / calls_per_sample for t in timings[0]]
        after = [getattr(t, field) / calls_per_sample for t in timings[1]]
        for revision, times in (("before", before), ("after", after)):
            row[f"{revision}_{percentile}_us"] = round(median(times), 4)
            for index, time in enumerate(times, 1):
                row[f"{revision}_{percentile}_{index}_us"] = round(time, 4)
        row[f"{percentile}_speedup"] = round(median(before) / median(after), 6)
        row[f"{percentile}_paired_delta_us"] = round(
            median(new - old for old, new in zip(before, after, strict=True)), 4
        )
        row[f"{percentile}_wins"] = sum(
            new < old for old, new in zip(before, after, strict=True)
        )
    return row


def main() -> None:
    from benchmarks.llm_tuning import PROJECTIONS, check_gemm_host, workloads

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-package",
        required=True,
        help="Trusted archived package on PYTHONPATH",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--profile", nargs="+", choices=PROJECTIONS, default=list(PROJECTIONS)
    )
    parser.add_argument("--dtype", nargs="+", choices=DTYPES, default=list(DTYPES))
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument(
        "--calls-per-sample",
        type=int,
        default=1,
        help="Synchronize once per group and report amortized microseconds per call",
    )
    parser.add_argument("--require-gemm-host", action="store_true")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2 or args.warmup < 1 or args.iterations < 3:
        parser.error("require even pairs, at least one warmup and three measurements")
    if args.calls_per_sample < 1:
        parser.error("calls per sample must be positive")
    if args.baseline_package == "ascendkernel":
        parser.error("use a distinct package name for the old revision")
    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    if args.require_gemm_host:
        check_gemm_host()
    operators = {
        name: tuple(
            import_module(f"{package}.{module}").gemm
            for package in (args.baseline_package, "ascendkernel")
        )
        for name, module in MODULES.items()
    }
    environment = {
        "pid": os.getpid(),
        "host_id": hashlib.sha256(platform.node().encode()).hexdigest()[:16],
        "device_name": torch.npu.get_device_name(0),
        "cpu_affinity": " ".join(map(str, sorted(os.sched_getaffinity(0)))),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream, torch.no_grad():
        writer = None
        for profile in args.profile:
            for dtype in args.dtype:
                examples = Examples(
                    device=device, dtype=DTYPES[dtype], seed=args.seed, boundary=False
                )
                (pair,) = workloads(examples, profile)
                case = pair.raw
                torch.npu.synchronize(device)
                hashes = [
                    hashlib.sha256(
                        t.cpu().contiguous().view(torch.uint8).numpy()
                    ).hexdigest()
                    for t in case.inputs
                ]
                for name, versions in operators.items():
                    calls = [partial(operation, *case.inputs) for operation in versions]
                    accuracy = [
                        check_outputs(replace(case, operation=call))[0]
                        for call in calls
                    ]
                    row = {
                        "profile": profile,
                        "dtype": dtype,
                        "backend": name,
                        **environment,
                        "seed": args.seed,
                        "input_hashes": " ".join(hashes),
                        "warmup": args.warmup,
                        "iterations": args.iterations,
                        "pairs": args.pairs,
                        "calls_per_sample": args.calls_per_sample,
                        "require_gemm_host": args.require_gemm_host,
                        "before_cpu_relative_l2": format(
                            accuracy[0].relative_l2, ".9g"
                        ),
                        "after_cpu_relative_l2": format(accuracy[1].relative_l2, ".9g"),
                        **paired_latency(
                            calls,
                            args.pairs,
                            args.warmup,
                            args.iterations,
                            args.calls_per_sample,
                        ),
                    }
                    if writer is None:
                        writer = csv.DictWriter(
                            stream, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()


if __name__ == "__main__":
    main()
