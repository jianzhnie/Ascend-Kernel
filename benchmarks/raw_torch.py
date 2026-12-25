"""Time eager LLM forward calls and emit one JSON record per verified case."""

import argparse
import json
import os
import platform
from collections.abc import Iterator
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as distributed

from benchmarks.validation.raw_torch import BaselineCase, baseline_cases, check_outputs
from benchmarks.validation.raw_torch.distributed import distributed_cases
from benchmarks.validation.raw_torch.examples import Examples
from benchmarks.validation.raw_torch.extended import FAMILIES, extended_cases
from benchmarks.validation.timing import measure_latency

DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def select_cases(suite: str, examples: Examples) -> Iterator[BaselineCase]:
    if suite == "distributed":
        yield from distributed_cases(examples)
        return
    if suite in ("all", "core"):
        yield from baseline_cases(
            examples.device, examples.dtype, examples.seed, boundary=examples.boundary
        )
    if suite != "core":
        yield from extended_cases(examples, suite if suite in FAMILIES else None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    parser.add_argument("--dtype", choices=DTYPES, nargs="+", default=list(DTYPES))
    parser.add_argument(
        "--profile", choices=("boundary", "standard"), default="standard"
    )
    parser.add_argument("--operator", help="Run only this case name")
    parser.add_argument(
        "--suite",
        choices=("all", "core", "extended", "distributed", *FAMILIES),
        default="all",
    )
    parser.add_argument(
        "--output", type=Path, help="JSONL file, one suffix per distributed rank"
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    options = parser.parse_args()
    if options.warmup < 1 or options.iterations < 3:
        parser.error("require at least one warmup and three measured iterations")
    if options.suite == "distributed":
        if "LOCAL_RANK" not in os.environ:
            parser.error("launch the distributed suite with torchrun")
        if options.device == "npu":
            if not hasattr(torch, "npu") or not torch.npu.is_available():
                parser.error("NPU unavailable")
            torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
        distributed.init_process_group("hccl" if options.device == "npu" else "gloo")
    try:
        run(options, parser)
    finally:
        if options.suite == "distributed":
            distributed.destroy_process_group()


@torch.no_grad()
def run(options: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    rank = distributed.get_rank() if distributed.is_initialized() else 0
    output = options.output
    if output is not None:
        if distributed.is_initialized():
            output = output.with_name(f"{output.stem}-rank{rank}{output.suffix}")
        output.write_text("")
    environment = {
        "backend": "raw_torch",
        "device": options.device,
        "device_name": platform.machine(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "seed": options.seed,
        "profile": options.profile,
        "rank": rank,
        "world_size": distributed.get_world_size()
        if distributed.is_initialized()
        else 1,
        "suite": options.suite,
    }
    if options.device == "npu":
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            parser.error(
                "NPU requested but torch_npu or an Ascend device is unavailable"
            )
        toolkit = os.environ.get("ASCEND_HOME_PATH")
        environment.update(
            device_name=torch.npu.get_device_name(torch.npu.current_device()),
            torch_npu=version("torch_npu"),
            cann=Path(toolkit).resolve().name if toolkit else None,
        )
    for dtype_name in options.dtype:
        cases = select_cases(
            options.suite,
            Examples(
                device=torch.device(options.device),
                dtype=DTYPES[dtype_name],
                seed=options.seed,
                boundary=options.profile == "boundary",
            ),
        )
        found = False
        for case in cases:
            if options.operator and case.name != options.operator:
                continue
            found = True
            metrics = check_outputs(case)
            latency = measure_latency(
                case.operation, options.device, options.warmup, options.iterations
            )
            record = {
                **environment,
                "operator": case.name,
                "direction": case.direction,
                "layout": "contiguous"
                if all(t.is_contiguous() for t in case.inputs)
                else "strided",
                "dtype": dtype_name,
                "inputs": [
                    {
                        "shape": list(tensor.shape),
                        "dtype": str(tensor.dtype),
                        "device": str(tensor.device),
                        "stride": list(tensor.stride()),
                    }
                    for tensor in case.inputs
                ],
                "latency": asdict(latency),
                "accuracy": [asdict(output) for output in metrics],
            }
            line = json.dumps(record, allow_nan=False)
            if output is None:
                if rank == 0:
                    print(line, flush=True)
            else:
                with output.open("a") as stream:
                    print(line, file=stream)
        if not found:
            parser.error(f"unknown operator {options.operator!r}")


if __name__ == "__main__":
    main()
