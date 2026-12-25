"""Compare PyTorch, torch-npu, Triton, TileLang and Ascend C on identical NPU inputs."""

import argparse
import json
import os
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as distributed

from benchmarks.raw_torch import DTYPES
from benchmarks.validation.raw_torch.examples import Examples, TensorOperation
from benchmarks.validation.timing import measure_latency
from benchmarks.validation.torch_npu import Pair, check_pair, local_pairs
from benchmarks.validation.torch_npu.distributed import distributed_pairs


def measure_pair(
    pair: Pair,
    warmup: int,
    iterations: int,
    *,
    triton_candidate: tuple[str, TensorOperation] | None = None,
    tilelang_candidate: TensorOperation | None = None,
    ascendc_candidate: TensorOperation | None = None,
    allow_missing_triton: bool = False,
) -> dict:
    device = pair.raw.inputs[0].device
    if device.type != "npu":
        raise ValueError("paired measurements require NPU inputs")
    measurements = {}
    operations = {"raw": pair.raw.operation, "native": pair.run_native}
    if (
        tilelang_candidate is not None
        and triton_candidate is None
        and not allow_missing_triton
    ):
        raise ValueError("TileLang comparisons require a Triton baseline")
    if ascendc_candidate is not None and tilelang_candidate is None:
        raise ValueError("Ascend C comparisons require a TileLang baseline")
    inspections = {}
    evidence = {}
    if triton_candidate is not None:
        from ascendkernel.triton.launch_metadata import capture_launches

        path, implementation = triton_candidate
        operations["triton"] = partial(implementation, *pair.raw.inputs)

        def inspect_triton():
            with capture_launches() as launches:
                result = operations["triton"]()
            if not launches:
                raise RuntimeError(f"{pair.raw.name} did not launch a Triton kernel")
            evidence["triton"] = {"path": path, "launches": launches}
            return result

        inspections["triton"] = inspect_triton
    if tilelang_candidate is not None:
        from ascendkernel.tilelang.runtime import capture_launches as tilelang_launches

        operations["tilelang"] = partial(tilelang_candidate, *pair.raw.inputs)

        def inspect_tilelang():
            with tilelang_launches() as launches:
                result = operations["tilelang"]()
            if not launches:
                raise RuntimeError(f"{pair.raw.name} did not launch a TileLang kernel")
            evidence["tilelang"] = {"launches": [asdict(entry) for entry in launches]}
            return result

        inspections["tilelang"] = inspect_tilelang
    if ascendc_candidate is not None:
        from ascendkernel.ascendc.runtime import capture_launches as ascendc_launches

        operations["ascendc"] = partial(ascendc_candidate, *pair.raw.inputs)

        def inspect_ascendc():
            with ascendc_launches() as launches:
                result = operations["ascendc"]()
            if not launches:
                raise RuntimeError(f"{pair.raw.name} did not launch an Ascend C kernel")
            evidence["ascendc"] = {"launches": [asdict(entry) for entry in launches]}
            return result

        inspections["ascendc"] = inspect_ascendc
    metrics = check_pair(pair, **inspections)
    for label, operation in operations.items():
        if distributed.is_initialized():
            distributed.barrier()
        torch.npu.synchronize(device)
        torch.npu.reset_peak_memory_stats(device)
        baseline = torch.npu.memory_allocated(device)
        latency = measure_latency(operation, device.type, warmup, iterations)
        measurements[label] = {
            "latency": asdict(latency),
            "peak_extra_bytes": torch.npu.max_memory_allocated(device) - baseline,
            "accuracy": [asdict(entry) for entry in metrics[label]],
        }
    for backend, details in evidence.items():
        measured = measurements[backend]
        measured.update(details)
        for baseline in operations:
            if baseline == backend:
                break
            measured[f"vs_{baseline}"] = [
                asdict(entry) for entry in metrics[f"{backend}_vs_{baseline}"]
            ]
            measured[f"speedup_vs_{baseline}"] = (
                measurements[baseline]["latency"]["p50_microseconds"]
                / measured["latency"]["p50_microseconds"]
            )
    return {
        "operator": pair.raw.name,
        "native_api": pair.api,
        "direction": pair.raw.direction,
        "inputs": [
            {
                "shape": list(t.shape),
                "stride": list(t.stride()),
                "device": str(t.device),
                "dtype": str(t.dtype),
            }
            for t in pair.raw.inputs
        ],
        **measurements,
        "vs_raw": [asdict(entry) for entry in metrics["vs_raw"]],
        "speedup": measurements["raw"]["latency"]["p50_microseconds"]
        / measurements["native"]["latency"]["p50_microseconds"],
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("local", "distributed"), default="local")
    parser.add_argument(
        "--profile", choices=("boundary", "standard"), default="standard"
    )
    parser.add_argument("--dtype", choices=DTYPES, nargs="+")
    parser.add_argument(
        "--operator", help="Run one named case for all applicable dtypes"
    )
    parser.add_argument(
        "--triton",
        action="store_true",
        help="Validate and time Triton-Ascend on the same inputs",
    )
    parser.add_argument(
        "--tilelang",
        action="store_true",
        help="Include both Triton and TileLang-Ascend for four-way comparison",
    )
    parser.add_argument(
        "--ascendc",
        action="store_true",
        help="Compare all five backends including Ascend C",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument(
        "--output", type=Path, help="JSONL file, one suffix per HCCL rank"
    )
    options = parser.parse_args()
    if options.ascendc:
        options.tilelang = True
    if options.tilelang:
        options.triton = True
    if options.warmup < 1 or options.iterations < 3:
        parser.error("require at least one warmup and three measured iterations")
    multi = options.suite == "distributed"
    if multi and ("LOCAL_RANK" not in os.environ or "float32" in (options.dtype or [])):
        parser.error("use torchrun and FP16 or BF16 for distributed operations")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        parser.error("torch_npu and an Ascend device are required")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]) if multi else 0)
    device = torch.device("npu", torch.npu.current_device())
    if multi:
        distributed.init_process_group("hccl")
    try:
        rank = distributed.get_rank() if multi else 0
        output = options.output
        if output is not None:
            if multi:
                output = output.with_name(f"{output.stem}-rank{rank}{output.suffix}")
            output.write_text("")
        toolkit = os.getenv("ASCEND_HOME_PATH")
        environment = {
            "mode": "eager",
            "device_name": torch.npu.get_device_name(device.index),
            "torch": torch.__version__,
            "torch_npu": version("torch_npu"),
            "cann": Path(toolkit).resolve().name if toolkit else None,
            "threads": torch.get_num_threads(),
            "seed": options.seed,
            "profile": options.profile,
            "suite": options.suite,
            "rank": rank,
            "world_size": distributed.get_world_size() if multi else 1,
        }
        if options.triton:
            from ascendkernel.triton.launch_metadata import triton_version
            from benchmarks.validation.triton import candidates

            environment.update(
                triton_ascend=version("triton-ascend"), triton_version=triton_version
            )
        if options.tilelang:
            from ascendkernel.tilelang.runtime import (
                environment as tilelang_environment,
            )
            from benchmarks.validation.tilelang import (
                candidates as tilelang_candidates,
            )

            environment.update(tilelang_environment())
        if options.ascendc:
            from ascendkernel.ascendc.runtime import environment as ascendc_environment
            from benchmarks.validation.ascendc import candidates as ascendc_candidates

            environment.update(ascendc_environment())
        generate = distributed_pairs if multi else local_pairs
        matched = False
        for dtype in options.dtype or (["float16", "bfloat16"] if multi else DTYPES):
            examples = Examples(
                device=device,
                dtype=DTYPES[dtype],
                seed=options.seed,
                boundary=options.profile == "boundary",
            )
            implementations = candidates(examples.dtype) if options.triton else {}
            tilelang_operations = (
                tilelang_candidates(examples.dtype) if options.tilelang else {}
            )
            ascendc_operations = (
                ascendc_candidates(examples.dtype) if options.ascendc else {}
            )
            for pair in generate(examples):
                if options.operator and options.operator != pair.raw.name:
                    continue
                matched = True
                candidate = implementations[pair.raw.name] if options.triton else None
                result = measure_pair(
                    pair,
                    options.warmup,
                    options.iterations,
                    triton_candidate=candidate,
                    ascendc_candidate=ascendc_operations[pair.raw.name]
                    if options.ascendc
                    else None,
                    tilelang_candidate=tilelang_operations[pair.raw.name]
                    if options.tilelang
                    else None,
                )
                line = json.dumps(
                    {**environment, "dtype": dtype, **result}, allow_nan=False
                )
                if output is None:
                    print(line, flush=True)
                else:
                    with output.open("a") as stream:
                        print(line, file=stream)
        if not matched:
            parser.error("no matching case in the requested suite, dtype and profile")
    finally:
        if multi:
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()
