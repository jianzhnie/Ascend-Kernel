"""Benchmark unified BF16 GEMM after independent correctness checks."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.api.gemm import gemm
from benchmarks.validation.comparator import assert_numerically_close
from benchmarks.validation.inputs import make_gemm_inputs
from benchmarks.validation.timing import measure_latency
from benchmarks.validation.tolerances import BF16_GEMM_V2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cann", "native"), required=True)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--columns", type=int, default=256)
    parser.add_argument("--reduction", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    input_tensor, weight = make_gemm_inputs(
        arguments.rows,
        arguments.columns,
        arguments.reduction,
        torch.bfloat16,
        device,
        42,
    )
    output = gemm(input_tensor, weight, backend=arguments.backend, strict=True)
    reference = (input_tensor.cpu().double() @ weight.cpu().double().T).bfloat16()
    metrics = assert_numerically_close(output, reference, BF16_GEMM_V2)
    statistics = measure_latency(
        lambda: gemm(input_tensor, weight, backend=arguments.backend, strict=True),
        "npu",
        arguments.warmup,
        arguments.iterations,
    )
    payload = {
        "operator": "dense_gemm",
        "backend_requested": arguments.backend,
        "backend_actual": arguments.backend,
        "shape": [arguments.rows, arguments.columns, arguments.reduction],
        "dtype": "bfloat16",
        "layout": "contiguous row-major; weight transposed by contract",
        "seed": 42,
        "correctness": asdict(metrics),
        "latency": asdict(statistics),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
