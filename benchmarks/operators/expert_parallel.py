"""Benchmark the public CANN dispatch/combine routing path after validation."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.api.expert_parallel import build_assignments, combine, dispatch
from benchmarks.validation.timing import measure_latency


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device=device).manual_seed(42)
    input_tensor = torch.randn(
        (arguments.tokens, arguments.hidden),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    expert_indices = torch.randint(
        0,
        arguments.experts,
        (arguments.tokens, arguments.topk),
        dtype=torch.int64,
        device=device,
        generator=generator,
    )
    routing_weights = torch.rand(
        (arguments.tokens, arguments.topk), device=device, generator=generator
    )
    assignments = build_assignments(expert_indices)
    expanded = dispatch(
        input_tensor, expert_indices, routing_weights, arguments.experts, "cann"
    )[0]
    output = combine(
        expanded, expert_indices, routing_weights, assignments, backend="cann"
    )
    torch.npu.synchronize()
    if not torch.isfinite(output).all():
        raise RuntimeError("non-finite combine output")
    statistics = measure_latency(
        lambda: combine(
            dispatch(
                input_tensor,
                expert_indices,
                routing_weights,
                arguments.experts,
                "cann",
            )[0],
            expert_indices,
            routing_weights,
            assignments,
            backend="cann",
        ),
        "npu",
    )
    payload = {
        "operator": "local_dispatch_combine",
        "backend_requested": "cann",
        "backend_actual": "cann",
        "shape": [arguments.tokens, arguments.hidden],
        "expert_count": arguments.experts,
        "topk": arguments.topk,
        "seed": 42,
        "latency": asdict(statistics),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
