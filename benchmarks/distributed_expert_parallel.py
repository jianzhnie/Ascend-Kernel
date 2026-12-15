"""Synchronized HCCL dispatch/combine benchmark through the public API."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.distributed.communication import (
    destroy_process_group,
    initialize_process_group,
    rank_environment,
)
from ascendkernel.distributed.expert_parallel import (
    distributed_combine,
    distributed_dispatch,
)
from validation.benchmark import measure_latency


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    rank, world_size, local_rank = rank_environment()
    initialize_process_group(rank, world_size, local_rank)
    device = torch.device("npu", local_rank)
    generator = torch.Generator(device=device).manual_seed(42)
    input_tensor = torch.randn(
        (arguments.tokens, arguments.hidden),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ).requires_grad_()
    expert_count = 4 * world_size
    expert_indices = torch.randint(
        0,
        expert_count,
        (arguments.tokens, 2),
        dtype=torch.int64,
        device=device,
        generator=generator,
    )
    routing_weights = torch.rand(
        (arguments.tokens, 2), device=device, generator=generator, requires_grad=True
    )

    def forward() -> torch.Tensor:
        expanded, layout = distributed_dispatch(
            input_tensor, expert_indices, routing_weights, expert_count
        )
        return distributed_combine(expanded, routing_weights, layout)

    output = forward()
    if not torch.isfinite(output).all():
        raise RuntimeError("non-finite distributed combine output")
    statistics = measure_latency(
        forward, "npu", warmup_iterations=5, measured_iterations=20
    )
    output_gradient = torch.randn(
        output.shape, dtype=output.dtype, device=device, generator=generator
    )

    def forward_and_backward() -> torch.Tensor:
        combined = forward()
        return torch.autograd.grad(
            combined, (input_tensor, routing_weights), output_gradient
        )[0]

    backward_statistics = measure_latency(
        forward_and_backward, "npu", warmup_iterations=5, measured_iterations=20
    )
    if rank == 0:
        payload = {
            "operator": "distributed_dispatch_combine",
            "backend_requested": "cann_hccl",
            "backend_actual": "cann_hccl",
            "world_size": world_size,
            "tokens_per_rank": arguments.tokens,
            "hidden_size": arguments.hidden,
            "expert_count": expert_count,
            "topk": 2,
            "seed": 42,
            "latency": asdict(statistics),
            "forward_backward_latency": asdict(backward_statistics),
        }
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
