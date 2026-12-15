"""Measure differentiable AllReduce-GEMM overlap on HCCL ranks."""

import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.distributed.communication import (
    all_reduce_gemm_overlap,
    all_reduce_gemm_overlap_train,
    destroy_process_group,
    initialize_process_group,
    rank_environment,
)
from validation.benchmark import measure_latency


def main() -> int:
    rank, world_size, local_rank = rank_environment()
    initialize_process_group(rank, world_size, local_rank)
    device = torch.device("npu", local_rank)
    generator = torch.Generator(device=device).manual_seed(42)
    left = torch.randn(
        (128, 256), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    right = torch.randn(
        (256, 128), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    output_gradient = torch.randn(
        (128, 128), dtype=torch.bfloat16, device=device, generator=generator
    )
    forward_latency = measure_latency(
        lambda: all_reduce_gemm_overlap(left.detach(), right.detach(), 2),
        "npu",
        warmup_iterations=5,
        measured_iterations=20,
    )

    def forward_and_backward() -> torch.Tensor:
        output = all_reduce_gemm_overlap_train(left, right, 2)
        return torch.autograd.grad(output, (left, right), output_gradient)[0]

    forward_backward_latency = measure_latency(
        forward_and_backward, "npu", warmup_iterations=5, measured_iterations=20
    )
    if rank == 0:
        payload = {
            "operator": "all_reduce_gemm_overlap",
            "world_size": world_size,
            "left_shape": [128, 256],
            "right_shape": [256, 128],
            "chunk_count": 2,
            "forward_latency": asdict(forward_latency),
            "forward_backward_latency": asdict(forward_backward_latency),
        }
        output_path = Path("reports/T40/overlap_benchmark.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n")
    destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
