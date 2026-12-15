"""Benchmark Sinkhorn normalization after independent gradient checks."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.triton.mhc import sinkhorn, sinkhorn_reference
from validation.benchmark import measure_latency
from validation.comparator import NumericalTolerance, assert_numerically_close

SINKHORN_FP32_TOLERANCE = NumericalTolerance(
    version=1,
    relative_l2_max=1e-5,
    cosine_min=0.99999,
    max_absolute_error_max=1e-4,
    p99_absolute_error_max=1e-5,
    rtol=1e-4,
    atol=1e-5,
    epsilon=1e-12,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cann", "native"), required=True)
    parser.add_argument("--matrices", type=int, default=128)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--sinkhorn-iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device=device).manual_seed(42)
    logits = torch.randn(
        (arguments.matrices, arguments.rows, arguments.columns),
        dtype=torch.float32,
        device=device,
        generator=generator,
    ).requires_grad_()
    output_gradient = torch.randn(
        logits.shape, dtype=torch.float32, device=device, generator=generator
    )
    operation = (
        sinkhorn
        if arguments.backend == "native"
        else lambda tensor, iterations, epsilon: sinkhorn_reference(
            tensor, iterations, epsilon
        )
    )
    output = operation(logits, arguments.sinkhorn_iterations, 1e-6)
    gradient = torch.autograd.grad(output, logits, output_gradient)[0]
    reference_logits = logits.detach().cpu().double().requires_grad_()
    reference_output = sinkhorn_reference(
        reference_logits, arguments.sinkhorn_iterations, 1e-6
    )
    reference_gradient = torch.autograd.grad(
        reference_output, reference_logits, output_gradient.cpu().double()
    )[0]
    torch.npu.synchronize()
    correctness = assert_numerically_close(
        output, reference_output.detach().float(), SINKHORN_FP32_TOLERANCE
    )
    gradient_correctness = assert_numerically_close(
        gradient, reference_gradient.float(), SINKHORN_FP32_TOLERANCE
    )
    forward_latency = measure_latency(
        lambda: operation(logits, arguments.sinkhorn_iterations, 1e-6),
        "npu",
        arguments.warmup,
        arguments.iterations,
    )

    def forward_and_backward() -> torch.Tensor:
        current_output = operation(logits, arguments.sinkhorn_iterations, 1e-6)
        return torch.autograd.grad(current_output, logits, output_gradient)[0]

    forward_backward_latency = measure_latency(
        forward_and_backward, "npu", arguments.warmup, arguments.iterations
    )
    payload = {
        "operator": "sinkhorn",
        "backend_requested": arguments.backend,
        "backend_actual": arguments.backend,
        "matrix_count": arguments.matrices,
        "rows": arguments.rows,
        "columns": arguments.columns,
        "sinkhorn_iterations": arguments.sinkhorn_iterations,
        "dtype": "float32",
        "seed": 42,
        "correctness": asdict(correctness),
        "gradient_correctness": asdict(gradient_correctness),
        "forward_latency": asdict(forward_latency),
        "forward_backward_latency": asdict(forward_backward_latency),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
