"""Benchmark mHC mixing after independent forward and gradient checks."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.triton.mhc import mhc_post
from validation.benchmark import measure_latency
from validation.comparator import NumericalTolerance, assert_numerically_close

MHC_FP32_TOLERANCE = NumericalTolerance(
    version=1,
    relative_l2_max=1e-5,
    cosine_min=0.99999,
    max_absolute_error_max=1e-4,
    p99_absolute_error_max=1e-5,
    rtol=1e-4,
    atol=1e-5,
    epsilon=1e-12,
)


def mhc_post_cann(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    combine: torch.Tensor,
) -> torch.Tensor:
    return post.unsqueeze(-1) * hidden_states.unsqueeze(-2) + torch.einsum(
        "...io,...id->...od", combine, residual
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cann", "native"), required=True)
    parser.add_argument("--outer", type=int, default=128)
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device=device).manual_seed(42)
    shapes = (
        (arguments.outer, arguments.hidden),
        (arguments.outer, arguments.streams, arguments.hidden),
        (arguments.outer, arguments.streams),
        (arguments.outer, arguments.streams, arguments.streams),
    )
    inputs = tuple(
        torch.randn(
            shape, dtype=torch.float32, device=device, generator=generator
        ).requires_grad_()
        for shape in shapes
    )
    output_gradient = torch.randn(
        (arguments.outer, arguments.streams, arguments.hidden),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    operation = mhc_post if arguments.backend == "native" else mhc_post_cann
    output = operation(*inputs)
    gradients = torch.autograd.grad(output, inputs, output_gradient)
    reference_inputs = tuple(
        tensor.detach().cpu().double().requires_grad_() for tensor in inputs
    )
    reference_output = mhc_post_cann(*reference_inputs)
    reference_gradients = torch.autograd.grad(
        reference_output, reference_inputs, output_gradient.cpu().double()
    )
    torch.npu.synchronize()
    correctness = assert_numerically_close(
        output, reference_output.detach().float(), MHC_FP32_TOLERANCE
    )
    gradient_correctness = [
        {
            "parameter": name,
            **asdict(
                assert_numerically_close(
                    gradient, reference_gradient.float(), MHC_FP32_TOLERANCE
                )
            ),
        }
        for name, gradient, reference_gradient in zip(
            ("hidden_states", "residual", "post", "combine"),
            gradients,
            reference_gradients,
            strict=True,
        )
    ]
    forward_latency = measure_latency(
        lambda: operation(*inputs), "npu", arguments.warmup, arguments.iterations
    )

    def forward_and_backward() -> torch.Tensor:
        return torch.autograd.grad(operation(*inputs), inputs, output_gradient)[0]

    forward_backward_latency = measure_latency(
        forward_and_backward, "npu", arguments.warmup, arguments.iterations
    )
    payload = {
        "operator": "mhc_post",
        "backend_requested": arguments.backend,
        "backend_actual": arguments.backend,
        "outer_count": arguments.outer,
        "stream_count": arguments.streams,
        "hidden_size": arguments.hidden,
        "dtype": "float32",
        "seed": 42,
        "correctness": asdict(correctness),
        "gradient_correctness": gradient_correctness,
        "forward_latency": asdict(forward_latency),
        "forward_backward_latency": asdict(forward_backward_latency),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
