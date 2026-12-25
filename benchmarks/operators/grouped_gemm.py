"""Benchmark BF16 grouped GEMM after independent forward and gradient checks."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.api.grouped_gemm import grouped_gemm
from benchmarks.validation.comparator import assert_numerically_close
from benchmarks.validation.timing import measure_latency
from benchmarks.validation.tolerances import BF16_GEMM_V2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cann", "native"), required=True)
    parser.add_argument("--group-sizes", type=int, nargs="+", default=[64, 0, 128, 64])
    parser.add_argument("--columns", type=int, default=256)
    parser.add_argument("--reduction", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device=device).manual_seed(42)
    input_tensor = torch.randn(
        (sum(arguments.group_sizes), arguments.reduction),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ).requires_grad_()
    weight = torch.randn(
        (len(arguments.group_sizes), arguments.columns, arguments.reduction),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ).requires_grad_()
    group_sizes = torch.tensor(arguments.group_sizes, dtype=torch.int64)
    output = grouped_gemm(
        input_tensor, weight, group_sizes, backend=arguments.backend, strict=True
    )
    output_gradient = torch.randn(
        output.shape, dtype=torch.bfloat16, device=device, generator=generator
    )
    tolerance = BF16_GEMM_V2
    reference_outputs = []
    row_start = 0
    for expert_index, row_count in enumerate(arguments.group_sizes):
        row_end = row_start + row_count
        reference_outputs.append(
            input_tensor.detach().cpu()[row_start:row_end].double()
            @ weight.detach().cpu()[expert_index].double().T
        )
        row_start = row_end
    metrics = assert_numerically_close(
        output, torch.cat(reference_outputs).bfloat16(), tolerance
    )
    forward_latency = measure_latency(
        lambda: grouped_gemm(
            input_tensor.detach(),
            weight.detach(),
            group_sizes,
            backend=arguments.backend,
            strict=True,
        ),
        "npu",
        arguments.warmup,
        arguments.iterations,
    )

    def forward_and_backward() -> torch.Tensor:
        result = grouped_gemm(
            input_tensor, weight, group_sizes, backend=arguments.backend, strict=True
        )
        return torch.autograd.grad(result, (input_tensor, weight), output_gradient)[0]

    input_gradient, weight_gradient = torch.autograd.grad(
        grouped_gemm(
            input_tensor, weight, group_sizes, backend=arguments.backend, strict=True
        ),
        (input_tensor, weight),
        output_gradient,
    )
    reference_input_gradients = []
    reference_weight_gradients = []
    row_start = 0
    for expert_index, row_count in enumerate(arguments.group_sizes):
        row_end = row_start + row_count
        expert_gradient = output_gradient.cpu()[row_start:row_end].double()
        expert_input = input_tensor.detach().cpu()[row_start:row_end].double()
        reference_input_gradients.append(
            expert_gradient @ weight.detach().cpu()[expert_index].double()
        )
        reference_weight_gradients.append(expert_gradient.T @ expert_input)
        row_start = row_end
    input_metrics = assert_numerically_close(
        input_gradient, torch.cat(reference_input_gradients).bfloat16(), tolerance
    )
    weight_metrics = assert_numerically_close(
        weight_gradient, torch.stack(reference_weight_gradients).bfloat16(), tolerance
    )
    backward_latency = measure_latency(
        forward_and_backward, "npu", arguments.warmup, arguments.iterations
    )
    effective_flops = (
        2 * sum(arguments.group_sizes) * arguments.columns * arguments.reduction
    )
    payload = {
        "operator": "m_grouped_gemm",
        "backend_requested": arguments.backend,
        "backend_actual": arguments.backend,
        "group_sizes": arguments.group_sizes,
        "shape_per_expert": [arguments.columns, arguments.reduction],
        "dtype": "bfloat16",
        "layout": "packed contiguous tokens and [experts,N,K] contiguous weights",
        "seed": 42,
        "correctness": asdict(metrics),
        "input_gradient_correctness": asdict(input_metrics),
        "weight_gradient_correctness": asdict(weight_metrics),
        "effective_forward_flops": effective_flops,
        "forward_latency": asdict(forward_latency),
        "forward_backward_latency": asdict(backward_latency),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
