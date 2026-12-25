"""Benchmark masked M-grouped BF16 GEMM after gradient validation."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.api.masked_grouped_gemm import masked_grouped_gemm
from benchmarks.validation.comparator import assert_numerically_close
from benchmarks.validation.timing import measure_latency
from benchmarks.validation.tolerances import BF16_GEMM_V2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-sizes", type=int, nargs="+", default=[32, 0, 96, 32])
    parser.add_argument("--maximum-rows", type=int, default=128)
    parser.add_argument("--columns", type=int, default=256)
    parser.add_argument("--reduction", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device=device).manual_seed(42)
    input_tensor = torch.randn(
        (len(arguments.group_sizes), arguments.maximum_rows, arguments.reduction),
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
    output_gradient = torch.randn(
        (len(arguments.group_sizes), arguments.maximum_rows, arguments.columns),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    valid_rows = torch.arange(arguments.maximum_rows).unsqueeze(
        0
    ) < group_sizes.unsqueeze(1)
    masked_input = torch.where(
        valid_rows.unsqueeze(-1),
        input_tensor.detach().cpu(),
        torch.zeros_like(input_tensor.cpu()),
    )
    tolerance = BF16_GEMM_V2
    payload = {
        "operator": "masked_grouped_gemm",
        "group_sizes": arguments.group_sizes,
        "maximum_rows": arguments.maximum_rows,
        "columns": arguments.columns,
        "reduction": arguments.reduction,
        "dtype": "bfloat16",
        "seed": 42,
    }
    for backend in ("cann", "native"):
        output = masked_grouped_gemm(
            input_tensor, weight, group_sizes, backend=backend, strict=True
        )
        input_gradient, weight_gradient = torch.autograd.grad(
            output, (input_tensor, weight), output_gradient
        )
        reference_outputs = []
        reference_input_gradients = []
        reference_weight_gradients = []
        for expert_index in range(len(arguments.group_sizes)):
            expert_input = masked_input[expert_index].double()
            expert_weight = weight.detach().cpu()[expert_index].double()
            expert_gradient = torch.where(
                valid_rows[expert_index].unsqueeze(-1),
                output_gradient.cpu()[expert_index],
                torch.zeros_like(output_gradient.cpu()[expert_index]),
            ).double()
            reference_outputs.append(expert_input @ expert_weight.T)
            reference_input_gradients.append(expert_gradient @ expert_weight)
            reference_weight_gradients.append(expert_gradient.T @ expert_input)
        reference_output = torch.stack(reference_outputs).bfloat16()
        reference_output = torch.where(
            valid_rows.unsqueeze(-1),
            reference_output,
            torch.zeros_like(reference_output),
        )
        output_metrics = assert_numerically_close(output, reference_output, tolerance)
        input_metrics = assert_numerically_close(
            input_gradient, torch.stack(reference_input_gradients).bfloat16(), tolerance
        )
        weight_metrics = assert_numerically_close(
            weight_gradient,
            torch.stack(reference_weight_gradients).bfloat16(),
            tolerance,
        )
        forward_latency = measure_latency(
            lambda backend_name=backend: masked_grouped_gemm(
                input_tensor.detach(),
                weight.detach(),
                group_sizes,
                backend=backend_name,
                strict=True,
            ),
            "npu",
        )

        def forward_and_backward(backend_name=backend) -> torch.Tensor:
            result = masked_grouped_gemm(
                input_tensor, weight, group_sizes, backend=backend_name, strict=True
            )
            return torch.autograd.grad(result, (input_tensor, weight), output_gradient)[
                0
            ]

        forward_backward_latency = measure_latency(forward_and_backward, "npu", 10, 50)
        payload[backend] = {
            "correctness": asdict(output_metrics),
            "input_gradient_correctness": asdict(input_metrics),
            "weight_gradient_correctness": asdict(weight_metrics),
            "forward_latency": asdict(forward_latency),
            "forward_backward_latency": asdict(forward_backward_latency),
            "effective_forward_flops": (
                2 * sum(arguments.group_sizes) * arguments.columns * arguments.reduction
            ),
        }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
