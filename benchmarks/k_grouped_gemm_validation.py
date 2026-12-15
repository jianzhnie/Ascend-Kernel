"""Benchmark K-grouped BF16 GEMM after independent gradient validation."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.api.k_grouped_gemm import k_grouped_gemm
from validation.benchmark import measure_latency
from validation.comparator import assert_numerically_close, load_tolerance
from validation.gemm import BF16_LARGE_K_V1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-sizes", type=int, nargs="+", default=[64, 0, 128, 64])
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--columns", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device=device).manual_seed(42)
    input_tensor = torch.randn(
        (arguments.rows, sum(arguments.group_sizes)),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ).requires_grad_()
    weight = torch.randn(
        (len(arguments.group_sizes), max(arguments.group_sizes), arguments.columns),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ).requires_grad_()
    group_sizes = torch.tensor(arguments.group_sizes, dtype=torch.int64)
    output_gradient = torch.randn(
        (len(arguments.group_sizes), arguments.rows, arguments.columns),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    tolerance = (
        BF16_LARGE_K_V1
        if max(arguments.group_sizes) >= 512
        else load_tolerance(Path("configs/tolerances/bf16_gemm_v2.json"))
    )
    payload = {
        "operator": "k_grouped_gemm",
        "group_sizes": arguments.group_sizes,
        "rows": arguments.rows,
        "columns": arguments.columns,
        "weight_layout": "padded [experts,max_K,N]; dW zero-filled beyond K_e",
        "dtype": "bfloat16",
        "seed": 42,
        "tolerance": (
            "BF16_LARGE_K_V1" if max(arguments.group_sizes) >= 512 else "bf16_gemm_v2"
        ),
    }
    for backend in ("cann", "native"):
        output = k_grouped_gemm(
            input_tensor, weight, group_sizes, backend=backend, strict=True
        )
        input_gradient, weight_gradient = torch.autograd.grad(
            output, (input_tensor, weight), output_gradient
        )
        reference_outputs = []
        reference_input_gradients = []
        reference_weight = torch.zeros_like(weight.detach().cpu())
        column_start = 0
        for expert_index, column_count in enumerate(arguments.group_sizes):
            column_end = column_start + column_count
            expert_input = (
                input_tensor.detach().cpu()[:, column_start:column_end].double()
            )
            expert_weight = weight.detach().cpu()[expert_index, :column_count].double()
            expert_gradient = output_gradient.cpu()[expert_index].double()
            reference_outputs.append(expert_input @ expert_weight)
            reference_input_gradients.append(expert_gradient @ expert_weight.T)
            reference_weight[expert_index, :column_count] = (
                expert_input.T @ expert_gradient
            )
            column_start = column_end
        output_metrics = assert_numerically_close(
            output, torch.stack(reference_outputs).bfloat16(), tolerance
        )
        input_metrics = assert_numerically_close(
            input_gradient,
            torch.cat(reference_input_gradients, dim=1).bfloat16(),
            tolerance,
        )
        weight_metrics = assert_numerically_close(
            weight_gradient, reference_weight.bfloat16(), tolerance
        )
        forward_latency = measure_latency(
            lambda backend_name=backend: k_grouped_gemm(
                input_tensor.detach(),
                weight.detach(),
                group_sizes,
                backend=backend_name,
                strict=True,
            ),
            "npu",
        )

        def forward_and_backward(backend_name=backend) -> torch.Tensor:
            result = k_grouped_gemm(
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
                2 * arguments.rows * arguments.columns * sum(arguments.group_sizes)
            ),
        }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
