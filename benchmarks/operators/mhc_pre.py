"""Benchmark CANN mHC preprocessing after independent gradient checks."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.triton.mhc import mhc_pre_sinkhorn_premix
from benchmarks.validation.comparator import assert_numerically_close
from benchmarks.validation.timing import measure_latency
from benchmarks.validation.tolerances import FP32_MHC_V1


def mhc_pre_reference(
    hidden_states: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    premix: torch.Tensor,
    stream_count: int,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    flattened = hidden_states.flatten(-2)
    inverse_rms = torch.rsqrt(flattened.square().mean(-1, keepdim=True) + 1e-6)
    mixes = torch.nn.functional.linear(flattened, phi) * inverse_rms
    pre_weight, post_weight, combine_weight = mixes.split(
        [stream_count, stream_count, stream_count * stream_count], dim=-1
    )
    pre_bias, post_bias, combine_bias = bias.split(
        [stream_count, stream_count, stream_count * stream_count], dim=-1
    )
    pre_scale, post_scale, combine_scale = alpha.unbind(0)
    pre = torch.sigmoid(pre_weight * pre_scale + pre_bias) + 1e-6
    post = 2 * torch.sigmoid(post_weight * post_scale + post_bias)
    combine_logits = combine_weight.view(
        *combine_weight.shape[:-1], stream_count, stream_count
    )
    combine_logits = combine_logits * combine_scale + combine_bias.view(
        stream_count, stream_count
    )
    combine = torch.softmax(combine_logits, dim=-1) + 1e-6
    combine = combine / (combine.sum(dim=-2, keepdim=True) + 1e-6)
    for _ in range(iterations - 1):
        combine = combine / (combine.sum(dim=-1, keepdim=True) + 1e-6)
        combine = combine / (combine.sum(dim=-2, keepdim=True) + 1e-6)
    collapsed = (premix.unsqueeze(-1) * hidden_states).sum(-2)
    return collapsed, post, combine, pre


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer", type=int, default=6)
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--sinkhorn-iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device=device).manual_seed(42)
    coefficient_count = 2 * arguments.streams + arguments.streams**2
    shapes = (
        (arguments.outer, arguments.streams, arguments.hidden),
        (coefficient_count, arguments.streams * arguments.hidden),
        (3,),
        (coefficient_count,),
        (arguments.outer, arguments.streams),
    )
    inputs = tuple(
        torch.randn(
            shape, dtype=torch.float32, device=device, generator=generator
        ).requires_grad_()
        for shape in shapes
    )
    outputs = mhc_pre_sinkhorn_premix(
        *inputs, hc_mult=arguments.streams, iterations=arguments.sinkhorn_iterations
    )
    output_gradients = tuple(
        torch.randn(
            output.shape, dtype=torch.float32, device=device, generator=generator
        )
        for output in outputs
    )
    gradients = torch.autograd.grad(outputs, inputs, output_gradients)
    reference_inputs = tuple(
        tensor.detach().cpu().double().requires_grad_() for tensor in inputs
    )
    reference_outputs = mhc_pre_reference(
        *reference_inputs, arguments.streams, arguments.sinkhorn_iterations
    )
    reference_gradients = torch.autograd.grad(
        reference_outputs,
        reference_inputs,
        tuple(gradient.cpu().double() for gradient in output_gradients),
    )
    torch.npu.synchronize()
    output_names = ("collapsed", "post", "combine", "pre")
    correctness = [
        {
            "output": name,
            **asdict(
                assert_numerically_close(
                    output, reference_output.detach().float(), FP32_MHC_V1
                )
            ),
        }
        for name, output, reference_output in zip(
            output_names, outputs, reference_outputs, strict=True
        )
    ]
    gradient_correctness = [
        {
            "parameter": name,
            **asdict(
                assert_numerically_close(
                    gradient, reference_gradient.float(), FP32_MHC_V1
                )
            ),
        }
        for name, gradient, reference_gradient in zip(
            ("hidden_states", "phi", "alpha", "bias", "premix"),
            gradients,
            reference_gradients,
            strict=True,
        )
    ]
    forward_latency = measure_latency(
        lambda: mhc_pre_sinkhorn_premix(
            *inputs, hc_mult=arguments.streams, iterations=arguments.sinkhorn_iterations
        ),
        "npu",
        arguments.warmup,
        arguments.iterations,
    )

    def forward_and_backward() -> torch.Tensor:
        current_outputs = mhc_pre_sinkhorn_premix(
            *inputs, hc_mult=arguments.streams, iterations=arguments.sinkhorn_iterations
        )
        return torch.autograd.grad(current_outputs, inputs, output_gradients)[0]

    forward_backward_latency = measure_latency(
        forward_and_backward, "npu", arguments.warmup, arguments.iterations
    )
    payload = {
        "operator": "mhc_pre_sinkhorn_premix",
        "backend_requested": "cann",
        "backend_actual": "cann",
        "outer_count": arguments.outer,
        "stream_count": arguments.streams,
        "hidden_size": arguments.hidden,
        "sinkhorn_iterations": arguments.sinkhorn_iterations,
        "dtype": "float32",
        "seed": 42,
        "correctness": correctness,
        "gradient_correctness": gradient_correctness,
        "forward_latency": asdict(forward_latency),
        "forward_backward_latency": asdict(forward_backward_latency),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
