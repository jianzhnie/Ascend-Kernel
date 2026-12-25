"""Benchmark Mini MoE after independent forward and parameter-gradient checks."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.api.mini_moe import MiniMoeConfig, MiniMoeTransformer
from benchmarks.validation.comparator import assert_numerically_close
from benchmarks.validation.timing import measure_latency
from benchmarks.validation.tolerances import BF16_MOE_V1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cann", "native"), required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.manual_seed(42)
    config = MiniMoeConfig()
    reference_model = MiniMoeTransformer(config, backend="reference")
    model = MiniMoeTransformer(config, backend=arguments.backend).to(device)
    model.load_state_dict(reference_model.state_dict())
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
    device_input_ids = input_ids.to(device)
    reference_loss = reference_model(input_ids).float().sum()
    reference_gradients = torch.autograd.grad(
        reference_loss, tuple(reference_model.parameters())
    )
    loss = model(device_input_ids).float().sum()
    parameters = tuple(model.parameters())
    gradients = torch.autograd.grad(loss, parameters)
    torch.npu.synchronize()
    tolerance = BF16_MOE_V1
    loss_metrics = assert_numerically_close(loss, reference_loss, tolerance)
    gradient_metrics = []
    for (name, _), gradient, reference_gradient in zip(
        model.named_parameters(), gradients, reference_gradients, strict=True
    ):
        metrics = assert_numerically_close(gradient, reference_gradient, tolerance)
        gradient_metrics.append({"parameter": name, **asdict(metrics)})

    forward_latency = measure_latency(
        lambda: model(device_input_ids),
        "npu",
        arguments.warmup,
        arguments.iterations,
    )

    def forward_and_backward() -> torch.Tensor:
        current_loss = model(device_input_ids).float().sum()
        return torch.autograd.grad(current_loss, parameters)[0]

    forward_backward_latency = measure_latency(
        forward_and_backward, "npu", arguments.warmup, arguments.iterations
    )
    payload = {
        "operator": "mini_moe_training_step_without_optimizer",
        "backend_requested": arguments.backend,
        "backend_actual": arguments.backend,
        "config": asdict(config),
        "input_shape": list(input_ids.shape),
        "storage_dtype": "bfloat16",
        "parameter_dtype": "float32",
        "seed": 42,
        "loss_function": "output_float32_sum",
        "device": torch.npu.get_device_name(device),
        "torch_version": torch.__version__,
        "loss_correctness": asdict(loss_metrics),
        "gradient_correctness": gradient_metrics,
        "forward_latency": asdict(forward_latency),
        "forward_backward_latency": asdict(forward_backward_latency),
        "scope": "test adapter; CANN attention/routing, no distributed EP or KV cache",
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
