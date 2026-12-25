"""Benchmark TopK routing and permute/unpermute after correctness checks."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.api.routing import moe_topk_route, routing_reference
from ascendkernel.triton import moe_token_permute, moe_token_unpermute
from benchmarks.validation.timing import measure_latency


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device=device).manual_seed(42)
    scores = torch.randn(
        (arguments.tokens, arguments.experts),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    weights, indices = moe_topk_route(scores, arguments.topk)
    expected_weights, expected_indices = routing_reference(scores, arguments.topk)
    torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(weights.cpu(), expected_weights, rtol=0, atol=0)
    hidden_states = torch.randn(
        (arguments.tokens, arguments.hidden),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    permuted, sorted_indices, counts = moe_token_permute(
        hidden_states, indices, arguments.experts
    )
    restored = moe_token_unpermute(
        permuted, sorted_indices, arguments.topk, weights.flatten()
    )
    expected = (
        hidden_states.unsqueeze(1) * weights.unsqueeze(-1).to(hidden_states.dtype)
    ).sum(dim=1)
    torch.testing.assert_close(restored, expected, rtol=2e-2, atol=2e-2)
    routing_latency = measure_latency(
        lambda: moe_topk_route(scores, arguments.topk), "npu"
    )
    permute_latency = measure_latency(
        lambda: moe_token_unpermute(
            *moe_token_permute(hidden_states, indices, arguments.experts)[:2],
            arguments.topk,
            weights.flatten(),
        ),
        "npu",
    )
    payload = {
        "seed": 42,
        "tokens": arguments.tokens,
        "experts": arguments.experts,
        "hidden_size": arguments.hidden,
        "topk": arguments.topk,
        "routing": asdict(routing_latency),
        "permute_unpermute": asdict(permute_latency),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
