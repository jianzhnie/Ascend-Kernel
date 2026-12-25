"""Benchmark Score-TopK-Sparse MLA after independent FP64 validation."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from ascendkernel.api.dsa import lightning_indexer_sparse_mla
from benchmarks.validation.timing import measure_latency


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--sequence", type=int, default=32)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--pool", type=int, default=512)
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device=device).manual_seed(42)
    query = torch.randn(
        (arguments.batch, arguments.sequence, arguments.heads, arguments.dimension),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    latent_key = torch.randn(
        (arguments.batch, arguments.pool, 1, arguments.dimension),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    latent_value = torch.randn(
        (arguments.batch, arguments.pool, 1, arguments.dimension),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    weights = torch.randn(
        (arguments.batch, arguments.sequence, arguments.heads),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    expected_output, expected_scores, expected_indices = lightning_indexer_sparse_mla(
        query.cpu(),
        latent_key.cpu(),
        latent_value.cpu(),
        weights.cpu(),
        arguments.topk,
        backend="reference",
    )
    payload = {
        "operator": "lightning_indexer_sparse_mla",
        "composition": (
            "score, selection and sparse attention kernels; not single-kernel fusion"
        ),
        "shape": [
            arguments.batch,
            arguments.sequence,
            arguments.heads,
            arguments.dimension,
        ],
        "pool_length": arguments.pool,
        "topk": arguments.topk,
        "storage_dtype": "bfloat16",
        "score_dtype": "float32",
        "seed": 42,
    }
    for backend in ("cann", "native"):
        output, scores, indices = lightning_indexer_sparse_mla(
            query, latent_key, latent_value, weights, arguments.topk, backend=backend
        )
        torch.npu.synchronize()
        torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
        torch.testing.assert_close(
            scores.cpu().double(), expected_scores, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            output.cpu().double(), expected_output, rtol=2e-2, atol=2e-2
        )
        statistics = measure_latency(
            partial(
                lightning_indexer_sparse_mla,
                query,
                latent_key,
                latent_value,
                weights,
                arguments.topk,
                backend=backend,
            ),
            "npu",
        )
        payload[backend] = asdict(statistics)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
