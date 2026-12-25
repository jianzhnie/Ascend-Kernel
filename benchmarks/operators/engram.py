"""Benchmark CANN Engram lookup after repeated-index validation."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.api.engram import engram_lookup
from benchmarks.validation.timing import measure_latency


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cann", "native"), default="cann")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--indices", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device=device).manual_seed(42)
    table = torch.randn(
        (arguments.rows, arguments.hidden),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    indices = torch.randint(
        0,
        arguments.rows,
        (arguments.indices,),
        dtype=torch.int64,
        device=device,
        generator=generator,
    )
    actual = engram_lookup(table, indices, backend=arguments.backend)
    expected = engram_lookup(table, indices, backend="reference").to(device)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    statistics = measure_latency(
        lambda: engram_lookup(table, indices, backend=arguments.backend), "npu"
    )
    payload = {
        "operator": "engram_lookup",
        "backend": arguments.backend,
        "rows": arguments.rows,
        "hidden_size": arguments.hidden,
        "index_count": arguments.indices,
        "seed": 42,
        "latency": asdict(statistics),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
