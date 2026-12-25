"""Benchmark CANN DeepSelect baselines after exact index validation."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from ascendkernel.api.deep_select import deep_select_topk
from benchmarks.validation.timing import measure_latency


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--vocabulary", type=int, default=2048)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device=device).manual_seed(42)
    payload = {
        "seed": 42,
        "batch": arguments.batch,
        "vocabulary": arguments.vocabulary,
        "topk": arguments.topk,
    }
    for dtype_name, dtype, indices_type in (
        ("bf16", torch.bfloat16, torch.int32),
        ("fp32", torch.float32, torch.int64),
    ):
        input_tensor = torch.randn(
            (arguments.batch, arguments.vocabulary),
            dtype=dtype,
            device=device,
            generator=generator,
        )
        end = torch.full(
            (arguments.batch,),
            arguments.vocabulary // 2,
            dtype=torch.int32,
            device=device,
        )
        values, indices = deep_select_topk(
            input_tensor,
            arguments.topk,
            end=end,
            indices_type=indices_type,
            sorted=dtype == torch.float32,
        )
        expected_values, expected_indices = deep_select_topk(
            input_tensor.cpu(),
            arguments.topk,
            end=end.cpu(),
            indices_type=indices_type,
            sorted=dtype == torch.float32,
            backend="reference",
        )
        torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
        native_values, native_indices = deep_select_topk(
            input_tensor,
            arguments.topk,
            end=end,
            indices_type=indices_type,
            sorted=dtype == torch.float32,
            backend="native",
            block_size=256,
        )
        torch.testing.assert_close(
            native_indices.cpu(), expected_indices, rtol=0, atol=0
        )
        torch.testing.assert_close(native_values.cpu(), expected_values, rtol=0, atol=0)
        statistics = measure_latency(
            partial(
                deep_select_topk,
                input_tensor,
                arguments.topk,
                end=end,
                indices_type=indices_type,
                sorted=dtype == torch.float32,
            ),
            "npu",
        )
        native_statistics = measure_latency(
            partial(
                deep_select_topk,
                input_tensor,
                arguments.topk,
                end=end,
                indices_type=indices_type,
                sorted=dtype == torch.float32,
                backend="native",
                block_size=256,
            ),
            "npu",
        )
        payload[dtype_name] = {
            "cann": asdict(statistics),
            "native": asdict(native_statistics),
        }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
