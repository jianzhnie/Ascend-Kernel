"""Reproducible NPU benchmarks for public Triton kernels."""

import argparse
import statistics
import time
from typing import Protocol

import torch
import torch_npu

from ascendkernel.triton import (
    chunk_cross_entropy,
    flash_attention,
    gemm,
    grouped_gemm,
    lightning_indexer_score,
    mhc_post,
    rms_norm,
    rotary_position_embedding,
    sinkhorn,
    sparse_mla,
    swiglu,
)


class Operation(Protocol):
    def __call__(self) -> None: ...


def measure_milliseconds(
    operation: Operation, warmup_count: int, iteration_count: int
) -> float:
    for _ in range(warmup_count):
        operation()
    torch.npu.synchronize()
    elapsed_times = []
    for _ in range(iteration_count):
        start_time = time.perf_counter()
        operation()
        torch.npu.synchronize()
        elapsed_times.append((time.perf_counter() - start_time) * 1000)
    return statistics.median(elapsed_times)


def create_operations(name: str, dtype: torch.dtype) -> tuple[Operation, Operation]:
    generator = torch.Generator(device="npu").manual_seed(2026)
    if name == "gemm":
        left = torch.randn((1024, 1024), device="npu", dtype=dtype, generator=generator)
        right = torch.randn(
            (1024, 1024), device="npu", dtype=dtype, generator=generator
        )
        return lambda: gemm(left, right), lambda: torch.matmul(left, right)
    if name == "grouped_gemm":
        counts_list = [128] * 8
        left = torch.randn((1024, 512), device="npu", dtype=dtype, generator=generator)
        right = torch.randn(
            (8, 512, 512), device="npu", dtype=dtype, generator=generator
        )
        counts = torch.tensor(counts_list, device="npu", dtype=torch.int64)

        def reference() -> None:
            row_start = 0
            for group_index, row_count in enumerate(counts_list):
                torch.matmul(
                    left[row_start : row_start + row_count], right[group_index]
                )
                row_start += row_count

        return lambda: grouped_gemm(left, right, counts), reference
    if name == "flash_attention":
        query = torch.randn(
            (4, 512, 16, 64), device="npu", dtype=dtype, generator=generator
        )
        key = torch.randn(
            (4, 512, 16, 64), device="npu", dtype=dtype, generator=generator
        )
        value = torch.randn(
            (4, 512, 16, 64), device="npu", dtype=dtype, generator=generator
        )

        def reference() -> None:
            torch.nn.functional.scaled_dot_product_attention(
                query.permute(0, 2, 1, 3),
                key.permute(0, 2, 1, 3),
                value.permute(0, 2, 1, 3),
                is_causal=True,
            )

        return lambda: flash_attention(query, key, value, is_causal=True), reference
    if name == "rms_norm":
        hidden_states = torch.randn(
            (4096, 1024), device="npu", dtype=dtype, generator=generator
        )
        weight = torch.randn((1024,), device="npu", dtype=dtype, generator=generator)

        def reference() -> None:
            states_float = hidden_states.float()
            normalized = states_float * torch.rsqrt(
                states_float.square().mean(-1, keepdim=True) + 1e-6
            )
            (normalized * weight.float()).to(dtype).numel()

        return lambda: rms_norm(hidden_states, weight), reference
    if name == "swiglu":
        hidden_states = torch.randn(
            (4096, 2048), device="npu", dtype=dtype, generator=generator
        )

        def reference() -> None:
            values, gates = hidden_states.chunk(2, dim=-1)
            (values * torch.nn.functional.silu(gates)).numel()

        return lambda: swiglu(hidden_states), reference
    if name == "rope":
        hidden_states = torch.randn(
            (4, 512, 16, 64), device="npu", dtype=dtype, generator=generator
        )
        positions = torch.arange(512, device="npu", dtype=torch.float32)
        frequencies = torch.arange(32, device="npu", dtype=torch.float32) / 32
        angles = positions[:, None] * frequencies[None, :]
        cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype)
        sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype)

        def reference() -> None:
            first, second = hidden_states.chunk(2, dim=-1)
            rotated = torch.cat((-second, first), dim=-1)
            result = hidden_states * cosine[None, :, None, :]
            result = result + rotated * sine[None, :, None, :]
            result.numel()

        return lambda: rotary_position_embedding(hidden_states, cosine, sine), reference
    if name == "chunk_cross_entropy":
        hidden_states = torch.randn(
            (1024, 512), device="npu", dtype=dtype, generator=generator
        )
        weight = torch.randn(
            (16384, 512), device="npu", dtype=dtype, generator=generator
        )
        labels = torch.randint(0, 16384, (1024,), device="npu")

        def reference() -> None:
            logits = hidden_states.float() @ weight.float().t()
            torch.nn.functional.cross_entropy(logits, labels)

        return (
            lambda: chunk_cross_entropy(
                hidden_states,
                weight,
                labels,
                row_chunk_size=256,
                vocabulary_tile_size=4096,
            ),
            reference,
        )
    if name == "lightning_indexer":
        query = torch.randn(
            (4, 512, 16, 64), device="npu", dtype=dtype, generator=generator
        )
        keys = torch.randn(
            (4, 2048, 64), device="npu", dtype=dtype, generator=generator
        )
        weights = torch.randn(
            (4, 512, 16), device="npu", dtype=dtype, generator=generator
        )

        def reference() -> None:
            scores = torch.einsum("bshd,bpd->bhsp", query.float(), keys.float())
            output = scores.clamp(min=0) * weights.float().permute(0, 2, 1).unsqueeze(
                -1
            )
            output.sum(1).numel()

        return lambda: lightning_indexer_score(query, keys, weights), reference
    if name == "sinkhorn":
        logits = torch.randn(
            (1024, 16, 16), device="npu", dtype=dtype, generator=generator
        )

        def reference() -> None:
            normalized = torch.softmax(logits.float(), dim=-1) + 1e-6
            normalized = normalized / normalized.sum(-1, keepdim=True).clamp(min=1e-6)
            for _ in range(19):
                normalized = normalized / normalized.sum(-1, keepdim=True).clamp(
                    min=1e-6
                )
                normalized = normalized / normalized.sum(-2, keepdim=True).clamp(
                    min=1e-6
                )
            (normalized / normalized.sum(-1, keepdim=True).clamp(min=1e-6)).numel()

        return lambda: sinkhorn(logits), reference
    if name == "mhc_post":
        hidden_states = torch.randn(
            (64, 16, 256), device="npu", dtype=dtype, generator=generator
        )
        residual = torch.randn(
            (64, 16, 4, 256), device="npu", dtype=dtype, generator=generator
        )
        post = torch.randn((64, 16, 4), device="npu", dtype=dtype, generator=generator)
        combine = torch.randn(
            (64, 16, 4, 4), device="npu", dtype=dtype, generator=generator
        )

        def reference() -> None:
            mixed = (
                combine.float().unsqueeze(-1) * residual.float().unsqueeze(-2)
            ).sum(-3)
            output = post.float().unsqueeze(-1) * hidden_states.float().unsqueeze(-2)
            (output + mixed).numel()

        return lambda: mhc_post(hidden_states, residual, post, combine), reference
    if name == "sparse_mla":
        query = torch.randn(
            (4, 128, 8, 64), device="npu", dtype=dtype, generator=generator
        )
        key = torch.randn(
            (4, 512, 1, 64), device="npu", dtype=dtype, generator=generator
        )
        value = torch.randn_like(key)
        indices = torch.randint(0, 512, (4, 128, 64), device="npu")

        def reference() -> None:
            gather_indices = indices.reshape(4, -1).unsqueeze(-1).expand(-1, -1, 64)
            selected_key = (
                key[:, :, 0].gather(1, gather_indices).reshape(4, 128, 64, 64)
            )
            selected_value = (
                value[:, :, 0].gather(1, gather_indices).reshape(4, 128, 64, 64)
            )
            scores = torch.einsum(
                "bshd,bspd->bhsp", query.float(), selected_key.float()
            )
            probabilities = torch.softmax(scores * 64**-0.5, -1)
            torch.einsum(
                "bhsp,bspd->bshd", probabilities, selected_value.float()
            ).numel()

        return lambda: sparse_mla(query, key, value, indices), reference
    raise ValueError(f"unknown kernel: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "kernel",
        choices=(
            "gemm",
            "grouped_gemm",
            "flash_attention",
            "rms_norm",
            "swiglu",
            "rope",
            "chunk_cross_entropy",
            "lightning_indexer",
            "sinkhorn",
            "mhc_post",
            "sparse_mla",
        ),
    )
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    if not torch.npu.is_available():
        raise RuntimeError("an Ascend NPU is required")
    dtype = getattr(torch, args.dtype)
    operation, reference = create_operations(args.kernel, dtype)
    kernel_time = measure_milliseconds(operation, args.warmup, args.iterations)
    reference_time = measure_milliseconds(reference, args.warmup, args.iterations)
    print(f"device: {torch.npu.get_device_name()}")
    print(f"torch: {torch.__version__}, torch_npu: {torch_npu.__version__}")
    print(f"kernel: {args.kernel}, dtype: {args.dtype}")
    print(f"warmup: {args.warmup}, iterations: {args.iterations}")
    print(f"triton median: {kernel_time:.3f} ms")
    print(f"reference median: {reference_time:.3f} ms")


if __name__ == "__main__":
    main()
