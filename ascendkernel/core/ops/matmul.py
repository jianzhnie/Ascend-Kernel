"""Batched and grouped Cube products with FP32 accumulation."""

from __future__ import annotations

from functools import lru_cache
from types import ModuleType
from typing import Protocol

from ascendkernel.core.host import host_projection
from ascendkernel.core.runtime import (
    DTYPE_NAMES,
    Program,
    device_guard,
    torch,
    validate,
)


def product(program: Program, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    rows, features = left.shape[-2:]
    columns = right.shape[-1]
    batch = left.shape[0]
    padded_rows, padded_columns, padded_features = (
        -rows % 64,
        -columns % 64,
        -features % 32,
    )
    if padded_rows or padded_features:
        left = torch.nn.functional.pad(left, (0, padded_features, 0, padded_rows))
    if padded_columns or padded_features:
        right = torch.nn.functional.pad(right, (0, padded_columns, 0, padded_features))
    output = left.new_empty(
        (batch, rows + padded_rows, columns + padded_columns),
        dtype=torch.int32 if left.dtype == torch.int8 else left.dtype,
    )
    large = (
        left.dtype != torch.int8
        and rows * columns >= 24 * 128 * 128
        and not (rows % 128 or columns % 128 or features % 64)
    )
    launch = program(
        "cube", str(left.dtype).split(".")[-1], large, output.size(-1) > 65535
    )
    if launch.transpose_right:
        right = right.mT
    launch(left.contiguous(), right.contiguous(), output)
    if padded_rows or padded_columns:
        return output[:, :rows, :columns].contiguous()
    return output


if torch is not None:

    class MatrixProduct(torch.autograd.Function):
        @staticmethod
        def forward(context, program, left, right):
            context.program = program
            context.save_for_backward(left, right)
            return product(program, left, right)

        @staticmethod
        def backward(context, gradient):
            left, right = context.saved_tensors
            return (
                None,
                product(context.program, gradient, right.mT),
                product(context.program, left.mT, gradient),
            )


def bmm(program: Program, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return a fresh [B,M,N] product of strided [B,M,K] and [B,K,N] NPU matrices."""
    validate(left, right)
    if (
        left.ndim != 3
        or right.ndim != 3
        or left.shape[0] != right.shape[0]
        or left.size(2) != right.size(1)
    ):
        raise ValueError("expected [B,M,K] and [B,K,N]")
    if torch.is_grad_enabled() and (left.requires_grad or right.requires_grad):
        return MatrixProduct.apply(program, left, right)
    return product(program, left, right)


def gemm(program: Program, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Multiply [M,K] by [K,N] in FP32 on Cube, returning a fresh input-dtype tensor."""
    prepared = host_projection(left, right)
    if prepared is not None:
        host, rows, columns, depth = prepared
        if depth <= 65535 and 1 < columns <= 65535:
            launch = projection(
                program, DTYPE_NAMES[left.dtype], rows, columns, depth, False
            )
            return launch(left, right, host)
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("expected two matrices")
    if torch.is_grad_enabled() and (left.requires_grad or right.requires_grad):
        return bmm(program, left.unsqueeze(0), right.unsqueeze(0))[0]
    dtype = validate(left, right)
    rows, depth = left.shape
    if depth != right.size(0):
        raise ValueError("expected [M,K] and [K,N]")
    if depth > 65535:
        raise ValueError("Cube input stride exceeds 65535")
    columns = right.size(1)
    transpose = columns > 65535 or (right.stride(0) == 1 and right.stride(1) == depth)
    launch = projection(program, dtype, rows, columns, depth, transpose)
    if transpose:
        right = right.mT
    left, right = left.contiguous(), right.contiguous()
    with device_guard(left.device):
        return launch(left, right, None)


class Projection(Protocol):
    def __call__(
        self, left: torch.Tensor, right: torch.Tensor, host: ModuleType | None
    ) -> torch.Tensor: ...


@lru_cache(maxsize=256)
def projection(
    program: Program, dtype: str, rows: int, columns: int, depth: int, transpose: bool
) -> Projection:
    """Share geometry only. Weight contents and stream selection are per call."""
    # Allow enough independent tiles to occupy 24 Cube cores.
    if rows <= 16:
        tile_rows = 16
    elif rows <= 32 and columns <= 256 and depth <= 256:
        tile_rows = 32
    elif rows * columns >= 24 * 128 * 128:
        tile_rows = 128
    else:
        tile_rows = 64
    # The last incomplete K panel needs zero fill outside the double buffer.
    step = 128 if tile_rows == 32 or depth >= 256 else 64
    if dtype == "float32":
        if depth >= 1024 and depth % 256 == 0:
            step = 256
    elif tile_rows <= 64 and not transpose and depth >= 1024 and depth % 128:
        step = 256
    elif tile_rows == 128 and depth % 512 == 0:
        step = 256
    # One large FP32 L1 panel feeds four pipelined 64-deep L0 operations.
    single_panel = dtype == "float32" and tile_rows == 128 and step == 256
    pipelined = depth >= 2 * step and not single_panel
    has_tail = pipelined and depth % step != 0
    bind_shape = program(
        "projection", dtype, tile_rows, transpose, step, pipelined, has_tail
    )
    return bind_shape(rows, columns, depth)


def grouped_gemm(
    program: Program, left: torch.Tensor, right: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """Multiply consecutive variable row groups, including empty CPU int64 groups."""
    validate(left, right)
    if (
        left.ndim != 2
        or right.ndim != 3
        or right.size(1) != left.size(1)
        or counts.shape != right.shape[:1]
        or counts.dtype != torch.long
    ):
        raise ValueError("expected [M,K], [G,K,N] and G int64 row counts")
    if counts.device.type == "npu":
        torch.npu.synchronize(counts.device)
    sizes = counts.tolist()
    if min(sizes) < 0 or sum(sizes) != left.size(0):
        raise ValueError("group counts must be nonnegative and sum to M")
    return torch.cat(
        [
            gemm(program, x, w)
            for x, w in zip(left.split(sizes), right, strict=True)
            if x.size(0)
        ]
    )


def linear(
    program: Program,
    states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply [N,K] weights to [M,K] rows with FP32 bias addition before rounding."""
    validate(states, weight)
    if bias is None:
        return gemm(program, states, weight.T)
    validate(states, bias)
    if bias.shape != weight.shape[:1]:
        raise ValueError("expected bias [N]")
    return (gemm(program, states.float(), weight.float().T) + bias.float()).to(
        states.dtype
    )


def projections(
    program: Program, states: torch.Tensor, *weights: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """One packed projection and separate views along the output columns."""
    return linear(program, states, torch.cat(weights)).split(
        [w.size(0) for w in weights], -1
    )
