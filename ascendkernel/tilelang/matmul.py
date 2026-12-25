"""Batched and grouped Cube products with FP32 accumulation."""

from __future__ import annotations

from ascendkernel.tilelang.runtime import program, torch, validate


def product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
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
        dtype=torch.int32 if left.dtype == torch.int8 else torch.float32,
    )
    if left.dtype in (torch.float32, torch.int8):
        right = right.mT
    program("cube", str(left.dtype).split(".")[-1])(
        left.contiguous(), right.contiguous(), output
    )
    dtype = torch.int32 if left.dtype == torch.int8 else left.dtype
    return output[:, :rows, :columns].to(dtype).contiguous()


if torch is not None:

    class MatrixProduct(torch.autograd.Function):
        @staticmethod
        def forward(context, left, right):
            context.save_for_backward(left, right)
            return product(left, right)

        @staticmethod
        def backward(context, gradient):
            left, right = context.saved_tensors
            return product(gradient, right.mT), product(left.mT, gradient)


def bmm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return a fresh [B,M,N] product of strided [B,M,K] and [B,K,N] NPU matrices."""
    validate(left, right)
    if (
        left.ndim != 3
        or right.ndim != 3
        or left.shape[0] != right.shape[0]
        or left.size(2) != right.size(1)
    ):
        raise ValueError("expected [B,M,K] and [B,K,N]")
    return MatrixProduct.apply(left, right)


def gemm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Multiply [M,K] by [K,N] in FP32 on Cube, returning a fresh input-dtype tensor."""
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("expected two matrices")
    return bmm(left.unsqueeze(0), right.unsqueeze(0))[0]


def grouped_gemm(
    left: torch.Tensor, right: torch.Tensor, counts: torch.Tensor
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
        [gemm(x, w) for x, w in zip(left.split(sizes), right, strict=True) if x.size(0)]
    )


def linear(
    states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Apply [N,K] weights to [M,K] rows with FP32 bias addition before rounding."""
    validate(states, weight)
    if bias is None:
        return gemm(states, weight.T)
    validate(states, bias)
    if bias.shape != weight.shape[:1]:
        raise ValueError("expected bias [N]")
    return (gemm(states.float(), weight.float().T) + bias.float()).to(states.dtype)


def projections(
    states: torch.Tensor, *weights: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """One packed projection and separate views along the output columns."""
    return linear(states, torch.cat(weights)).split([w.size(0) for w in weights], -1)
