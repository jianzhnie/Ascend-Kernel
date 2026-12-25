"""Dense and M-axis grouped matrix multiplication for Ascend NPUs."""

from __future__ import annotations

from functools import lru_cache

from ascendkernel.llm.host import host_projection
from ascendkernel.triton.static_launch import cached_gemm, launch

try:
    import torch
    import triton
    import triton.language as tl
except ImportError as import_error:
    torch = None
    triton = None
    tl = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


SUPPORTED_DTYPES = (
    (torch.float16, torch.bfloat16, torch.float32) if torch is not None else ()
)


def require_backend() -> None:
    if IMPORT_ERROR is not None:
        raise RuntimeError(
            "Triton kernels require torch and an Ascend-compatible Triton installation"
        ) from IMPORT_ERROR


def validate_matmul_inputs(left: torch.Tensor, right: torch.Tensor) -> None:
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("left and right must both be 2D tensors")
    if left.size(1) != right.size(0):
        raise ValueError("left.shape[1] must equal right.shape[0]")
    if not left.numel() or not right.numel():
        raise ValueError("matrix dimensions must be non-empty")
    if left.dtype != right.dtype or left.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            "inputs must have the same dtype: float16, bfloat16, or float32"
        )
    if left.device.type != "npu" or right.device != left.device:
        raise ValueError("inputs must be on the same Ascend NPU")
    if not left.is_contiguous() or not right.is_contiguous():
        raise ValueError("inputs must be contiguous")


if triton is not None:

    @triton.jit
    def gemm_kernel(
        left_pointer,
        right_pointer,
        output_pointer,
        row_count: tl.constexpr,
        column_count: tl.constexpr,
        reduction_size: tl.constexpr,
        left_row_stride: tl.constexpr,
        right_row_stride: tl.constexpr,
        output_row_stride: tl.constexpr,
        left_batch_stride: tl.constexpr,
        right_batch_stride: tl.constexpr,
        left_column_stride: tl.constexpr,
        right_column_stride: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
        BLOCK_REDUCTION: tl.constexpr,
    ):
        batch = tl.program_id(1)
        left_pointer += batch * left_batch_stride
        right_pointer += batch * right_batch_stride
        output_pointer += batch * row_count * column_count
        tile_id = tl.program_id(0)
        row_tile_count = tl.cdiv(row_count, BLOCK_ROWS)
        row_tile_id = tile_id % row_tile_count
        column_tile_id = tile_id // row_tile_count
        row_indices = row_tile_id * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        column_indices = column_tile_id * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
        reduction_indices = tl.arange(0, BLOCK_REDUCTION)
        accumulator = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), dtype=tl.float32)
        for reduction_start in range(0, reduction_size, BLOCK_REDUCTION):
            current_reduction = reduction_start + reduction_indices
            left = tl.load(
                left_pointer
                + row_indices[:, None] * left_row_stride
                + current_reduction[None, :] * left_column_stride,
                mask=(row_indices[:, None] < row_count)
                & (current_reduction[None, :] < reduction_size),
                other=0.0,
            )
            right = tl.load(
                right_pointer
                + current_reduction[:, None] * right_row_stride
                + column_indices[None, :] * right_column_stride,
                mask=(current_reduction[:, None] < reduction_size)
                & (column_indices[None, :] < column_count),
                other=0.0,
            )
            accumulator = tl.dot(left, right, accumulator)
        output_mask = (row_indices[:, None] < row_count) & (
            column_indices[None, :] < column_count
        )
        tl.store(
            output_pointer
            + row_indices[:, None] * output_row_stride
            + column_indices[None, :],
            accumulator,
            mask=output_mask,
        )

    @triton.jit
    def grouped_gemm_kernel(
        left_pointer,
        right_pointer,
        cumulative_rows_pointer,
        output_pointer,
        row_count: tl.constexpr,
        column_count: tl.constexpr,
        reduction_size: tl.constexpr,
        left_row_stride: tl.constexpr,
        right_group_stride: tl.constexpr,
        right_row_stride: tl.constexpr,
        output_row_stride: tl.constexpr,
        row_tile_count: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
        BLOCK_REDUCTION: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        group_index = tl.program_id(1)
        row_tile_id = tile_id % row_tile_count
        column_tile_id = tile_id // row_tile_count
        group_start = tl.load(cumulative_rows_pointer + group_index)
        group_end = tl.load(cumulative_rows_pointer + group_index + 1)
        row_indices = group_start + row_tile_id * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        column_indices = column_tile_id * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
        if row_tile_id * BLOCK_ROWS < group_end - group_start:
            reduction_indices = tl.arange(0, BLOCK_REDUCTION)
            accumulator = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), dtype=tl.float32)
            group_right_pointer = right_pointer + group_index * right_group_stride
            for reduction_start in range(0, reduction_size, BLOCK_REDUCTION):
                current_reduction = reduction_start + reduction_indices
                left = tl.load(
                    left_pointer
                    + row_indices[:, None] * left_row_stride
                    + current_reduction[None, :],
                    mask=(row_indices[:, None] < group_end)
                    & (current_reduction[None, :] < reduction_size),
                    other=0.0,
                )
                right = tl.load(
                    group_right_pointer
                    + current_reduction[:, None] * right_row_stride
                    + column_indices[None, :],
                    mask=(current_reduction[:, None] < reduction_size)
                    & (column_indices[None, :] < column_count),
                    other=0.0,
                )
                accumulator = tl.dot(left, right, accumulator)
            output_mask = (row_indices[:, None] < group_end) & (
                column_indices[None, :] < column_count
            )
            tl.store(
                output_pointer
                + row_indices[:, None] * output_row_stride
                + column_indices[None, :],
                accumulator,
                mask=output_mask,
            )

    @triton.jit
    def grouped_gemm_weight_backward_kernel(
        left_pointer,
        grad_output_pointer,
        cumulative_rows_pointer,
        grad_weight_pointer,
        column_count: tl.constexpr,
        reduction_size: tl.constexpr,
        left_row_stride: tl.constexpr,
        grad_output_row_stride: tl.constexpr,
        grad_weight_group_stride: tl.constexpr,
        grad_weight_row_stride: tl.constexpr,
        BLOCK_REDUCTION: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
    ):
        group_index = tl.program_id(0)
        tile_id = tl.program_id(1)
        row_tile_count = tl.cdiv(reduction_size, BLOCK_ROWS)
        reduction_tile_id = tile_id % row_tile_count
        column_tile_id = tile_id // row_tile_count
        group_start = tl.load(cumulative_rows_pointer + group_index)
        group_end = tl.load(cumulative_rows_pointer + group_index + 1)
        reduction_indices = reduction_tile_id * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        column_indices = column_tile_id * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
        accumulator = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), dtype=tl.float32)
        for row_start in range(group_start, group_end, BLOCK_REDUCTION):
            row_indices = row_start + tl.arange(0, BLOCK_REDUCTION)
            left = tl.load(
                left_pointer
                + row_indices[:, None] * left_row_stride
                + reduction_indices[None, :],
                mask=(row_indices[:, None] < group_end)
                & (reduction_indices[None, :] < reduction_size),
                other=0.0,
            )
            grad_output = tl.load(
                grad_output_pointer
                + row_indices[:, None] * grad_output_row_stride
                + column_indices[None, :],
                mask=(row_indices[:, None] < group_end)
                & (column_indices[None, :] < column_count),
                other=0.0,
            )
            accumulator = tl.dot(tl.trans(left), grad_output, accumulator)
        tl.store(
            grad_weight_pointer
            + group_index * grad_weight_group_stride
            + reduction_indices[:, None] * grad_weight_row_stride
            + column_indices[None, :],
            accumulator,
            mask=(reduction_indices[:, None] < reduction_size)
            & (column_indices[None, :] < column_count),
        )


def gemm_forward(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return left @ right for contiguous 2D NPU tensors without mutating inputs.

    FP16, BF16, and FP32 inputs share one dtype and accumulate in FP32.
    """
    require_backend()
    validate_matmul_inputs(left, right)
    return matrix_product(left, right)


def matrix_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Launch one grid for a validated matrix or equal-sized strided batches."""
    row_count, reduction_size = left.shape[-2:]
    column_count = right.shape[-1]
    output = left.new_empty((*left.shape[:-1], column_count))
    batched = left.ndim == 3
    block_rows = triton.next_power_of_2(max(16, min(128, row_count)))
    block_columns = triton.next_power_of_2(max(16, min(128, column_count)))
    block_reduction = triton.next_power_of_2(max(16, min(64, reduction_size)))
    grid = (
        triton.cdiv(row_count, block_rows) * triton.cdiv(column_count, block_columns),
        left.shape[0] if batched else 1,
    )
    gemm_kernel[grid](
        left,
        right,
        output,
        row_count,
        column_count,
        reduction_size,
        left.stride(-2),
        right.stride(-2),
        output.stride(-2),
        left.stride(0) if batched else 0,
        right.stride(0) if batched else 0,
        left.stride(-1),
        right.stride(-1),
        BLOCK_ROWS=block_rows,
        BLOCK_COLUMNS=block_columns,
        BLOCK_REDUCTION=block_reduction,
    )
    return output


def grouped_gemm_forward_validated(
    left: torch.Tensor,
    right: torch.Tensor,
    group_row_counts: torch.Tensor,
) -> torch.Tensor:
    """Execute M-grouped GEMM after the public contract has been validated."""
    require_backend()
    cumulative_rows = torch.zeros(
        right.shape[0] + 1, dtype=torch.int64, device=left.device
    )
    cumulative_rows[1:] = group_row_counts.to(left.device).cumsum(0)
    output = torch.empty(
        (left.shape[0], right.shape[2]), dtype=left.dtype, device=left.device
    )
    row_tile_count = triton.cdiv(left.shape[0], 64)
    grid = (
        row_tile_count * triton.cdiv(right.shape[2], 128),
        right.shape[0],
    )
    grouped_gemm_kernel[grid](
        left,
        right,
        cumulative_rows,
        output,
        left.shape[0],
        right.shape[2],
        left.shape[1],
        left.stride(0),
        right.stride(0),
        right.stride(1),
        output.stride(0),
        row_tile_count,
        BLOCK_ROWS=64,
        BLOCK_COLUMNS=128,
        BLOCK_REDUCTION=64,
    )
    return output


def grouped_gemm_forward(
    left: torch.Tensor,
    right: torch.Tensor,
    group_row_counts: torch.Tensor,
) -> torch.Tensor:
    """Multiply packed M-axis groups by per-group weights using FP32 accumulation.

    left is [total_rows, K], right is [groups, K, N], and group_row_counts is
    an int64 CPU or NPU tensor of length groups. The output is [total_rows, N].
    """
    require_backend()
    if left.ndim != 2 or right.ndim != 3:
        raise ValueError("left must be 2D and right must be 3D")
    if left.shape[1] != right.shape[1]:
        raise ValueError("left.shape[1] must equal right.shape[1]")
    if min(left.shape[0], left.shape[1], right.shape[0], right.shape[2]) == 0:
        raise ValueError("matrix dimensions and group count must be non-empty")
    if group_row_counts.ndim != 1 or group_row_counts.shape[0] != right.shape[0]:
        raise ValueError("group_row_counts must be 1D with one entry per group")
    if group_row_counts.dtype != torch.int64:
        raise ValueError("group_row_counts must have dtype int64")
    if left.dtype != right.dtype or left.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            "left and right must share float16, bfloat16, or float32 dtype"
        )
    if left.device.type != "npu" or right.device != left.device:
        raise ValueError("left and right must be on the same Ascend NPU")
    if not left.is_contiguous() or not right.is_contiguous():
        raise ValueError("left and right must be contiguous")
    if not group_row_counts.is_contiguous():
        raise ValueError("group_row_counts must be contiguous")

    counts = group_row_counts.cpu()
    if torch.any(counts < 0):
        raise ValueError("group_row_counts entries must be non-negative")
    if int(counts.sum()) != left.shape[0]:
        raise ValueError("group_row_counts must sum to left.shape[0]")
    return grouped_gemm_forward_validated(left, right, group_row_counts)


def grouped_gemm_weight_backward(
    left: torch.Tensor,
    grad_output: torch.Tensor,
    grad_weight: torch.Tensor,
    group_row_counts: torch.Tensor,
) -> torch.Tensor:
    """Write per-group left.T @ grad_output with FP32 accumulation."""
    require_backend()
    cumulative_rows = torch.zeros(
        grad_weight.shape[0] + 1, dtype=torch.int64, device=left.device
    )
    cumulative_rows[1:] = group_row_counts.to(left.device).cumsum(0)
    row_tile_count = triton.cdiv(left.shape[1], 32)
    grid = (
        grad_weight.shape[0],
        row_tile_count * triton.cdiv(grad_weight.shape[2], 64),
    )
    grouped_gemm_weight_backward_kernel[grid](
        left,
        grad_output,
        cumulative_rows,
        grad_weight,
        grad_weight.shape[2],
        left.shape[1],
        left.stride(0),
        grad_output.stride(0),
        grad_weight.stride(0),
        grad_weight.stride(1),
        BLOCK_REDUCTION=32,
        BLOCK_ROWS=32,
        BLOCK_COLUMNS=64,
    )
    # A zero-trip Cube loop can leave nonfinite data that multiplying by zero preserves.
    empty = (group_row_counts.to(left.device) == 0).view(-1, 1, 1)
    return grad_weight.masked_fill_(empty, 0.0)


if triton is not None:

    class BatchedGEMMFunction(torch.autograd.Function):
        @staticmethod
        def forward(context, left, right):
            context.save_for_backward(left, right)
            return matrix_product(left, right)

        @staticmethod
        def backward(context, gradient):
            left, right = context.saved_tensors
            gradient = gradient.contiguous()
            return matrix_product(gradient, right.transpose(1, 2)), matrix_product(
                left.transpose(1, 2), gradient
            )

    class GEMMFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            left: torch.Tensor,
            right: torch.Tensor,
        ) -> torch.Tensor:
            context.save_for_backward(left, right)
            return gemm_forward(left, right)

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            left, right = context.saved_tensors
            grad_output = grad_output.contiguous()
            grad_left = gemm_forward(grad_output, right.t().contiguous())
            grad_right = gemm_forward(left.t().contiguous(), grad_output)
            return grad_left, grad_right

    class GroupedGEMMFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            left: torch.Tensor,
            right: torch.Tensor,
            group_row_counts: torch.Tensor,
        ) -> torch.Tensor:
            context.save_for_backward(left, right, group_row_counts)
            return grouped_gemm_forward(left, right, group_row_counts)

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, None]:
            left, right, group_row_counts = context.saved_tensors
            grad_output = grad_output.contiguous()
            grad_left = grouped_gemm_forward(
                grad_output, right.transpose(1, 2).contiguous(), group_row_counts
            )
            grad_weight = grouped_gemm_weight_backward(
                left, grad_output, torch.empty_like(right), group_row_counts
            )
            return grad_left, grad_weight, None


@lru_cache(maxsize=256)
def projection_tiles(
    rows: int, columns: int, depth: int, dtype: torch.dtype
) -> tuple[tuple[int, int, int], tuple[int, ...]]:
    """Balance narrow decode projections against the number of independent tiles."""
    side = 64 if rows * columns <= 512 * 512 else 128
    block_rows = triton.next_power_of_2(max(16, min(side, rows)))
    step = 128 if depth >= 1024 or (rows <= 64 and depth <= 128) else 64
    if rows <= 16:
        step = 128
        if columns < 256 or (dtype == torch.float32 and columns < 1024 and depth % 128):
            side = 32
        elif columns >= 2048 and dtype == torch.float32 and depth % 128 == 0:
            side = 128
            if depth >= 1024 and depth % 256 == 0:
                step = 256
    if dtype != torch.float32 and depth >= 2048:
        step = 256
    block_columns = triton.next_power_of_2(max(16, min(side, columns)))
    block_depth = triton.next_power_of_2(max(16, min(step, depth)))
    tiles = triton.cdiv(rows, block_rows) * triton.cdiv(columns, block_columns)
    constants = (
        rows,
        columns,
        depth,
        depth,
        columns,
        columns,
        0,
        0,
        1,
        1,
        block_rows,
        block_columns,
        block_depth,
    )
    return (tiles, 1, 1), constants


def gemm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return left @ right with FP32 accumulation and autograd support."""
    require_backend()
    prepared = host_projection(left, right)
    if prepared is not None:
        host, rows, columns, depth = prepared
        grid, constants = projection_tiles(rows, columns, depth, left.dtype)
        result = cached_gemm(host, gemm_kernel, grid, constants, left, right)
        if result is not None:
            return result
    validate_matmul_inputs(left, right)
    if torch.is_grad_enabled() and (left.requires_grad or right.requires_grad):
        return GEMMFunction.apply(left, right)
    rows, depth = left.shape
    columns = right.size(1)
    output = left.new_empty((rows, columns))
    grid, constants = projection_tiles(rows, columns, depth, left.dtype)
    launch(gemm_kernel, grid, (left, right, output), constants)
    return output


def grouped_gemm(
    left: torch.Tensor,
    right: torch.Tensor,
    group_row_counts: torch.Tensor,
) -> torch.Tensor:
    """Multiply packed M-axis groups with per-group autograd support."""
    require_backend()
    if left.ndim != 2 or right.ndim != 3:
        raise ValueError("left must be 2D and right must be 3D")
    if left.shape[1] != right.shape[1]:
        raise ValueError("left.shape[1] must equal right.shape[1]")
    if min(left.shape[0], left.shape[1], right.shape[0], right.shape[2]) == 0:
        raise ValueError("matrix dimensions and group count must be non-empty")
    if group_row_counts.ndim != 1 or group_row_counts.shape[0] != right.shape[0]:
        raise ValueError("group_row_counts must be 1D with one entry per group")
    if group_row_counts.dtype != torch.int64:
        raise ValueError("group_row_counts must have dtype int64")
    if left.dtype != right.dtype or left.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            "left and right must share float16, bfloat16, or float32 dtype"
        )
    if left.device.type != "npu" or right.device != left.device:
        raise ValueError("left and right must be on the same Ascend NPU")
    if not left.is_contiguous() or not right.is_contiguous():
        raise ValueError("left and right must be contiguous")
    if not group_row_counts.is_contiguous():
        raise ValueError("group_row_counts must be contiguous")
    counts = group_row_counts.cpu()
    if torch.any(counts < 0):
        raise ValueError("group_row_counts entries must be non-negative")
    if int(counts.sum()) != left.shape[0]:
        raise ValueError("group_row_counts must sum to left.shape[0]")
    return GroupedGEMMFunction.apply(left, right, group_row_counts)


def bmm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Multiply strided [B,M,K] and [B,K,N] on NPU with FP32 accumulation.

    FP16, BF16 and FP32 share the input dtype and return a fresh contiguous result.
    """
    require_backend()
    if (
        left.ndim != 3
        or right.ndim != 3
        or left.shape[0] != right.shape[0]
        or left.shape[2] != right.shape[1]
        or not left.numel()
        or not right.numel()
    ):
        raise ValueError("expected nonempty [B,M,K] and [B,K,N]")
    if (
        left.device.type != "npu"
        or left.device != right.device
        or left.dtype != right.dtype
        or left.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError("expected matching FP16, BF16 or FP32 tensors on one NPU")
    return BatchedGEMMFunction.apply(left, right)
