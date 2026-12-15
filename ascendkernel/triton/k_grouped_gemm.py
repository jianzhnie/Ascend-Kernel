"""Fused K-grouped GEMM kernels for padded expert weights."""

from __future__ import annotations

from ascendkernel.triton.normalization import require_backend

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


if triton is not None:

    @triton.jit
    def k_grouped_gemm_kernel(
        left_pointer,
        right_pointer,
        cumulative_columns_pointer,
        output_pointer,
        row_count: tl.constexpr,
        column_count: tl.constexpr,
        left_row_stride: tl.constexpr,
        right_group_stride: tl.constexpr,
        right_row_stride: tl.constexpr,
        output_group_stride: tl.constexpr,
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
        group_start = tl.load(cumulative_columns_pointer + group_index)
        group_end = tl.load(cumulative_columns_pointer + group_index + 1)
        row_indices = row_tile_id * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        column_indices = column_tile_id * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
        accumulator = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), dtype=tl.float32)
        group_right_pointer = right_pointer + group_index * right_group_stride
        for reduction_start in range(group_start, group_end, BLOCK_REDUCTION):
            reduction_indices = reduction_start + tl.arange(0, BLOCK_REDUCTION)
            left = tl.load(
                left_pointer
                + row_indices[:, None] * left_row_stride
                + reduction_indices[None, :],
                mask=(row_indices[:, None] < row_count)
                & (reduction_indices[None, :] < group_end),
                other=0.0,
            )
            right = tl.load(
                group_right_pointer
                + (reduction_indices[:, None] - group_start) * right_row_stride
                + column_indices[None, :],
                mask=(reduction_indices[:, None] < group_end)
                & (column_indices[None, :] < column_count),
                other=0.0,
            )
            accumulator = tl.dot(left, right, accumulator)
        output_mask = (row_indices[:, None] < row_count) & (
            column_indices[None, :] < column_count
        )
        tl.store(
            output_pointer
            + group_index * output_group_stride
            + row_indices[:, None] * output_row_stride
            + column_indices[None, :],
            accumulator,
            mask=output_mask,
        )

    @triton.jit
    def k_grouped_gemm_weight_backward_kernel(
        left_pointer,
        output_gradient_pointer,
        cumulative_columns_pointer,
        weight_gradient_pointer,
        row_count: tl.constexpr,
        column_count: tl.constexpr,
        left_row_stride: tl.constexpr,
        output_gradient_group_stride: tl.constexpr,
        output_gradient_row_stride: tl.constexpr,
        weight_gradient_group_stride: tl.constexpr,
        weight_gradient_row_stride: tl.constexpr,
        row_tile_count: tl.constexpr,
        BLOCK_REDUCTION: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        group_index = tl.program_id(1)
        row_tile_id = tile_id % row_tile_count
        column_tile_id = tile_id // row_tile_count
        group_start = tl.load(cumulative_columns_pointer + group_index)
        group_end = tl.load(cumulative_columns_pointer + group_index + 1)
        local_rows = row_tile_id * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        column_indices = column_tile_id * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
        accumulator = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), dtype=tl.float32)
        group_gradient_pointer = (
            output_gradient_pointer + group_index * output_gradient_group_stride
        )
        for reduction_start in range(0, row_count, BLOCK_REDUCTION):
            reduction_indices = reduction_start + tl.arange(0, BLOCK_REDUCTION)
            left = tl.load(
                left_pointer
                + reduction_indices[:, None] * left_row_stride
                + group_start
                + local_rows[None, :],
                mask=(reduction_indices[:, None] < row_count)
                & (local_rows[None, :] < group_end - group_start),
                other=0.0,
            )
            output_gradient = tl.load(
                group_gradient_pointer
                + reduction_indices[:, None] * output_gradient_row_stride
                + column_indices[None, :],
                mask=(reduction_indices[:, None] < row_count)
                & (column_indices[None, :] < column_count),
                other=0.0,
            )
            accumulator = tl.dot(tl.trans(left), output_gradient, accumulator)
        output_mask = (local_rows[:, None] < group_end - group_start) & (
            column_indices[None, :] < column_count
        )
        tl.store(
            weight_gradient_pointer
            + group_index * weight_gradient_group_stride
            + local_rows[:, None] * weight_gradient_row_stride
            + column_indices[None, :],
            accumulator,
            mask=output_mask,
        )


def k_grouped_gemm_weight_backward(
    left: torch.Tensor,
    output_gradient: torch.Tensor,
    group_column_counts: torch.Tensor,
) -> torch.Tensor:
    """Return padded per-group left.T @ output_gradient weight gradients."""
    require_backend()
    weight_gradient = torch.zeros(
        (
            output_gradient.shape[0],
            int(group_column_counts.max()),
            output_gradient.shape[2],
        ),
        dtype=output_gradient.dtype,
        device=output_gradient.device,
    )
    if (
        min(
            output_gradient.shape[1],
            output_gradient.shape[2],
            int(group_column_counts.sum()),
        )
        == 0
    ):
        return weight_gradient
    cumulative_columns = torch.zeros(
        output_gradient.shape[0] + 1, dtype=torch.int64, device=left.device
    )
    cumulative_columns[1:] = group_column_counts.to(left.device).cumsum(0)
    block_rows = 64 if weight_gradient.shape[1] < 512 else 32
    row_tile_count = triton.cdiv(weight_gradient.shape[1], block_rows)
    grid = (
        row_tile_count * triton.cdiv(output_gradient.shape[2], 64),
        output_gradient.shape[0],
    )
    k_grouped_gemm_weight_backward_kernel[grid](
        left,
        output_gradient,
        cumulative_columns,
        weight_gradient,
        left.shape[0],
        output_gradient.shape[2],
        left.stride(0),
        output_gradient.stride(0),
        output_gradient.stride(1),
        weight_gradient.stride(0),
        weight_gradient.stride(1),
        row_tile_count,
        BLOCK_REDUCTION=64,
        BLOCK_ROWS=block_rows,
        BLOCK_COLUMNS=64,
    )
    return weight_gradient


if triton is not None:

    @triton.jit
    def k_grouped_gemm_input_backward_kernel(
        output_gradient_pointer,
        right_pointer,
        cumulative_columns_pointer,
        input_gradient_pointer,
        row_count: tl.constexpr,
        column_count: tl.constexpr,
        output_gradient_group_stride: tl.constexpr,
        output_gradient_row_stride: tl.constexpr,
        right_group_stride: tl.constexpr,
        right_row_stride: tl.constexpr,
        input_gradient_row_stride: tl.constexpr,
        row_tile_count: tl.constexpr,
        column_tile_count: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
        BLOCK_REDUCTION: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        group_index = tl.program_id(1)
        row_tile_id = tile_id % row_tile_count
        column_tile_id = tile_id // row_tile_count
        group_start = tl.load(cumulative_columns_pointer + group_index)
        group_end = tl.load(cumulative_columns_pointer + group_index + 1)
        row_indices = row_tile_id * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        local_columns = column_tile_id * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
        accumulator = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), dtype=tl.float32)
        group_gradient_pointer = (
            output_gradient_pointer + group_index * output_gradient_group_stride
        )
        group_right_pointer = right_pointer + group_index * right_group_stride
        for reduction_start in range(0, column_count, BLOCK_REDUCTION):
            reduction_indices = reduction_start + tl.arange(0, BLOCK_REDUCTION)
            output_gradient = tl.load(
                group_gradient_pointer
                + row_indices[:, None] * output_gradient_row_stride
                + reduction_indices[None, :],
                mask=(row_indices[:, None] < row_count)
                & (reduction_indices[None, :] < column_count),
                other=0.0,
            )
            right = tl.load(
                group_right_pointer
                + local_columns[:, None] * right_row_stride
                + reduction_indices[None, :],
                mask=(local_columns[:, None] < group_end - group_start)
                & (reduction_indices[None, :] < column_count),
                other=0.0,
            )
            accumulator = tl.dot(output_gradient, tl.trans(right), accumulator)
        output_mask = (row_indices[:, None] < row_count) & (
            local_columns[None, :] < group_end - group_start
        )
        tl.store(
            input_gradient_pointer
            + row_indices[:, None] * input_gradient_row_stride
            + group_start
            + local_columns[None, :],
            accumulator,
            mask=output_mask,
        )


def k_grouped_gemm_input_backward(
    output_gradient: torch.Tensor,
    right: torch.Tensor,
    group_column_counts: torch.Tensor,
) -> torch.Tensor:
    """Return packed per-group output_gradient @ right.T input gradients."""
    require_backend()
    input_gradient = torch.zeros(
        (output_gradient.shape[1], int(group_column_counts.sum())),
        dtype=output_gradient.dtype,
        device=output_gradient.device,
    )
    if (
        min(
            output_gradient.shape[0],
            output_gradient.shape[1],
            output_gradient.shape[2],
            int(group_column_counts.sum()),
        )
        == 0
    ):
        return input_gradient
    cumulative_columns = torch.zeros(
        right.shape[0] + 1, dtype=torch.int64, device=right.device
    )
    cumulative_columns[1:] = group_column_counts.to(right.device).cumsum(0)
    row_tile_count = triton.cdiv(output_gradient.shape[1], 64)
    column_tile_count = triton.cdiv(right.shape[1], 128)
    grid = (row_tile_count * column_tile_count, right.shape[0])
    k_grouped_gemm_input_backward_kernel[grid](
        output_gradient,
        right,
        cumulative_columns,
        input_gradient,
        output_gradient.shape[1],
        output_gradient.shape[2],
        output_gradient.stride(0),
        output_gradient.stride(1),
        right.stride(0),
        right.stride(1),
        input_gradient.stride(0),
        row_tile_count,
        column_tile_count,
        BLOCK_ROWS=64,
        BLOCK_COLUMNS=128,
        BLOCK_REDUCTION=64,
    )
    return input_gradient


def k_grouped_gemm_forward(
    left: torch.Tensor, right: torch.Tensor, group_column_counts: torch.Tensor
) -> torch.Tensor:
    """Return per-group left K segments times padded [G,max_K,N] weights."""
    require_backend()
    if left.ndim != 2 or right.ndim != 3:
        raise ValueError("left must be 2D and right must be 3D")
    if group_column_counts.dtype != torch.int64 or group_column_counts.ndim != 1:
        raise ValueError("group_column_counts must be one-dimensional int64")
    if left.device.type != "npu" or right.device != left.device:
        raise ValueError("left and right must share an Ascend NPU")
    output = torch.zeros(
        (right.shape[0], left.shape[0], right.shape[2]),
        dtype=left.dtype,
        device=left.device,
    )
    if min(left.shape[0], right.shape[2], int(group_column_counts.sum())) == 0:
        return output
    cumulative_columns = torch.zeros(
        right.shape[0] + 1, dtype=torch.int64, device=left.device
    )
    cumulative_columns[1:] = group_column_counts.to(left.device).cumsum(0)
    row_tile_count = triton.cdiv(left.shape[0], 128)
    grid = (row_tile_count * triton.cdiv(right.shape[2], 128), right.shape[0])
    k_grouped_gemm_kernel[grid](
        left,
        right,
        cumulative_columns,
        output,
        left.shape[0],
        right.shape[2],
        left.stride(0),
        right.stride(0),
        right.stride(1),
        output.stride(0),
        output.stride(1),
        row_tile_count,
        BLOCK_ROWS=128,
        BLOCK_COLUMNS=128,
        BLOCK_REDUCTION=64,
    )
    return output * (group_column_counts.to(left.device) != 0).view(-1, 1, 1)
