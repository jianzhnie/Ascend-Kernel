"""Row-wise INT8 quantization and scaled projection kernels for Ascend."""

from __future__ import annotations

from ascendkernel.triton.matmul import gemm
from ascendkernel.triton.normalization import (
    require_backend,
    validate_vector_input,
    validate_weight,
)

try:
    import torch
    import triton
    import triton.language as tl
except ImportError:
    torch = None
    triton = None
    tl = None

if triton is not None:

    @triton.jit
    def quantize_rows_kernel(
        input_pointer,
        residual_pointer,
        weight_pointer,
        codes_pointer,
        scale_pointer,
        sum_pointer,
        width: tl.constexpr,
        epsilon: tl.constexpr,
        NORMALIZE: tl.constexpr,
        ADD: tl.constexpr,
        GATED: tl.constexpr,
        TRANSPOSE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        valid = columns < width
        offsets = row * width + columns
        if GATED:
            values = tl.load(
                input_pointer + row * 2 * width + columns, mask=valid, other=0.0
            ).to(tl.float32)
            gates = tl.load(
                input_pointer + row * 2 * width + width + columns, mask=valid, other=0.0
            ).to(tl.float32)
            values = values * gates * tl.sigmoid(gates)
        else:
            values = tl.load(input_pointer + offsets, mask=valid, other=0.0).to(
                tl.float32
            )
        if ADD:
            values += tl.load(residual_pointer + offsets, mask=valid, other=0.0).to(
                tl.float32
            )
            tl.store(sum_pointer + offsets, values, mask=valid)
        if NORMALIZE:
            weight = tl.load(weight_pointer + columns, mask=valid, other=0.0).to(
                tl.float32
            )
            values = (
                values
                * tl.rsqrt(tl.sum(values * values, axis=0) / width + epsilon)
                * weight
            )
        magnitude = tl.abs(values)
        peak = tl.max(magnitude, axis=0)
        safe_peak = tl.where(peak > 0.0, peak, 1.0)
        # Compare before division to preserve the even code at exact half steps.
        lower = (magnitude / safe_peak * 127.0).to(tl.int32)
        midpoint = (lower.to(tl.float32) + 0.5) * safe_peak
        above = (magnitude * 127.0 > midpoint) | (
            (magnitude * 127.0 == midpoint) & ((lower & 1) == 1)
        )
        rounded = lower + above.to(tl.int32)
        codes = tl.where(values < 0.0, -rounded, rounded)
        if TRANSPOSE:
            offsets = columns * tl.num_programs(0) + row
        tl.store(codes_pointer + offsets, codes.to(tl.int8), mask=valid)
        tl.store(scale_pointer + row, tl.where(peak > 0.0, peak / 127.0, 1.0))

    @triton.jit
    def unpack_weights_kernel(
        codes_pointer,
        scale_pointer,
        output_pointer,
        width: tl.constexpr,
        PACKED: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = columns < width
        if PACKED:
            packed = tl.load(
                codes_pointer + row * (width // 2) + columns // 2, mask=mask, other=0
            ).to(tl.int32)
            lanes = tl.where((columns % 2) == 0, packed & 15, packed >> 4)
            codes = tl.where(lanes >= 8, lanes - 16, lanes)
        else:
            codes = tl.load(codes_pointer + row * width + columns, mask=mask, other=0)
        scale = tl.load(scale_pointer + row)
        tl.store(
            output_pointer + row * width + columns,
            codes.to(tl.float32) * scale,
            mask=mask,
        )

    @triton.jit
    def scaled_int8_kernel(
        left_pointer,
        right_pointer,
        left_scale_pointer,
        right_scale_pointer,
        output_pointer,
        rows: tl.constexpr,
        columns: tl.constexpr,
        width: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
        BLOCK_WIDTH: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        column = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
        accumulator = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), tl.int32)
        for start in range(0, width, BLOCK_WIDTH):
            features = start + tl.arange(0, BLOCK_WIDTH)
            left = tl.load(
                left_pointer + row[:, None] * width + features[None, :],
                mask=(row[:, None] < rows) & (features[None, :] < width),
                other=0,
            )
            right = tl.load(
                right_pointer + column[:, None] * width + features[None, :],
                mask=(column[:, None] < columns) & (features[None, :] < width),
                other=0,
            )
            accumulator = tl.dot(left, tl.trans(right), accumulator, out_dtype=tl.int32)
        left_scale = tl.load(left_scale_pointer + row, mask=row < rows, other=0.0)
        right_scale = tl.load(
            right_scale_pointer + column, mask=column < columns, other=0.0
        )
        result = accumulator.to(tl.float32) * left_scale[:, None] * right_scale[None, :]
        tl.store(
            output_pointer + row[:, None] * columns + column[None, :],
            result,
            mask=(row[:, None] < rows) & (column[None, :] < columns),
        )


def dynamic_quant(
    states: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    swiglu: bool = False,
    transpose: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Quantize contiguous NPU rows after optional RMSNorm or [value,gate] SwiGLU.

    Fresh INT8 codes, FP32 scales and optional residual sum. No backward.
    """
    require_backend()
    validate_vector_input(states)
    if (
        states.ndim < 2
        or (transpose and states.ndim != 2)
        or (swiglu and (weight is not None or states.size(-1) % 2))
    ):
        raise ValueError("expected rows, a matrix for transpose or an even gate width")
    if weight is not None:
        validate_weight(weight, states)
        if epsilon <= 0:
            raise ValueError("RMS epsilon must be positive")
    if residual is not None:
        validate_vector_input(residual)
        if (
            weight is None
            or residual.shape != states.shape
            or residual.dtype != states.dtype
            or residual.device != states.device
        ):
            raise ValueError(
                "residual requires matched inputs and a normalization weight"
            )
    width = states.size(-1) // (2 if swiglu else 1)
    if width > 8192:
        raise ValueError("quantization width exceeds 8192")
    rows = states.numel() // states.size(-1)
    shape = (width, rows) if transpose else (*states.shape[:-1], width)
    codes = states.new_empty(shape, dtype=torch.int8)
    scales = states.new_empty(
        (1, rows) if transpose else (*states.shape[:-1], 1), dtype=torch.float32
    )
    total = torch.empty_like(states) if residual is not None else None
    quantize_rows_kernel[(rows,)](
        states,
        residual,
        weight,
        codes,
        scales,
        total,
        width,
        epsilon,
        weight is not None,
        residual is not None,
        swiglu,
        transpose,
        BLOCK_SIZE=triton.next_power_of_2(width),
    )
    return (codes, scales) if total is None else (codes, scales, total)


def validate_codes(
    codes: torch.Tensor, scale: torch.Tensor, device: torch.device
) -> None:
    if (
        codes.ndim != 2
        or codes.numel() == 0
        or codes.device != device
        or not codes.is_contiguous()
        or scale.shape != (codes.size(0), 1)
        or scale.device != device
        or scale.dtype != torch.float32
        or not scale.is_contiguous()
    ):
        raise ValueError(
            "expected contiguous matrix codes and colocated FP32 [rows,1] scales"
        )


def weight_only_gemm(
    states: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """FP16/BF16 [M,K] by signed INT8 or low-first packed INT4 weight rows.

    Dequantize in FP32 and return a fresh result rounded to the activation dtype.
    """
    require_backend()
    validate_vector_input(states)
    validate_codes(codes, scale, states.device)
    packed = codes.dtype == torch.uint8
    if (
        states.ndim != 2
        or states.dtype not in (torch.float16, torch.bfloat16)
        or codes.dtype not in (torch.int8, torch.uint8)
        or states.size(1) != codes.size(1) * (2 if packed else 1)
    ):
        raise ValueError("invalid weight-only projection dimensions or precision")
    weights = states.new_empty((codes.size(0), states.size(1)), dtype=torch.float32)
    unpack_weights_kernel[(codes.size(0), triton.cdiv(states.size(1), 256))](
        codes, scale, weights, states.size(1), packed, BLOCK_SIZE=256
    )
    return gemm(states.float(), weights.T.contiguous()).to(states.dtype)


def quant_matmul(
    left: torch.Tensor,
    right: torch.Tensor,
    left_scale: torch.Tensor,
    right_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute INT8 [M,K] @ [N,K].T with INT32 dot and FP32 row scaling."""
    require_backend()
    if (
        left.device.type != "npu"
        or left.dtype != torch.int8
        or right.dtype != torch.int8
        or output_dtype not in (torch.float16, torch.bfloat16)
    ):
        raise ValueError("expected INT8 NPU codes and FP16 or BF16 output")
    validate_codes(left, left_scale, left.device)
    validate_codes(right, right_scale, left.device)
    if left.size(1) != right.size(1) or left.size(1) > 131071:
        raise ValueError("expected matching K within the INT32 accumulation range")
    output = left.new_empty((left.size(0), right.size(0)), dtype=output_dtype)
    scaled_int8_kernel[(triton.cdiv(left.size(0), 32), triton.cdiv(right.size(0), 64))](
        left,
        right,
        left_scale,
        right_scale,
        output,
        left.size(0),
        right.size(0),
        left.size(1),
        BLOCK_ROWS=32,
        BLOCK_COLUMNS=64,
        BLOCK_WIDTH=64,
    )
    return output
