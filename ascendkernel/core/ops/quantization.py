"""Per-row INT8 calibration and integer or weight-only Cube projections."""

from __future__ import annotations

from ascendkernel.core.ops.matmul import gemm, product
from ascendkernel.core.ops.normalization import rms_norm, rows
from ascendkernel.core.ops.vector import activation, transpose_copy
from ascendkernel.core.runtime import Program, torch, validate

if torch is not None:
    from ascendkernel.raw_torch.quantization import unpack_int4


def dynamic_quant(
    program: Program,
    states: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    swiglu: bool = False,
    transpose: bool = False,
) -> tuple[torch.Tensor, ...]:
    """INT8 rows with unbiased ties, unit scale on zero and optional residual output."""
    validate(states)
    if (
        states.ndim < 2
        or (transpose and states.ndim != 2)
        or (swiglu and weight is not None)
    ):
        raise ValueError(
            "expected rows, a matrix for transpose and at most one transform"
        )
    x = states.float()
    if residual is not None:
        validate(states, residual)
        if weight is None or residual.shape != states.shape:
            raise ValueError("expected matching residual and normalization weight")
        x = x + residual.float()
    values = x
    if weight is not None:
        validate(states, weight)
        values = rms_norm(program, x, weight.float())
    if swiglu:
        values = activation(program, x, "swiglu")
    maximum = rows(program, values, "amax")
    safe = torch.where(maximum > 0, maximum, 1.0)
    scale = torch.where(maximum > 0, maximum / 127, 1.0)
    lower = (values / safe * 127).floor()
    midpoint = (lower + 0.5) * safe
    numerator = values * 127
    codes = torch.where(
        numerator == midpoint, lower + 0.5, lower + (numerator > midpoint).float()
    ).round()
    if transpose:
        codes = transpose_copy(program, codes)
        scale = scale.T
    result = (codes.to(torch.int8), scale)
    return result if residual is None else (*result, x.to(states.dtype))


def check_codes(codes: torch.Tensor, scale: torch.Tensor, device: torch.device) -> None:
    if (
        codes.device.type != "npu"
        or codes.device != device
        or scale.device != device
        or codes.ndim != 2
        or not codes.numel()
        or scale.shape != (codes.size(0), 1)
        or scale.dtype != torch.float32
    ):
        raise ValueError("expected NPU code rows and colocated FP32 [rows,1] scale")


def quant_matmul(
    program: Program,
    left: torch.Tensor,
    right: torch.Tensor,
    left_scale: torch.Tensor,
    right_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Project INT8 rows with INT32 accumulation and FP32 scaling."""
    check_codes(left, left_scale, left.device)
    check_codes(right, right_scale, left.device)
    if (
        left.dtype != torch.int8
        or right.dtype != torch.int8
        or output_dtype not in (torch.float16, torch.bfloat16)
        or left.size(1) != right.size(1)
        or left.size(1) > 131071
    ):
        raise ValueError("expected matching INT8 codes and FP16 or BF16 output")
    result = product(program, left[None], right.T[None])[0]
    return (result.float() * left_scale * right_scale.T).to(output_dtype)


def weight_only_gemm(
    program: Program, states: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Decode low-first signed INT4 or INT8 rows into FP32 before projection."""
    validate(states)
    check_codes(codes, scale, states.device)
    if (
        states.ndim != 2
        or states.dtype == torch.float32
        or codes.dtype not in (torch.uint8, torch.int8)
    ):
        raise ValueError("expected FP16/BF16 matrix with byte weights")
    if codes.dtype == torch.uint8:
        codes = unpack_int4(codes, states.size(1))
    return gemm(program, states.float(), (codes.float() * scale).T).to(states.dtype)
