"""Symmetric integer codes and finite floating-point grids in eager PyTorch."""

from typing import Literal

import torch

from ascendkernel.raw_torch.vector import validate_inputs


def quantize(
    values: torch.Tensor,
    bits: Literal[4, 8] = 8,
    *,
    axis: int | None = -1,
    scale: torch.Tensor | None = None,
    block_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return signed int8 codes and FP32 scales, reducing axis or last-axis blocks."""
    validate_inputs(values)
    if bits not in (4, 8):
        raise ValueError("integer quantization requires 4 or 8 bits")
    limit = 2 ** (bits - 1) - 1
    states = values.float()
    if block_size is not None:
        if block_size < 1 or axis != -1 or scale is not None:
            raise ValueError(
                "blocks require positive size and dynamic last-axis scaling"
            )
        states = torch.nn.functional.pad(states, (0, -values.size(-1) % block_size))
        states = states.unflatten(-1, (-1, block_size))
    if scale is None:
        maximum = states.abs().amax(dim=axis, keepdim=True)
        scale = torch.where(maximum == 0, 1.0, maximum / limit)
        # A rounded reciprocal scale can move an exact half step to either side.
        safe = torch.where(maximum == 0, 1.0, maximum)
        normalized = (states / safe) * limit
        lower = normalized.floor()
        midpoint = (lower + 0.5) * safe
        numerator = states * limit
        normalized = torch.where(
            numerator == midpoint, lower + 0.5, lower + (numerator > midpoint).float()
        )
    elif (
        scale.device != values.device
        or scale.dtype != torch.float32
        or torch.broadcast_shapes(scale.shape, values.shape) != values.shape
    ):
        raise ValueError("static scale must be broadcastable FP32 on the input device")
    else:
        normalized = states / scale
    codes = normalized.round().clamp(-limit, limit).to(torch.int8)
    if block_size is not None:
        return codes.flatten(-2)[..., : values.size(-1)].contiguous(), scale.squeeze(-1)
    return codes, scale


def dequantize(
    codes: torch.Tensor, scale: torch.Tensor, block_size: int | None = None
) -> torch.Tensor:
    """Expand block scales if needed and return FP32 values in logical layout."""
    if (
        codes.dtype != torch.int8
        or scale.dtype != torch.float32
        or scale.device != codes.device
    ):
        raise ValueError("expected int8 codes and matching FP32 scales")
    if block_size is not None:
        if (
            block_size <= 0
            or scale.size(-1) != (codes.size(-1) + block_size - 1) // block_size
        ):
            raise ValueError("incompatible block scale count")
        scale = scale.repeat_interleave(block_size, -1)[..., : codes.size(-1)]
    if torch.broadcast_shapes(scale.shape, codes.shape) != codes.shape:
        raise ValueError("scale must broadcast to codes")
    return codes.float() * scale


def pack_int4(codes: torch.Tensor) -> torch.Tensor:
    """Pack signed nibbles low first into uint8, zero padding the final odd lane."""
    if codes.dtype != torch.int8 or not codes.ndim:
        raise ValueError("expected int8 codes with a packing axis")
    values = codes.int().remainder(16)
    if codes.size(-1) % 2:
        values = torch.nn.functional.pad(values, (0, 1))
    return (values[..., ::2] + 16 * values[..., 1::2]).to(torch.uint8)


def unpack_int4(packed: torch.Tensor, width: int) -> torch.Tensor:
    """Unpack uint8 bytes as signed int8 codes with the original logical width."""
    if packed.dtype != torch.uint8 or width <= 0 or packed.size(-1) != (width + 1) // 2:
        raise ValueError("packed width must be ceil(width / 2) bytes")
    values = packed.int()
    lanes = torch.stack((values.remainder(16), values // 16), -1).flatten(-2)[
        ..., :width
    ]
    return torch.where(lanes >= 8, lanes - 16, lanes).to(torch.int8)


FORMATS = {
    "e2m1": (1, 0, 6.0),
    "e4m3": (3, -6, 448.0),
    "e5m2": (2, -14, 57344.0),
    "tf32": (10, -126, 3.4011621342146535e38),
}


def float_grid(
    values: torch.Tensor, format_name: Literal["e2m1", "e4m3", "e5m2", "tf32"]
) -> torch.Tensor:
    """Round finite values to a saturating binary format, represented in FP32."""
    validate_inputs(values)
    if format_name not in FORMATS:
        raise ValueError("unknown floating format")
    mantissa, minimum, limit = FORMATS[format_name]
    magnitude = values.float().abs().clamp_max(limit)
    # Form exact powers of two so ties remain ties on vector math backends.
    bits = magnitude.contiguous().view(torch.int32)
    if format_name == "tf32":
        rounded = (bits + 4095 + ((bits >> 13) & 1)) & -8192
        return values.float().sign() * rounded.view(torch.float32)
    exponent = (bits >> 23).clamp_min(127 + minimum)
    step = ((exponent - mantissa) << 23).view(torch.float32)
    return values.float().sign() * (magnitude / step).round().mul(step).clamp_max(limit)


def microscale(
    values: torch.Tensor, format_name: Literal["mxfp8", "mxfp4", "nvfp4"]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return FP32 grid values, block scales and a global multiplier."""
    if format_name not in ("mxfp8", "mxfp4", "nvfp4"):
        raise ValueError("unknown block floating format")
    validate_inputs(values)
    block_size = 16 if format_name == "nvfp4" else 32
    element_format = "e4m3" if format_name == "mxfp8" else "e2m1"
    limit = FORMATS[element_format][2]
    padded = torch.nn.functional.pad(
        values.float(), (0, -values.shape[-1] % block_size)
    )
    blocks = padded.unflatten(-1, (-1, block_size))
    maxima = blocks.abs().amax(-1)
    required = maxima / limit
    multiplier = values.new_ones((), dtype=torch.float32)
    if format_name == "nvfp4":
        maximum = maxima.amax()
        multiplier = torch.where(maximum > 0, maximum / (448 * limit), 1.0)
        scales = float_grid(
            maxima / torch.where(maximum > 0, maximum, 1.0) * 448, "e4m3"
        )
    else:
        bits = required.contiguous().view(torch.int32)
        exponents = ((bits + 8388607) >> 23).clamp(1, 254)
        scales = (exponents << 23).view(torch.float32)
    scales = torch.where(required == 0, 1.0, scales)
    divisor = scales.unsqueeze(-1)
    if format_name == "nvfp4":
        blocks = blocks / torch.where(maximum > 0, maximum, 1.0) * (448 * limit)
    codes = float_grid(blocks / torch.where(divisor == 0, 1.0, divisor), element_format)
    return codes.flatten(-2)[..., : values.size(-1)], scales, multiplier


def weight_only_gemm(
    states: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Multiply [M,K] by dequantized [N,K] weight rows, optionally nibble packed."""
    validate_inputs(states)
    if codes.dtype == torch.uint8:
        codes = unpack_int4(codes, states.size(-1))
    return states.float() @ dequantize(codes, scales).T


def scaled_gemm(
    left: torch.Tensor,
    right: torch.Tensor,
    left_scale: torch.Tensor,
    right_scale: torch.Tensor,
) -> torch.Tensor:
    """Multiply independently scaled [...,M,K] and [...,N,K] int8 code rows."""
    return dequantize(left, left_scale) @ dequantize(right, right_scale).transpose(
        -2, -1
    )


def quant_transpose(states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize matrix rows then materialize transposed codes and column scales."""
    codes, scales = quantize(states)
    return codes.T.contiguous(), scales.T.contiguous()
