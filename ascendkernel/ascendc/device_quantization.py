"""Ascend C quantization and quantized attention compositions."""

from __future__ import annotations

from ascendkernel.ascendc.device_attention import flash_attention
from ascendkernel.ascendc.device_common import (
    core_program,
    dynamic_quant,
    gemm,
    quant_matmul,
    torch,
    vector_ops,
)


def quantize_int8(hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows with the Ascend C dynamic-quantization path."""
    return dynamic_quant(hidden_states)


def int8_gemm(
    left: torch.Tensor,
    right: torch.Tensor,
    right_scale: torch.Tensor,
    left_scale: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Run INT8 Cube multiplication and apply FP32 row scales."""
    if left_scale is None:
        left_scale = torch.ones(
            (left.size(-2), 1), dtype=torch.float32, device=left.device
        )
    if output_dtype is None:
        output_dtype = torch.bfloat16
    return quant_matmul(
        left,
        right,
        left_scale,
        right_scale,
        output_dtype=output_dtype,
    )


def clipped_swiglu(
    hidden_states: torch.Tensor,
    limit: float,
    alpha: float = 1.0,
    bias: float = 0.0,
) -> torch.Tensor:
    """Clip SwiGLU inputs before the Ascend C SiLU launch."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    values, gates = hidden_states.float().chunk(2, -1)
    values = values.clamp(-limit, limit)
    gates = gates.clamp(max=limit)
    if alpha == 0:
        activated = gates.sigmoid() * gates
    else:
        activated = vector_ops.activation(core_program, gates * alpha, "silu") / alpha
    return ((values + bias) * activated).to(hidden_states.dtype)


def quantize_fp8(hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows to the FP8 E4M3 reference format before a Cube launch."""
    if not torch.is_grad_enabled() or not hidden_states.requires_grad:
        rows = hidden_states.numel() // hidden_states.size(-1)
        width = hidden_states.size(-1)
        quantized = torch.empty(
            (rows, width), dtype=torch.float32, device=hidden_states.device
        )
        scale = torch.empty(rows, dtype=torch.float32, device=hidden_states.device)
        core_program("quantize_rows", rows, width, 2)(
            hidden_states.float().contiguous().reshape(rows, width), quantized, scale
        )
        return quantized.reshape_as(hidden_states), scale.reshape(
            hidden_states.shape[:-1]
        )
    scale = hidden_states.float().abs().amax(dim=-1).clamp_min(1e-8) / 448.0
    normalized = hidden_states.float() / scale.unsqueeze(-1)
    exponent = normalized.abs().clamp_min(1e-8).log2().floor()
    quantum = torch.where(exponent > -6, torch.pow(2.0, exponent - 3), 2e-9)
    quantized = torch.round(normalized / quantum) * quantum
    return quantized.clamp(-448.0, 448.0), scale


def quantize_fp4(hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows to signed four-bit values before a Cube launch."""
    if not torch.is_grad_enabled() or not hidden_states.requires_grad:
        rows = hidden_states.numel() // hidden_states.size(-1)
        width = hidden_states.size(-1)
        quantized = torch.empty(
            (rows, width), dtype=torch.int8, device=hidden_states.device
        )
        scale = torch.empty(rows, dtype=torch.float32, device=hidden_states.device)
        core_program("quantize_rows", rows, width, 1)(
            hidden_states.float().contiguous().reshape(rows, width), quantized, scale
        )
        return quantized.reshape_as(hidden_states), scale.reshape(
            hidden_states.shape[:-1]
        )
    scale = hidden_states.float().abs().amax(dim=-1).clamp_min(1e-8) / 7.0
    quantized = torch.round(hidden_states.float() / scale.unsqueeze(-1)).clamp(-7, 7)
    return quantized, scale


def fp8_gemm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Quantize, dequantize and multiply through the Ascend C Cube."""
    left_values, left_scale = quantize_fp8(left)
    right_values, right_scale = quantize_fp8(right)
    left_values = left_values * left_scale.unsqueeze(-1)
    right_values = right_values * right_scale.unsqueeze(-1)
    return gemm(left_values.to(left.dtype), right_values.to(right.dtype))


def fp4_gemm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Quantize, dequantize and multiply four-bit values through the Cube."""
    left_values, left_scale = quantize_fp4(left)
    right_values, right_scale = quantize_fp4(right)
    left_values = left_values * left_scale.unsqueeze(-1)
    right_values = right_values * right_scale.unsqueeze(-1)
    return gemm(left_values.to(left.dtype), right_values.to(right.dtype))


def quantized_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    precision: str = "fp8",
    scale: float | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Quantize QKV and run the Ascend C attention composition."""
    quantizer = {
        "int8": quantize_int8,
        "fp8": quantize_fp8,
        "fp4": quantize_fp4,
    }.get(precision)
    if quantizer is None:
        raise ValueError("precision must be int8, fp8, or fp4")
    query_values, query_scale = quantizer(query)
    key_values, key_scale = quantizer(key)
    value_values, value_scale = quantizer(value)
    query_values = query_values.to(query.dtype) * query_scale.to(query.dtype).unsqueeze(
        -1
    )
    key_values = key_values.to(key.dtype) * key_scale.to(key.dtype).unsqueeze(-1)
    value_values = value_values.to(value.dtype) * value_scale.to(value.dtype).unsqueeze(
        -1
    )
    return flash_attention(query_values, key_values, value_values, scale, is_causal)


def dequantize_paged_kv_cache(
    key_cache: torch.Tensor,
    key_scale: torch.Tensor,
    value_cache: torch.Tensor,
    value_scale: torch.Tensor,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize paged KV tensors on the NPU."""
    return (
        key_cache.to(output_dtype) * key_scale.to(output_dtype).unsqueeze(-1),
        value_cache.to(output_dtype) * value_scale.to(output_dtype).unsqueeze(-1),
    )


def quantize_paged_kv_cache(
    key_cache: torch.Tensor, value_cache: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize paged KV rows through the Ascend C dynamic quantizer."""
    key_quantized, key_scale = quantize_int8(key_cache)
    value_quantized, value_scale = quantize_int8(value_cache)
    return key_quantized, key_scale, value_quantized, value_scale
