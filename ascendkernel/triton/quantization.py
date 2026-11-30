"""Quantized matrix multiplication and attention for Ascend NPUs."""

from typing import Literal

from ascendkernel.triton.attention import flash_attention
from ascendkernel.triton.matmul import gemm
from ascendkernel.triton.normalization import require_backend, validate_vector_input

try:
    import torch
    import torch_npu
except ImportError as import_error:
    torch = None
    torch_npu = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


def quantize_int8(
    hidden_states: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Quantize each row to signed int8 with an FP32 scale."""
    require_backend()
    validate_vector_input(hidden_states)
    scale = hidden_states.float().abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    quantized = torch.round(hidden_states.float() / scale.unsqueeze(-1)).clamp(
        -127, 127
    )
    return quantized.to(torch.int8), scale


def int8_gemm(
    left: "torch.Tensor",
    right: "torch.Tensor",
    right_scale: "torch.Tensor",
    left_scale: "torch.Tensor | None" = None,
    output_dtype: "torch.dtype | None" = None,
) -> "torch.Tensor":
    """Run native INT8 matrix multiplication with per-channel scales."""
    require_backend()
    if left.dtype != torch.int8 or right.dtype != torch.int8:
        raise ValueError("left and right must be int8")
    if left.shape[-1] != right.shape[-2]:
        raise ValueError("left and right reduction dimensions must match")
    if right_scale.dtype != torch.float32 or right_scale.device != right.device:
        raise ValueError("right_scale must be FP32 and on the weight NPU")
    if left_scale is not None and left_scale.dtype != torch.float32:
        raise ValueError("left_scale must be FP32")
    output_dtype = torch.bfloat16 if output_dtype is None else output_dtype
    return torch_npu.npu_quant_matmul(
        left,
        right,
        right_scale,
        pertoken_scale=left_scale,
        output_dtype=output_dtype,
    )


def dequantize_fp8(
    quantized: "torch.Tensor", scale: "torch.Tensor", output_dtype: "torch.dtype"
) -> "torch.Tensor":
    """Convert FP8 E4M3 values to a floating-point activation dtype."""
    return quantized.to(output_dtype) * scale.to(output_dtype).unsqueeze(-1)


def quantize_fp8(
    hidden_states: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Quantize each row to FP8 E4M3 with an FP32 scale."""
    require_backend()
    validate_vector_input(hidden_states)
    scale = hidden_states.float().abs().amax(dim=-1).clamp(min=1e-8) / 448.0
    normalized = hidden_states.float() / scale.unsqueeze(-1)
    exponent = normalized.abs().clamp(min=1e-8).log2().floor()
    quantum = torch.where(exponent > -6, torch.pow(2.0, exponent - 3), 2e-9)
    quantized = torch.round(normalized / quantum) * quantum
    quantized = quantized.clamp(-448.0, 448.0)
    quantized = quantized + normalized - normalized.detach()
    return quantized, scale


def fp8_gemm(left: "torch.Tensor", right: "torch.Tensor") -> "torch.Tensor":
    """Evaluate an FP8 quantize-dequantize GEMM reference with autograd support."""
    require_backend()
    left_quantized, left_scale = quantize_fp8(left)
    right_quantized, right_scale = quantize_fp8(right)
    left_dequantized = dequantize_fp8(left_quantized, left_scale, left.dtype)
    right_dequantized = dequantize_fp8(right_quantized, right_scale, right.dtype)
    return gemm(left_dequantized, right_dequantized)


def quantize_fp4(
    hidden_states: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Quantize each row to signed four-bit integers with an FP32 scale."""
    require_backend()
    validate_vector_input(hidden_states)
    scale = hidden_states.float().abs().amax(dim=-1).clamp(min=1e-8) / 7.0
    normalized = hidden_states.float() / scale.unsqueeze(-1)
    quantized = torch.round(normalized).clamp(-7, 7).to(torch.int8)
    quantized = quantized + normalized - normalized.detach()
    return quantized, scale


def fp4_gemm(left: "torch.Tensor", right: "torch.Tensor") -> "torch.Tensor":
    """Evaluate an FP4 quantize-dequantize GEMM reference with autograd support."""
    require_backend()
    left_quantized, left_scale = quantize_fp4(left)
    right_quantized, right_scale = quantize_fp4(right)
    left_dequantized = left_quantized.to(left.dtype) * left_scale.to(
        left.dtype
    ).unsqueeze(-1)
    right_dequantized = right_quantized.to(right.dtype) * right_scale.to(
        right.dtype
    ).unsqueeze(-1)
    return gemm(left_dequantized, right_dequantized)


def quantized_flash_attention(
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    precision: Literal["int8", "fp8", "fp4"] = "fp8",
    scale: float | None = None,
    is_causal: bool = False,
) -> "torch.Tensor":
    """Evaluate attention after quantize-dequantize conversion of Q/K/V."""
    require_backend()
    if precision == "int8":
        query_quantized, query_scale = quantize_int8(query)
        key_quantized, key_scale = quantize_int8(key)
        value_quantized, value_scale = quantize_int8(value)
    elif precision == "fp8":
        query_quantized, query_scale = quantize_fp8(query)
        key_quantized, key_scale = quantize_fp8(key)
        value_quantized, value_scale = quantize_fp8(value)
    elif precision == "fp4":
        query_quantized, query_scale = quantize_fp4(query)
        key_quantized, key_scale = quantize_fp4(key)
        value_quantized, value_scale = quantize_fp4(value)
    else:
        raise ValueError("precision must be int8, fp8, or fp4")
    query_dequantized = query_quantized.to(query.dtype) * query_scale.to(
        query.dtype
    ).unsqueeze(-1)
    key_dequantized = key_quantized.to(key.dtype) * key_scale.to(key.dtype).unsqueeze(
        -1
    )
    value_dequantized = value_quantized.to(value.dtype) * value_scale.to(
        value.dtype
    ).unsqueeze(-1)
    return flash_attention(
        query_dequantized, key_dequantized, value_dequantized, scale, is_causal
    )
