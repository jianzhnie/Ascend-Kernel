"""Ascend dense, grouped and quantized matrix products in logical ND layout."""

import torch

from ascendkernel.core.dispatch.grouped_gemm import CannGroupedGemmBackend
from ascendkernel.raw_torch.quantization import unpack_int4
from ascendkernel.torch_npu.runtime import HALF, backend


def linear(
    states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Project [M,K] using [N,K] rows and optional [N] bias."""
    if states.ndim != 2 or weight.ndim != 2 or states.size(1) != weight.size(1):
        raise ValueError("linear expects [M,K] and [N,K]")
    if bias is not None and bias.shape != weight.shape[:1]:
        raise ValueError("expected one bias per output")
    extension = backend(states, weight, *(() if bias is None else (bias,)))
    return extension.npu_linear(states, weight, bias)


def gemm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Compute [M,K] @ [K,N] via explicit NPU linear dispatch."""
    if right.ndim != 2:
        raise ValueError("expected [K,N] weight")
    return linear(left, right.T)


def projections(
    states: torch.Tensor, *weights: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Project packed [sum(N),K] weights and expose separate output views."""
    if not weights:
        raise ValueError("at least one weight is required")
    return linear(states, torch.cat(weights)).split([w.size(0) for w in weights], -1)


def bmm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Run equal-batch [B,M,K] @ [B,K,N], including strided inputs."""
    if (
        left.ndim != 3
        or right.ndim != 3
        or left.size(0) != right.size(0)
        or left.size(-1) != right.size(1)
    ):
        raise ValueError("expected [B,M,K] and [B,K,N]")
    return backend(left, right).npu_bmmV2(left, right, [])


def grouped_gemm(
    states: torch.Tensor, weights: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """Multiply [M,K] and [G,K,N] with CPU int64 row counts, including empty groups."""
    if states.ndim != 2 or weights.ndim != 3 or states.size(1) != weights.size(1):
        raise ValueError("expected [M,K] and [G,K,N]")
    if (
        counts.device.type != "cpu"
        or counts.dtype != torch.int64
        or counts.shape != weights.shape[:1]
    ):
        raise ValueError("expected one CPU int64 count per group")
    if (counts < 0).any() or counts.sum() != states.size(0):
        raise ValueError("group counts must be nonnegative and sum to M")
    backend(states, weights, dtypes=HALF)
    return CannGroupedGemmBackend().forward(states, weights.transpose(1, 2), counts)


def dynamic_quant(states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Produce per-row INT8 values and FP32 [...,1] scales, unit for zero rows."""
    if states.ndim < 2:
        raise ValueError("expected at least a row and a feature dimension")
    codes, scale = backend(states, dtypes=HALF).npu_dynamic_quant(states)
    scale = scale.unsqueeze(-1)
    return codes, torch.where(scale == 0, 1.0, scale)


def quant_matmul(
    left: torch.Tensor,
    right: torch.Tensor,
    left_scale: torch.Tensor,
    right_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """INT8 [M,K] by [N,K] with per-row scales, returning FP16 or BF16."""
    if output_dtype not in HALF:
        raise ValueError("expected FP16 or BF16 output")
    if left.ndim != 2 or right.ndim != 2 or left.size(1) != right.size(1):
        raise ValueError("expected two INT8 matrices with matching K")
    for codes, scale in ((left, left_scale), (right, right_scale)):
        if (
            scale.shape != (codes.size(0), 1)
            or scale.dtype != torch.float32
            or scale.device != codes.device
        ):
            raise ValueError("expected [rows,1] FP32 scales on the same NPU")
    extension = backend(left, right, dtypes=(torch.int8,))
    return extension.npu_quant_matmul(
        left,
        right.T,
        right_scale.flatten(),
        pertoken_scale=left_scale.flatten(),
        output_dtype=output_dtype,
    )


def weight_only_gemm(
    states: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """W8A16 projection with [N,K] INT8 rows and [N,1] weight scales."""
    if (
        states.ndim != 2
        or codes.ndim != 2
        or states.size(-1) != codes.size(-1)
        or scale.shape != (codes.size(0), 1)
    ):
        raise ValueError("incompatible weight-only projection")
    if (
        codes.dtype != torch.int8
        or codes.device != states.device
        or scale.device != states.device
        or scale.dtype != torch.float32
    ):
        raise ValueError("expected colocated INT8 weights and FP32 scales")
    extension = backend(states, dtypes=HALF)
    return extension.npu_weight_quant_batchmatmul(
        states, codes.T, scale.T.to(states.dtype)
    )


def weight_int4_gemm(
    states: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Project using low-nibble-first [N,K/2] bytes and FP32 channel scales."""
    if (
        states.ndim != 2
        or packed.ndim != 2
        or packed.size(0) % 8
        or packed.size(1) * 2 != states.size(1)
        or packed.dtype != torch.uint8
        or scale.shape != (packed.size(0), 1)
        or scale.dtype != torch.float32
    ):
        raise ValueError(
            "expected packed INT4 rows, N divisible by eight and FP32 scales"
        )
    if packed.device != states.device or scale.device != states.device:
        raise ValueError("weights and scales must be on the activation device")
    extension = backend(states, dtypes=HALF)
    codes = unpack_int4(packed, states.size(1))
    weights = extension.npu_convert_weight_to_int4pack(codes.T.contiguous().int())
    return extension.npu_weight_quant_batchmatmul(
        states, weights, scale.T.to(states.dtype)
    )


def quant_transpose(states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialize INT8 [K,M] codes and FP32 [1,M] column scales."""
    if states.ndim != 2:
        raise ValueError("quantized transpose expects a matrix")
    codes, scales = dynamic_quant(states)
    return codes.T.contiguous(), scales.T.contiguous()
