"""Differentiable K-grouped GEMM with explicit backend selection."""

from typing import Literal

import torch

from ascendkernel.core.dispatch.k_grouped_gemm import (
    KGroupedGemmBackend,
    select_k_grouped_gemm_backend,
)


class KGroupedGemmFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        context: torch.autograd.function.FunctionCtx,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
        backend_name: Literal["auto", "reference", "cann", "native"],
        strict: bool,
    ) -> torch.Tensor:
        backend = select_k_grouped_gemm_backend(
            backend_name, input_tensor.device.type, strict
        )
        context.backend = backend
        context.save_for_backward(input_tensor, weight, group_sizes)
        return backend.forward(input_tensor, weight, group_sizes)

    @staticmethod
    def backward(
        context: torch.autograd.function.FunctionCtx, output_gradient: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        input_tensor, weight, group_sizes = context.saved_tensors
        backend: KGroupedGemmBackend = context.backend
        input_gradient = backend.input_gradient(output_gradient, weight, group_sizes)
        weight_gradient = backend.weight_gradient(
            output_gradient, input_tensor, group_sizes
        )
        return input_gradient, weight_gradient, None, None, None


def k_grouped_gemm(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    group_sizes: torch.Tensor,
    backend: Literal["auto", "reference", "cann", "native"] = "auto",
    strict: bool = True,
) -> torch.Tensor:
    """Return per-group input[:, K_e] @ weight[e, K_e, :] with FP32 NPU accumulation.

    input_tensor is [M,sum(K_e)], weight is [experts,max_K,N], and CPU int64
    group_sizes defines K segments. Only the first K_e weight rows are read;
    dW has the same padded layout with zeros beyond K_e. Outputs are [experts,M,N].
    """
    if input_tensor.ndim != 2 or weight.ndim != 3:
        raise ValueError("input_tensor must be 2D and weight must be 3D")
    if input_tensor.dtype != torch.bfloat16 or weight.dtype != input_tensor.dtype:
        raise ValueError("input_tensor and weight must share BF16 dtype")
    if not input_tensor.is_contiguous() or not weight.is_contiguous():
        raise ValueError("input_tensor and weight must be contiguous")
    if input_tensor.device != weight.device:
        raise ValueError("input_tensor and weight must share the device")
    if group_sizes.numel() and int(group_sizes.max()) > weight.shape[1]:
        raise ValueError("weight must have at least max(group_sizes) reduction rows")
    if group_sizes.ndim != 1 or group_sizes.dtype != torch.int64:
        raise ValueError("group_sizes must be one-dimensional int64")
    if group_sizes.device.type != "cpu" or not group_sizes.is_contiguous():
        raise ValueError("group_sizes must be contiguous and on CPU")
    if group_sizes.numel() != weight.shape[0]:
        raise ValueError("group_sizes must contain one entry per expert")
    if bool((group_sizes < 0).any()):
        raise ValueError("group_sizes entries must be non-negative")
    if int(group_sizes.sum()) != input_tensor.shape[1]:
        raise ValueError("group_sizes must sum to input_tensor reduction columns")
    return KGroupedGemmFunction.apply(
        input_tensor, weight, group_sizes, backend, strict
    )
