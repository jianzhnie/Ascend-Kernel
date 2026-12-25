"""Differentiable dense GEMM with explicit backend selection."""

from typing import Literal

import torch

from ascendkernel.core.contracts.gemm import GemmContract
from ascendkernel.core.dispatch.gemm import GemmBackend, select_gemm_backend


class UnifiedGemmFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        context: torch.autograd.function.FunctionCtx,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        backend_name: Literal["auto", "reference", "cann", "native"],
        strict: bool,
    ) -> torch.Tensor:
        backend = select_gemm_backend(backend_name, input_tensor.device.type, strict)
        context.backend = backend
        context.save_for_backward(input_tensor, weight)
        return backend.forward(input_tensor, weight)

    @staticmethod
    def backward(
        context: torch.autograd.function.FunctionCtx, output_gradient: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        input_tensor, weight = context.saved_tensors
        backend: GemmBackend = context.backend
        input_gradient = backend.input_gradient(output_gradient, weight)
        weight_gradient = backend.weight_gradient(output_gradient, input_tensor)
        return input_gradient, weight_gradient, None, None


def gemm(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    backend: Literal["auto", "reference", "cann", "native"] = "auto",
    strict: bool = True,
) -> torch.Tensor:
    """Return input_tensor @ weight.T with BF16 storage and FP32 NPU accumulation.

    Inputs are contiguous rank-2 CPU or NPU tensors and are never mutated.
    """
    GemmContract().validate(input_tensor, weight)
    return UnifiedGemmFunction.apply(input_tensor, weight, backend, strict)
