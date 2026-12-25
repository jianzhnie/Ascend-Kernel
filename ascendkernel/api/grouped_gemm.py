"""Differentiable M-grouped GEMM with explicit backend selection."""

from typing import Literal

import torch

from ascendkernel.core.contracts.gemm import GroupedGemmContract
from ascendkernel.core.dispatch.grouped_gemm import (
    GroupedGemmBackend,
    select_grouped_gemm_backend,
)


class GroupedGemmFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        context: torch.autograd.function.FunctionCtx,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
        backend_name: Literal["auto", "reference", "cann", "native"],
        strict: bool,
    ) -> torch.Tensor:
        backend = select_grouped_gemm_backend(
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
        backend: GroupedGemmBackend = context.backend
        input_gradient = backend.input_gradient(output_gradient, weight, group_sizes)
        weight_gradient = backend.weight_gradient(
            output_gradient, input_tensor, group_sizes
        )
        return input_gradient, weight_gradient, None, None, None


def grouped_gemm(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    group_sizes: torch.Tensor,
    backend: Literal["auto", "reference", "cann", "native"] = "auto",
    strict: bool = True,
) -> torch.Tensor:
    """Multiply packed token groups by expert weights using FP32 NPU accumulation.

    input_tensor is [total_tokens, K], weight is [experts, N, K], and int64
    group_sizes contains one non-negative token count per expert on CPU or the same NPU.
    The result is [total_tokens, N]. Inputs are never mutated and expert order is
    preserved.
    """
    GroupedGemmContract().validate(input_tensor, weight, group_sizes)
    return GroupedGemmFunction.apply(input_tensor, weight, group_sizes, backend, strict)
