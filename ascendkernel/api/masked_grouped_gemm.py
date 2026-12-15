"""Differentiable masked M-grouped GEMM built on the packed operator contract."""

from typing import Literal

import torch

from ascendkernel.api.grouped_gemm import GroupedGemmFunction


def masked_grouped_gemm(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    group_sizes: torch.Tensor,
    backend: Literal["auto", "reference", "cann", "native"] = "auto",
    strict: bool = True,
) -> torch.Tensor:
    """Multiply padded expert rows and return zeros beyond each valid row count.

    input_tensor is [experts,max_M,K], weight is [experts,N,K], and CPU int64
    group_sizes contains values in [0,max_M]. Invalid rows never affect output,
    input gradients, or weight gradients. Inputs are not mutated.
    """
    if input_tensor.ndim != 3 or weight.ndim != 3:
        raise ValueError("input_tensor and weight must be rank-3 tensors")
    if input_tensor.dtype != torch.bfloat16 or weight.dtype != input_tensor.dtype:
        raise ValueError("input_tensor and weight must share BF16 dtype")
    if not input_tensor.is_contiguous() or not weight.is_contiguous():
        raise ValueError("input_tensor and weight must be contiguous")
    if input_tensor.device != weight.device:
        raise ValueError("input_tensor and weight must share the device")
    expert_count, maximum_rows, reduction_size = input_tensor.shape
    if expert_count == 0 or weight.shape[0] != expert_count:
        raise ValueError("weight must have the same non-zero expert count")
    if weight.shape[2] != reduction_size:
        raise ValueError("input_tensor and weight must share reduction size")
    if group_sizes.ndim != 1 or group_sizes.dtype != torch.int64:
        raise ValueError("group_sizes must be one-dimensional int64")
    if group_sizes.device.type != "cpu" or not group_sizes.is_contiguous():
        raise ValueError("group_sizes must be contiguous and on CPU")
    if group_sizes.numel() != expert_count:
        raise ValueError("group_sizes must contain one entry per expert")
    if bool((group_sizes < 0).any()) or bool((group_sizes > maximum_rows).any()):
        raise ValueError("group_sizes entries must be within [0,max_M]")
    row_positions = torch.arange(maximum_rows, device=input_tensor.device)
    valid_rows = row_positions.unsqueeze(0) < group_sizes.to(
        input_tensor.device
    ).unsqueeze(1)
    masked_input = torch.where(
        valid_rows.unsqueeze(-1), input_tensor, torch.zeros_like(input_tensor)
    )
    full_group_sizes = torch.full(
        (expert_count,), maximum_rows, dtype=torch.int64, device="cpu"
    )
    output = GroupedGemmFunction.apply(
        masked_input.reshape(expert_count * maximum_rows, reduction_size),
        weight,
        full_group_sizes,
        backend,
        strict,
    ).reshape(expert_count, maximum_rows, weight.shape[1])
    return torch.where(valid_rows.unsqueeze(-1), output, torch.zeros_like(output))
