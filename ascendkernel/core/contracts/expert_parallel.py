"""Routing input contract for BF16 expert-parallel dispatch and combine."""

from dataclasses import dataclass

import torch

from ascendkernel.core.contracts.common import is_finite


@dataclass(frozen=True, kw_only=True)
class RoutingContract:
    def validate(
        self,
        input_tensor: torch.Tensor,
        expert_indices: torch.Tensor,
        routing_weights: torch.Tensor,
        expert_count: int,
    ) -> None:
        if input_tensor.ndim != 2 or input_tensor.dtype != torch.bfloat16:
            raise ValueError("input_tensor must be a rank-2 BF16 tensor")
        if expert_indices.ndim != 2 or expert_indices.dtype != torch.int64:
            raise ValueError("expert_indices must be a rank-2 int64 tensor")
        if routing_weights.shape != expert_indices.shape:
            raise ValueError("routing_weights must match expert_indices shape")
        if routing_weights.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("routing_weights must use BF16 or FP32 dtype")
        if input_tensor.shape[0] != expert_indices.shape[0]:
            raise ValueError("input and routing token counts must match")
        if (
            input_tensor.device != expert_indices.device
            or input_tensor.device != routing_weights.device
        ):
            raise ValueError("input and routing tensors must share a device")
        if (
            not input_tensor.is_contiguous()
            or not expert_indices.is_contiguous()
            or not routing_weights.is_contiguous()
        ):
            raise ValueError("input and routing tensors must be contiguous")
        if expert_count <= 0:
            raise ValueError("expert_count must be positive")
        if not is_finite(input_tensor) or not is_finite(routing_weights):
            raise ValueError("input and routing weights must be finite")
        valid_indices = expert_indices[expert_indices >= 0]
        if valid_indices.numel() and int(valid_indices.max()) >= expert_count:
            raise ValueError("expert indices must be -1 or smaller than expert_count")
