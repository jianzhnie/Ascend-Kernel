"""Differentiable local routing primitives for expert-parallel communication."""

from dataclasses import dataclass
from typing import Literal

import torch

from ascendkernel.core.contracts.expert_parallel import RoutingContract


@dataclass(frozen=True, kw_only=True)
class RoutingAssignments:
    token_indices: torch.Tensor
    topk_slots: torch.Tensor
    expert_ids: torch.Tensor
    token_count: int


def build_assignments(expert_indices: torch.Tensor) -> RoutingAssignments:
    token_indices, topk_slots = (expert_indices >= 0).nonzero(as_tuple=True)
    return RoutingAssignments(
        token_indices=token_indices,
        topk_slots=topk_slots,
        expert_ids=expert_indices[token_indices, topk_slots],
        token_count=expert_indices.shape[0],
    )


def dispatch_reference(
    input_tensor: torch.Tensor, assignments: RoutingAssignments
) -> torch.Tensor:
    routing_matrix = torch.zeros(
        (assignments.token_indices.numel(), assignments.token_count),
        dtype=torch.float64,
    )
    if assignments.token_indices.numel():
        routing_matrix[
            torch.arange(assignments.token_indices.numel()),
            assignments.token_indices.cpu(),
        ] = 1
    return (routing_matrix @ input_tensor.cpu().double()).bfloat16()


def combine_reference(
    expert_output: torch.Tensor,
    routing_weights: torch.Tensor,
    assignments: RoutingAssignments,
) -> torch.Tensor:
    combine_matrix = torch.zeros(
        (assignments.token_count, assignments.token_indices.numel()),
        dtype=torch.float64,
    )
    if assignments.token_indices.numel():
        combine_matrix[
            assignments.token_indices.cpu(),
            torch.arange(assignments.token_indices.numel()),
        ] = routing_weights.cpu().double()[
            assignments.token_indices.cpu(), assignments.topk_slots.cpu()
        ]
    return (combine_matrix @ expert_output.cpu().double()).bfloat16()


def dispatch(
    input_tensor: torch.Tensor,
    expert_indices: torch.Tensor,
    routing_weights: torch.Tensor,
    expert_count: int,
    backend: Literal["reference", "cann"] = "cann",
) -> tuple[torch.Tensor, RoutingAssignments]:
    """Expand valid token/top-k assignments; negative expert IDs are dropped."""
    RoutingContract().validate(
        input_tensor, expert_indices, routing_weights, expert_count
    )
    assignments = build_assignments(expert_indices)
    if backend == "reference":
        return dispatch_reference(input_tensor, assignments), assignments
    if backend != "cann":
        raise ValueError("backend must be reference or cann")
    if input_tensor.device.type != "npu" or not torch.npu.is_available():
        raise RuntimeError(
            "CANN routing requires an available NPU; no fallback occurred"
        )
    return input_tensor.index_select(0, assignments.token_indices), assignments


def combine(
    expert_output: torch.Tensor,
    expert_indices: torch.Tensor,
    routing_weights: torch.Tensor,
    assignments: RoutingAssignments,
    backend: Literal["reference", "cann"] = "cann",
) -> torch.Tensor:
    """Apply routing weights and reduce expert outputs back to source tokens."""
    if expert_output.shape[0] != assignments.token_indices.numel():
        raise ValueError("expert_output rows must match valid assignment count")
    if backend == "reference":
        return combine_reference(expert_output, routing_weights, assignments)
    if backend != "cann":
        raise ValueError("backend must be reference or cann")
    if expert_output.device.type != "npu" or not torch.npu.is_available():
        raise RuntimeError(
            "CANN routing requires an available NPU; no fallback occurred"
        )
    selected_weights = routing_weights[
        assignments.token_indices, assignments.topk_slots
    ]
    weighted_output = expert_output * selected_weights.unsqueeze(-1).to(
        expert_output.dtype
    )
    output = torch.zeros(
        (assignments.token_count, expert_output.shape[1]),
        dtype=expert_output.dtype,
        device=expert_output.device,
    )
    return output.index_add(0, assignments.token_indices, weighted_output)
