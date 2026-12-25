"""HCCL variable-split expert dispatch and weighted combine with backward."""

from dataclasses import dataclass

import torch
import torch.distributed as distributed

from ascendkernel.api.expert_parallel import RoutingAssignments, build_assignments
from ascendkernel.core.contracts.expert_parallel import RoutingContract


@dataclass(frozen=True, kw_only=True)
class DistributedLayout:
    assignments: RoutingAssignments
    destination_order: torch.Tensor
    send_counts: tuple[int, ...]
    receive_counts: tuple[int, ...]
    received_metadata: torch.Tensor


def exchange_rows(
    input_tensor: torch.Tensor,
    send_counts: tuple[int, ...],
    receive_counts: tuple[int, ...],
) -> torch.Tensor:
    output = torch.empty(
        (sum(receive_counts), *input_tensor.shape[1:]),
        dtype=input_tensor.dtype,
        device=input_tensor.device,
    )
    distributed.all_to_all_single(
        output,
        input_tensor.contiguous(),
        output_split_sizes=list(receive_counts),
        input_split_sizes=list(send_counts),
    )
    return output


def prepare_layout(
    input_tensor: torch.Tensor, expert_indices: torch.Tensor, expert_count: int
) -> DistributedLayout:
    rank = distributed.get_rank()
    world_size = distributed.get_world_size()
    if expert_count % world_size != 0:
        raise ValueError("expert_count must be divisible by the process group size")
    assignments = build_assignments(expert_indices)
    experts_per_rank = expert_count // world_size
    destination_ranks = torch.div(
        assignments.expert_ids, experts_per_rank, rounding_mode="floor"
    )
    destination_order = torch.argsort(destination_ranks.float(), stable=True)
    sorted_destinations = destination_ranks[destination_order]
    send_counts_tensor = torch.bincount(sorted_destinations, minlength=world_size).to(
        torch.int64
    )
    gathered_counts = [torch.empty_like(send_counts_tensor) for _ in range(world_size)]
    distributed.all_gather(gathered_counts, send_counts_tensor)
    send_counts = tuple(int(value) for value in send_counts_tensor.cpu().tolist())
    receive_counts = tuple(
        int(source_counts[rank]) for source_counts in gathered_counts
    )
    sorted_tokens = assignments.token_indices[destination_order]
    sorted_slots = assignments.topk_slots[destination_order]
    sorted_experts = assignments.expert_ids[destination_order]
    source_rank = torch.full_like(sorted_tokens, rank)
    send_metadata = torch.stack(
        (source_rank, sorted_tokens, sorted_slots, sorted_experts), dim=1
    )
    received_metadata = exchange_rows(send_metadata, send_counts, receive_counts)
    return DistributedLayout(
        assignments=assignments,
        destination_order=destination_order,
        send_counts=send_counts,
        receive_counts=receive_counts,
        received_metadata=received_metadata,
    )


def restore_source_order(
    received_gradient: torch.Tensor, layout: DistributedLayout
) -> torch.Tensor:
    source_gradient = exchange_rows(
        received_gradient, layout.receive_counts, layout.send_counts
    )
    valid_gradient = torch.empty_like(source_gradient)
    valid_gradient.index_copy_(0, layout.destination_order, source_gradient)
    return valid_gradient


class DistributedDispatchFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        context: torch.autograd.function.FunctionCtx,
        input_tensor: torch.Tensor,
        layout: DistributedLayout,
    ) -> torch.Tensor:
        context.layout = layout
        sorted_input = input_tensor.index_select(
            0, layout.assignments.token_indices[layout.destination_order]
        )
        return exchange_rows(sorted_input, layout.send_counts, layout.receive_counts)

    @staticmethod
    def backward(
        context: torch.autograd.function.FunctionCtx, output_gradient: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        layout: DistributedLayout = context.layout
        torch.npu.current_stream().synchronize()
        valid_gradient = restore_source_order(output_gradient, layout)
        input_gradient = torch.zeros(
            (layout.assignments.token_count, output_gradient.shape[1]),
            dtype=output_gradient.dtype,
            device=output_gradient.device,
        )
        input_gradient.index_add_(0, layout.assignments.token_indices, valid_gradient)
        return input_gradient, None


class DistributedCombineFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        context: torch.autograd.function.FunctionCtx,
        expert_output: torch.Tensor,
        routing_weights: torch.Tensor,
        layout: DistributedLayout,
    ) -> torch.Tensor:
        context.layout = layout
        returned_output = restore_source_order(expert_output, layout)
        context.save_for_backward(returned_output, routing_weights)
        assignments = layout.assignments
        selected_weights = routing_weights[
            assignments.token_indices, assignments.topk_slots
        ]
        weighted_output = returned_output * selected_weights.unsqueeze(-1).to(
            returned_output.dtype
        )
        output = torch.zeros(
            (assignments.token_count, expert_output.shape[1]),
            dtype=expert_output.dtype,
            device=expert_output.device,
        )
        return output.index_add(0, assignments.token_indices, weighted_output)

    @staticmethod
    def backward(
        context: torch.autograd.function.FunctionCtx, output_gradient: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        layout: DistributedLayout = context.layout
        returned_output, routing_weights = context.saved_tensors
        assignments = layout.assignments
        valid_gradient = output_gradient.index_select(0, assignments.token_indices)
        selected_weights = routing_weights[
            assignments.token_indices, assignments.topk_slots
        ]
        weighted_gradient = valid_gradient * selected_weights.unsqueeze(-1).to(
            valid_gradient.dtype
        )
        sorted_gradient = weighted_gradient.index_select(0, layout.destination_order)
        torch.npu.current_stream().synchronize()
        expert_output_gradient = exchange_rows(
            sorted_gradient, layout.send_counts, layout.receive_counts
        )
        weight_values = (
            (valid_gradient.float() * returned_output.float())
            .sum(dim=1, dtype=torch.float32)
            .to(routing_weights.dtype)
        )
        weight_gradient = torch.zeros_like(routing_weights)
        flat_indices = (
            assignments.token_indices * routing_weights.shape[1]
            + assignments.topk_slots
        )
        weight_gradient.reshape(-1).index_copy_(0, flat_indices, weight_values)
        return expert_output_gradient, weight_gradient, None


def distributed_dispatch(
    input_tensor: torch.Tensor,
    expert_indices: torch.Tensor,
    routing_weights: torch.Tensor,
    expert_count: int,
) -> tuple[torch.Tensor, DistributedLayout]:
    """Dispatch BF16 tokens with explicit HCCL metadata and no host fallback."""
    RoutingContract().validate(
        input_tensor, expert_indices, routing_weights, expert_count
    )
    if not distributed.is_initialized():
        raise RuntimeError("HCCL process group is not initialized")
    layout = prepare_layout(input_tensor, expert_indices, expert_count)
    return DistributedDispatchFunction.apply(input_tensor, layout), layout


def distributed_combine(
    expert_output: torch.Tensor,
    routing_weights: torch.Tensor,
    layout: DistributedLayout,
) -> torch.Tensor:
    """Return expert outputs and apply source-side weighted reduction."""
    if expert_output.shape[0] != sum(layout.receive_counts):
        raise ValueError("expert_output rows must match the distributed receive count")
    return DistributedCombineFunction.apply(expert_output, routing_weights, layout)
