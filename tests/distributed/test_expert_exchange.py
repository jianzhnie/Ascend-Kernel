"""Multi-process HCCL differential tests for expert dispatch and combine."""

import os

import pytest
import torch
import torch.distributed as distributed

pytest.importorskip("torch_npu")

from ascendkernel.distributed.buffer import EPBuffer
from ascendkernel.distributed.communication import (
    destroy_process_group,
    initialize_process_group,
    rank_environment,
)
from ascendkernel.distributed.expert_parallel import (
    distributed_combine,
    distributed_dispatch,
)

pytestmark = pytest.mark.npu


def gather_tensors(tensor: torch.Tensor) -> list[torch.Tensor]:
    outputs = [torch.empty_like(tensor) for _ in range(distributed.get_world_size())]
    distributed.all_gather(outputs, tensor)
    return outputs


@pytest.mark.skipif("RANK" not in os.environ, reason="requires torchrun")
def test_hccl_dispatch_combine_matches_global_reference() -> None:
    rank, world_size, local_rank = rank_environment()
    initialize_process_group(rank, world_size, local_rank)
    device = torch.device("npu", local_rank)
    generator = torch.Generator(device=device).manual_seed(42 + rank)
    token_count = 3
    hidden_size = 5
    expert_count = 4 * world_size
    input_tensor = torch.randn(
        (token_count, hidden_size),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ).requires_grad_()
    if rank == 0:
        index_values = [[0, expert_count - 1], [1, -1], [0, 1]]
    else:
        index_values = [[rank] * 2, [expert_count - 1, rank], [-1, -1]]
    expert_indices = torch.tensor(index_values, dtype=torch.int64, device=device)
    routing_weights = torch.tensor(
        [[0.25, 0.75], [1.0, 0.0], [0.5, 0.5]],
        dtype=torch.float32,
        device=device,
    ).requires_grad_()
    expanded, layout = distributed_dispatch(
        input_tensor, expert_indices, routing_weights, expert_count
    )
    gathered_inputs = gather_tensors(input_tensor.detach())
    gathered_indices = gather_tensors(expert_indices)
    gathered_weights = gather_tensors(routing_weights.detach())
    expected_rows = []
    for source_rank in range(world_size):
        source_indices = gathered_indices[source_rank]
        valid_tokens, valid_slots = (source_indices >= 0).nonzero(as_tuple=True)
        valid_experts = source_indices[valid_tokens, valid_slots]
        destinations = valid_experts // (expert_count // world_size)
        for position in (destinations == rank).nonzero().flatten().tolist():
            expected_rows.append(gathered_inputs[source_rank][valid_tokens[position]])
    if expected_rows:
        expected_expanded = torch.stack(expected_rows)
    else:
        expected_expanded = torch.empty(
            (0, hidden_size), dtype=torch.bfloat16, device=device
        )
    torch.testing.assert_close(expanded, expected_expanded, rtol=0, atol=0)
    gathered_metadata: list[torch.Tensor | None] = [None] * world_size
    distributed.all_gather_object(gathered_metadata, layout.received_metadata.cpu())
    all_metadata = torch.cat(
        [metadata for metadata in gathered_metadata if metadata is not None]
    )
    assignment_ids = {
        (int(row[0]), int(row[1]), int(row[2]), int(row[3])) for row in all_metadata
    }
    assert len(assignment_ids) == all_metadata.shape[0]
    assert sum(indices.ge(0).sum() for indices in gathered_indices) == len(
        assignment_ids
    )

    output = distributed_combine(expanded, routing_weights, layout)
    output_gradient = torch.randn(
        output.shape, dtype=output.dtype, device=device, generator=generator
    )
    input_gradient, weight_gradient = torch.autograd.grad(
        output, (input_tensor, routing_weights), output_gradient
    )
    gathered_gradients = gather_tensors(output_gradient)
    reference_inputs = [
        tensor.cpu().double().requires_grad_() for tensor in gathered_inputs
    ]
    reference_weights = [
        tensor.cpu().double().requires_grad_() for tensor in gathered_weights
    ]
    reference_loss = torch.zeros((), dtype=torch.float64)
    for source_rank in range(world_size):
        valid_mask = (gathered_indices[source_rank] >= 0).cpu()
        masked_weights = reference_weights[source_rank] * valid_mask
        reference_output = (
            reference_inputs[source_rank] * masked_weights.sum(dim=1, keepdim=True)
        ).bfloat16()
        reference_loss = (
            reference_loss
            + (
                reference_output.double()
                * gathered_gradients[source_rank].cpu().double()
            ).sum()
        )
    expected_gradients = torch.autograd.grad(
        reference_loss, (*reference_inputs, *reference_weights)
    )
    torch.testing.assert_close(
        input_gradient.cpu().double(),
        expected_gradients[rank],
        rtol=2e-2,
        atol=2e-2,
    )
    torch.testing.assert_close(
        weight_gradient.cpu().double(),
        expected_gradients[world_size + rank],
        rtol=2e-2,
        atol=2e-2,
    )
    torch.npu.synchronize()


@pytest.mark.skipif("RANK" not in os.environ, reason="requires torchrun")
def test_hccl_empty_source_rank() -> None:
    rank, world_size, local_rank = rank_environment()
    initialize_process_group(rank, world_size, local_rank)
    device = torch.device("npu", local_rank)
    input_tensor = torch.ones((2, 4), dtype=torch.bfloat16, device=device)
    if world_size > 1 and rank == world_size - 1:
        expert_indices = torch.full((2, 2), -1, dtype=torch.int64, device=device)
    else:
        expert_indices = torch.zeros((2, 2), dtype=torch.int64, device=device)
    routing_weights = torch.ones((2, 2), dtype=torch.float32, device=device)
    expanded, layout = distributed_dispatch(
        input_tensor, expert_indices, routing_weights, world_size
    )
    output = distributed_combine(expanded, routing_weights, layout)
    if world_size > 1 and rank == world_size - 1:
        assert sum(layout.send_counts) == 0
        assert expanded.shape[0] == 0
        torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0)
    else:
        torch.testing.assert_close(output, torch.full_like(output, 2), rtol=0, atol=0)
    torch.npu.synchronize()


@pytest.mark.skipif("RANK" not in os.environ, reason="requires torchrun")
def test_epbuffer_async_concurrent_microbatches() -> None:
    rank, world_size, local_rank = rank_environment()
    initialize_process_group(rank, world_size, local_rank)
    device = torch.device("npu", local_rank)
    buffer = EPBuffer(
        distributed.group.WORLD,
        num_max_tokens_per_rank=4,
        hidden=5,
        num_topk=2,
        explicitly_destroy=True,
    )
    generator = torch.Generator(device=device).manual_seed(100 + rank)
    expert_indices = torch.tensor(
        [[rank, world_size - 1], [0, -1], [rank, rank]],
        dtype=torch.int64,
        device=device,
    )
    routing_weights = torch.tensor(
        [[0.25, 0.75], [1.0, 0.0], [0.5, 0.5]],
        dtype=torch.float32,
        device=device,
    )
    first_input = torch.randn(
        (3, 5), dtype=torch.bfloat16, device=device, generator=generator
    )
    second_input = torch.randn(
        (3, 5), dtype=torch.bfloat16, device=device, generator=generator
    )
    first_pending = buffer.dispatch(
        first_input,
        expert_indices,
        routing_weights,
        world_size * 2,
        async_with_compute_stream=True,
    )
    second_pending = buffer.dispatch(
        second_input,
        expert_indices,
        routing_weights,
        world_size * 2,
        previous_event=first_pending,
        async_with_compute_stream=True,
    )
    first_expanded, _, _, first_handle = first_pending.wait()
    second_expanded, _, _, second_handle = second_pending.wait()
    first_combine = buffer.combine(
        first_expanded,
        first_handle,
        routing_weights,
        async_with_compute_stream=True,
    )
    second_combine = buffer.combine(
        second_expanded,
        second_handle,
        routing_weights,
        previous_event=first_combine,
        async_with_compute_stream=True,
    )
    second_output = second_combine.wait()[0]
    first_output = first_combine.wait()[0]
    valid_weights = routing_weights * (expert_indices >= 0)
    expected_first = (first_input * valid_weights.sum(dim=1, keepdim=True)).bfloat16()
    expected_second = (second_input * valid_weights.sum(dim=1, keepdim=True)).bfloat16()
    torch.testing.assert_close(first_output, expected_first, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(second_output, expected_second, rtol=2e-2, atol=2e-2)
    torch.npu.synchronize()
    buffer.destroy()
    with pytest.raises(RuntimeError, match="destroyed"):
        buffer.dispatch(first_input, expert_indices, routing_weights, world_size * 2)
    destroy_process_group()


@pytest.mark.skipif("RANK" not in os.environ, reason="requires torchrun")
@pytest.mark.parametrize("async_stream", [False, True])
def test_epbuffer_repeated_async_microbatches(async_stream: bool) -> None:
    rank, world_size, local_rank = rank_environment()
    initialize_process_group(rank, world_size, local_rank)
    device = torch.device("npu", local_rank)
    buffer = EPBuffer(
        distributed.group.WORLD,
        num_max_tokens_per_rank=4,
        hidden=5,
        num_topk=2,
        explicitly_destroy=True,
    )
    generator = torch.Generator(device=device).manual_seed(200 + rank)
    expert_indices = torch.tensor(
        [[rank, world_size - 1], [0, -1], [rank, rank]],
        dtype=torch.int64,
        device=device,
    )
    routing_weights = torch.tensor(
        [[0.25, 0.75], [1.0, 0.0], [0.5, 0.5]],
        dtype=torch.float32,
        device=device,
    )
    previous_event = None
    for _ in range(8):
        input_tensor = torch.randn(
            (3, 5), dtype=torch.bfloat16, device=device, generator=generator
        )
        pending_dispatch = buffer.dispatch(
            input_tensor,
            expert_indices,
            routing_weights,
            world_size * 2,
            previous_event=previous_event,
            async_with_compute_stream=async_stream,
        )
        expanded, _, _, handle = pending_dispatch.wait()
        pending_combine = buffer.combine(
            expanded,
            handle,
            routing_weights,
            async_with_compute_stream=async_stream,
        )
        output = pending_combine.wait()[0]
        valid_weights = routing_weights * (expert_indices >= 0)
        expected = (input_tensor * valid_weights.sum(dim=1, keepdim=True)).bfloat16()
        torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)
        previous_event = pending_combine
    torch.npu.synchronize()
    buffer.destroy()
    destroy_process_group()


@pytest.mark.skipif("RANK" not in os.environ, reason="requires torchrun")
def test_epbuffer_async_backward_matches_reference() -> None:
    rank, world_size, local_rank = rank_environment()
    initialize_process_group(rank, world_size, local_rank)
    device = torch.device("npu", local_rank)
    buffer = EPBuffer(
        distributed.group.WORLD,
        num_max_tokens_per_rank=4,
        hidden=5,
        num_topk=2,
        explicitly_destroy=True,
    )
    generator = torch.Generator(device=device).manual_seed(300 + rank)
    input_tensor = torch.randn(
        (3, 5), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    expert_indices = torch.tensor(
        [[rank, world_size - 1], [0, -1], [rank, rank]],
        dtype=torch.int64,
        device=device,
    )
    routing_weights = torch.tensor(
        [[0.25, 0.75], [1.0, 0.0], [0.5, 0.5]],
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    pending_dispatch = buffer.dispatch(
        input_tensor,
        expert_indices,
        routing_weights,
        world_size * 2,
        async_with_compute_stream=True,
    )
    expanded, _, _, handle = pending_dispatch.wait()
    pending_combine = buffer.combine(
        expanded, handle, routing_weights, async_with_compute_stream=True
    )
    output = pending_combine.wait()[0]
    output_gradient = torch.randn(
        output.shape, dtype=output.dtype, device=device, generator=generator
    )
    input_gradient, weight_gradient = torch.autograd.grad(
        output, (input_tensor, routing_weights), output_gradient
    )
    reference_input = input_tensor.detach().cpu().double().requires_grad_()
    reference_weights = routing_weights.detach().cpu().double().requires_grad_()
    valid_mask = (expert_indices >= 0).cpu()
    expected = (
        reference_input * (reference_weights * valid_mask).sum(dim=1, keepdim=True)
    ).bfloat16()
    expected_gradients = torch.autograd.grad(
        expected, (reference_input, reference_weights), output_gradient.cpu().double()
    )
    torch.testing.assert_close(
        output.cpu().double(), expected.double(), rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(
        input_gradient.cpu().double(), expected_gradients[0], rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(
        weight_gradient.cpu().double(), expected_gradients[1], rtol=2e-2, atol=2e-2
    )
    torch.npu.synchronize()
    buffer.destroy()
    destroy_process_group()
