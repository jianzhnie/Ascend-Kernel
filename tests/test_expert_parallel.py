"""Differential and adjoint tests for local expert routing primitives."""

import pytest
import torch

from ascendkernel.api.expert_parallel import (
    combine,
    combine_reference,
    dispatch,
    dispatch_reference,
)


def routing_inputs(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(42)
    input_tensor = torch.randn(
        (3, 5), device=device, dtype=torch.bfloat16, generator=generator
    )
    expert_indices = torch.tensor(
        [[0, 2], [1, -1], [0, 1]], device=device, dtype=torch.int64
    )
    routing_weights = torch.tensor(
        [[0.25, 0.75], [1.0, 0.0], [0.5, 0.5]], device=device, dtype=torch.float32
    )
    return input_tensor, expert_indices, routing_weights


def check_round_trip(backend: str, device: torch.device) -> None:
    input_tensor, expert_indices, routing_weights = routing_inputs(device)
    input_tensor.requires_grad_()
    routing_weights.requires_grad_()
    expanded, assignments = dispatch(
        input_tensor, expert_indices, routing_weights, 4, backend=backend
    )
    expected_expanded = dispatch_reference(input_tensor, assignments).to(device)
    torch.testing.assert_close(expanded, expected_expanded, rtol=0, atol=0)
    output = combine(
        expanded, expert_indices, routing_weights, assignments, backend=backend
    )
    expected = combine_reference(expanded, routing_weights, assignments).to(device)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    output_gradient = torch.randn_like(output)
    input_gradient, weight_gradient = torch.autograd.grad(
        output, (input_tensor, routing_weights), output_gradient
    )
    reference_input = input_tensor.detach().clone().requires_grad_()
    reference_weights = routing_weights.detach().clone().requires_grad_()
    reference_expanded = reference_input.index_select(0, assignments.token_indices)
    reference_output = combine_reference(
        reference_expanded, reference_weights, assignments
    ).to(device)
    expected_gradients = torch.autograd.grad(
        reference_output, (reference_input, reference_weights), output_gradient
    )
    torch.testing.assert_close(input_gradient, expected_gradients[0], rtol=0, atol=0)
    torch.testing.assert_close(
        weight_gradient, expected_gradients[1], rtol=2e-2, atol=2e-2
    )
    if device.type == "npu":
        torch.npu.synchronize()


def test_reference_dispatch_combine_and_gradients() -> None:
    check_round_trip("reference", torch.device("cpu"))


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_cann_dispatch_combine_and_gradients() -> None:
    check_round_trip("cann", torch.device("npu"))


def test_zero_weight_and_dropped_slot_conserve_assignments() -> None:
    input_tensor, expert_indices, routing_weights = routing_inputs(torch.device("cpu"))
    expanded, assignments = dispatch(
        input_tensor, expert_indices, routing_weights, 4, "reference"
    )
    assert assignments.token_indices.tolist() == [0, 0, 1, 2, 2]
    output = combine(
        expanded, expert_indices, routing_weights, assignments, "reference"
    )
    assert output.shape == input_tensor.shape
    assert assignments.expert_ids.tolist() == [0, 2, 1, 0, 1]


def test_strict_cann_rejects_cpu_input() -> None:
    input_tensor, expert_indices, routing_weights = routing_inputs(torch.device("cpu"))
    with pytest.raises(RuntimeError, match="no fallback"):
        dispatch(input_tensor, expert_indices, routing_weights, 4, "cann")


def test_empty_tokens_are_supported() -> None:
    input_tensor = torch.empty((0, 5), dtype=torch.bfloat16)
    expert_indices = torch.empty((0, 2), dtype=torch.int64)
    routing_weights = torch.empty((0, 2), dtype=torch.float32)
    expanded, assignments = dispatch(
        input_tensor, expert_indices, routing_weights, 4, "reference"
    )
    output = combine(
        expanded, expert_indices, routing_weights, assignments, "reference"
    )
    assert output.shape == (0, 5)
