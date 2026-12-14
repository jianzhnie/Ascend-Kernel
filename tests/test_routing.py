"""TopK routing differential, tie, and gradient tests."""

import pytest
import torch

from ascendkernel.api.routing import moe_topk_route, routing_reference


def check_routing(backend: str, device: torch.device) -> None:
    scores = torch.tensor(
        [[1, 2, 2, 0], [3, 1, 3, 3], [-1, -2, 0, -3]],
        dtype=torch.bfloat16,
        device=device,
    ).requires_grad_()
    weights, indices = moe_topk_route(scores, 3, backend=backend)
    expected_weights, expected_indices = routing_reference(scores, 3)
    torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(weights.cpu(), expected_weights, rtol=0, atol=0)
    output_gradient = torch.randn_like(weights)
    score_gradient = torch.autograd.grad(weights, scores, output_gradient)[0]
    reference_scores = scores.detach().cpu().double().requires_grad_()
    reference_weights, _ = routing_reference(reference_scores, 3)
    expected_gradient = torch.autograd.grad(
        reference_weights, reference_scores, output_gradient.cpu().double()
    )[0]
    torch.testing.assert_close(
        score_gradient.cpu().double(), expected_gradient, rtol=2e-2, atol=2e-2
    )
    if device.type == "npu":
        torch.npu.synchronize()


def test_reference_routing_ties_and_gradients() -> None:
    check_routing("reference", torch.device("cpu"))


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_cann_routing_ties_and_gradients() -> None:
    check_routing("cann", torch.device("npu"))


def test_routing_rejects_invalid_k_and_non_finite_scores() -> None:
    scores = torch.zeros((2, 4), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="topk"):
        moe_topk_route(scores, 0, "reference")
    scores[0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        moe_topk_route(scores, 1, "reference")
