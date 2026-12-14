"""Independent CPU and NPU tests for DSA Score-TopK-Sparse MLA."""

import pytest
import torch

from ascendkernel.api.dsa import (
    lightning_indexer_score_topk,
    lightning_indexer_sparse_mla,
)


def check_lightning_indexer_score_topk(backend: str, device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(701)
    query = torch.randn(
        (2, 5, 3, 16), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    keys = torch.randn(
        (2, 7, 16), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    weights = torch.randn(
        (2, 5, 3), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    values, indices = lightning_indexer_score_topk(
        query, keys, weights, 4, backend=backend, block_size=3
    )
    reference_query = query.detach().cpu().requires_grad_()
    reference_keys = keys.detach().cpu().requires_grad_()
    reference_weights = weights.detach().cpu().requires_grad_()
    expected_values, expected_indices = lightning_indexer_score_topk(
        reference_query, reference_keys, reference_weights, 4, backend="reference"
    )
    torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(
        values.cpu().double(), expected_values, rtol=1e-4, atol=1e-4
    )
    output_gradient = torch.randn(
        values.shape, dtype=torch.float32, device=device, generator=generator
    )
    actual_gradients = torch.autograd.grad(
        values, (query, keys, weights), output_gradient
    )
    expected_gradients = torch.autograd.grad(
        expected_values,
        (reference_query, reference_keys, reference_weights),
        output_gradient.cpu().double(),
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(
            actual_gradient.cpu().float(),
            expected_gradient.float(),
            rtol=2e-2,
            atol=2e-2,
        )
    if device.type == "npu":
        torch.npu.synchronize()


def test_reference_lightning_indexer_score_topk() -> None:
    check_lightning_indexer_score_topk("reference", torch.device("cpu"))


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("backend", ["cann", "native"])
def test_npu_lightning_indexer_score_topk(backend: str) -> None:
    check_lightning_indexer_score_topk(backend, torch.device("npu"))


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_native_score_topk_uses_stable_ties() -> None:
    query = torch.zeros((1, 2, 1, 4), dtype=torch.bfloat16, device="npu")
    keys = torch.ones((1, 6, 4), dtype=torch.bfloat16, device="npu")
    weights = torch.ones((1, 2, 1), dtype=torch.bfloat16, device="npu")
    _, indices = lightning_indexer_score_topk(
        query, keys, weights, 4, backend="native", block_size=3
    )
    assert indices.cpu().tolist() == [[[0, 1, 2, 3], [0, 1, 2, 3]]]
    torch.npu.synchronize()


def test_score_topk_rejects_invalid_topk() -> None:
    query = torch.ones((1, 1, 1, 4), dtype=torch.bfloat16)
    keys = torch.ones((1, 6, 4), dtype=torch.bfloat16)
    weights = torch.ones((1, 1, 1), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="topk"):
        lightning_indexer_score_topk(query, keys, weights, 0, backend="reference")


def check_lightning_indexer_sparse_mla(backend: str, device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(801)
    query = torch.randn(
        (2, 5, 3, 16), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    latent_key = torch.randn(
        (2, 7, 1, 16), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    latent_value = torch.randn(
        (2, 7, 1, 8), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    weights = torch.randn(
        (2, 5, 3), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    output, scores, indices = lightning_indexer_sparse_mla(
        query, latent_key, latent_value, weights, 4, backend=backend, block_size=3
    )
    reference_inputs = [
        tensor.detach().cpu().requires_grad_()
        for tensor in (query, latent_key, latent_value, weights)
    ]
    expected_output, expected_scores, expected_indices = lightning_indexer_sparse_mla(
        *reference_inputs, 4, backend="reference"
    )
    torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(
        scores.cpu().double(), expected_scores, rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        output.cpu().double(), expected_output, rtol=2e-2, atol=2e-2
    )
    output_gradient = torch.randn(
        output.shape, dtype=output.dtype, device=device, generator=generator
    )
    score_gradient = torch.randn(
        scores.shape, dtype=scores.dtype, device=device, generator=generator
    )
    actual_gradients = torch.autograd.grad(
        (output.float() * output_gradient.float()).sum()
        + (scores * score_gradient).sum(),
        (query, latent_key, latent_value, weights),
    )
    expected_gradients = torch.autograd.grad(
        (expected_output * output_gradient.cpu().double()).sum()
        + (expected_scores * score_gradient.cpu().double()).sum(),
        reference_inputs,
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(
            actual_gradient.cpu().float(),
            expected_gradient.float(),
            rtol=2e-2,
            atol=2e-2,
        )
    if device.type == "npu":
        torch.npu.synchronize()


def test_reference_lightning_indexer_sparse_mla() -> None:
    check_lightning_indexer_sparse_mla("reference", torch.device("cpu"))


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("backend", ["cann", "native"])
def test_npu_lightning_indexer_sparse_mla(backend: str) -> None:
    check_lightning_indexer_sparse_mla(backend, torch.device("npu"))
