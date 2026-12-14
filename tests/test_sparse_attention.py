"""Numerical and gradient tests for sparse_attention.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.api.dsa import (
    lightning_indexer_score_topk,
    lightning_indexer_sparse_mla,
)
from ascendkernel.triton import (
    flash_attention,
    lightning_indexer_score,
    sparse_mla,
    sparse_shared_kv_attention,
    varlen_sparse_attention,
)

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]


def assert_close(
    actual: torch.Tensor, expected: torch.Tensor, tolerance: float = 0.15
) -> None:
    torch.npu.synchronize()
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=tolerance, atol=tolerance
    )


def random_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, seed: int
) -> torch.Tensor:
    generator = torch.Generator(device="npu").manual_seed(seed)
    return torch.randn(shape, device="npu", dtype=dtype, generator=generator)


def test_lightning_indexer_score() -> None:
    query = random_tensor((2, 5, 3, 16), torch.bfloat16, 501).requires_grad_()
    keys = random_tensor((2, 7, 16), torch.bfloat16, 502).requires_grad_()
    weights = random_tensor((2, 5, 3), torch.bfloat16, 503).requires_grad_()
    actual = lightning_indexer_score(query, keys, weights)
    expected = torch.zeros((2, 5, 7), device="npu")
    for head in range(3):
        scores = query[:, :, head].float() @ keys.float().transpose(-1, -2)
        expected += weights[:, :, head].unsqueeze(-1) * scores.clamp(min=0) * 16**-0.5
    assert_close(actual, expected)
    gradient = random_tensor(actual.shape, torch.float32, 517)
    actual_gradients = torch.autograd.grad(actual, (query, keys, weights), gradient)
    expected_gradients = torch.autograd.grad(expected, (query, keys, weights), gradient)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient)


def test_sparse_mla_forward_and_backward() -> None:
    query = random_tensor((1, 4, 2, 16), torch.bfloat16, 504).requires_grad_()
    key = random_tensor((1, 6, 1, 16), torch.bfloat16, 505).requires_grad_()
    value = random_tensor((1, 6, 1, 16), torch.bfloat16, 506).requires_grad_()
    indices = torch.tensor([[[3], [0], [5], [2]]], device="npu")
    actual = sparse_mla(query, key, value, indices)
    selected_key = key[0, :, 0].index_select(0, indices[0].flatten())
    selected_value = value[0, :, 0].index_select(0, indices[0].flatten())
    selected_key = selected_key.reshape(*indices[0].shape, 16).unsqueeze(2)
    selected_value = selected_value.reshape(*indices[0].shape, 16).unsqueeze(2)
    query_float = query.float().reshape(4, 1, 2, 16)
    scores = query_float @ selected_key.float().transpose(-1, -2) * 16**-0.5
    expected = torch.softmax(scores, -1) @ selected_value.float()
    expected = expected.squeeze(1).unsqueeze(0)
    assert_close(actual, expected)
    gradient = random_tensor(actual.shape, actual.dtype, 507)
    actual_gradients = torch.autograd.grad(actual, (query, key, value), gradient)
    expected_gradients = torch.autograd.grad(
        expected, (query, key, value), gradient.float()
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient)
    direct = sparse_mla(query.detach(), key.detach(), value.detach(), indices)
    assert_close(direct, expected)


def test_sparse_invalid_indices_mask() -> None:
    query = random_tensor((1, 3, 2, 16), torch.bfloat16, 601)
    key = random_tensor((1, 5, 1, 16), torch.bfloat16, 602)
    value = random_tensor((1, 5, 1, 16), torch.bfloat16, 603)
    indices = torch.tensor([[[4], [-1], [-1]]], device="npu")
    actual = sparse_shared_kv_attention(query, key, value, indices)
    assert not actual.isnan().any()
    assert_close(actual[0, 1:], torch.zeros_like(actual[0, 1:]))
    expected = sparse_shared_kv_attention(query[:, :1], key, value, indices[:, :1])
    assert_close(actual[:, :1], expected)


def test_varlen_sparse_attention_local_indices() -> None:
    query = random_tensor((5, 2, 8), torch.bfloat16, 609)
    key = random_tensor((7, 1, 8), torch.bfloat16, 610)
    value = random_tensor((7, 1, 8), torch.bfloat16, 611)
    indices = torch.tensor([[0, 2], [3, -1], [1, 0], [-1, -1], [2, 1]], device="npu")
    actual = varlen_sparse_attention(
        query,
        key,
        value,
        indices,
        torch.tensor([0, 2, 5], device="npu"),
        torch.tensor([0, 4, 7], device="npu"),
    )
    expected_parts = []
    for query_part, key_part, value_part, index_part in (
        (query[:2], key[:4], value[:4], indices[:2]),
        (query[2:], key[4:], value[4:], indices[2:]),
    ):
        valid = index_part >= 0
        safe_indices = index_part.clamp(min=0)
        selected_key = key_part[:, 0].index_select(0, safe_indices.flatten())
        selected_value = value_part[:, 0].index_select(0, safe_indices.flatten())
        selected_key = selected_key.reshape(*index_part.shape, 8).float()
        selected_value = selected_value.reshape(*index_part.shape, 8).float()
        selected_key = selected_key.unsqueeze(0).expand(query_part.shape[1], -1, -1, -1)
        selected_value = selected_value.unsqueeze(0).expand(
            query_part.shape[1], -1, -1, -1
        )
        scores = query_part.float().permute(1, 0, 2).unsqueeze(-2)
        scores = (scores @ selected_key.transpose(-1, -2)).squeeze(-2)
        scores = scores * 8**-0.5
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        probabilities = torch.softmax(scores, -1)
        probabilities = torch.where(valid.unsqueeze(0), probabilities, 0.0)
        expected_part = (probabilities.unsqueeze(-2) @ selected_value).squeeze(-2)
        expected_parts.append(expected_part.permute(1, 0, 2))
    assert_close(actual, torch.cat(expected_parts))


def test_sparse_dense_equivalence() -> None:
    query = random_tensor((1, 3, 2, 8), torch.bfloat16, 620).requires_grad_()
    key = random_tensor((1, 4, 1, 8), torch.bfloat16, 621).requires_grad_()
    value = random_tensor((1, 4, 1, 8), torch.bfloat16, 622).requires_grad_()
    indices = torch.arange(4, device="npu").repeat(1, 3, 1)
    actual = sparse_shared_kv_attention(query, key, value, indices)
    expected = flash_attention(query, key, value, is_causal=False)
    assert_close(actual, expected)


def test_repeated_key_gradients_accumulate() -> None:
    query = random_tensor((1, 2, 2, 8), torch.bfloat16, 623).requires_grad_()
    key = random_tensor((1, 4, 1, 8), torch.bfloat16, 624).requires_grad_()
    value = random_tensor((1, 4, 1, 8), torch.bfloat16, 625).requires_grad_()
    indices = torch.tensor([[[2, 2, -1], [1, 1, 1]]], device="npu")
    actual = sparse_shared_kv_attention(query, key, value, indices)
    safe_indices = indices.clamp(min=0)
    selected_key = key[0, :, 0].index_select(0, safe_indices.flatten())
    selected_value = value[0, :, 0].index_select(0, safe_indices.flatten())
    selected_key = selected_key.reshape(2, 3, 8).unsqueeze(2)
    selected_value = selected_value.reshape(2, 3, 8).unsqueeze(2)
    expected_parts = []
    for query_index in range(2):
        scores = (
            query[0, query_index].float() @ selected_key[query_index, :, 0, :].float().T
        )
        scores = scores * 8**-0.5
        valid = indices[0, query_index] >= 0
        scores = scores.masked_fill(~valid.unsqueeze(0), -torch.inf)
        probabilities = torch.softmax(scores, dim=-1)
        probabilities = torch.where(valid.unsqueeze(0), probabilities, 0.0)
        expected_parts.append(
            probabilities @ selected_value[query_index, :, 0, :].float()
        )
    expected = torch.stack(expected_parts).unsqueeze(0)
    gradient = random_tensor(actual.shape, actual.dtype, 626)
    actual_gradients = torch.autograd.grad(actual, (query, key, value), gradient)
    expected_gradients = torch.autograd.grad(
        expected, (query, key, value), gradient.float()
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient)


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


@pytest.mark.parametrize("backend", ["cann", "native"])
def test_npu_lightning_indexer_score_topk(backend: str) -> None:
    check_lightning_indexer_score_topk(backend, torch.device("npu"))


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


@pytest.mark.parametrize("backend", ["cann", "native"])
def test_npu_lightning_indexer_sparse_mla(backend: str) -> None:
    check_lightning_indexer_sparse_mla(backend, torch.device("npu"))
