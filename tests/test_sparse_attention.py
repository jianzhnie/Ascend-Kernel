"""Numerical and gradient tests for sparse_attention.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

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
