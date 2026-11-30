"""Numerical and gradient tests for sparse_attention.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import (
    lightning_indexer_score,
    sparse_mla,
    sparse_shared_kv_attention,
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
    query = random_tensor((2, 5, 3, 16), torch.bfloat16, 501)
    keys = random_tensor((2, 7, 16), torch.bfloat16, 502)
    weights = random_tensor((2, 5, 3), torch.bfloat16, 503)
    actual = lightning_indexer_score(query, keys, weights)
    expected = torch.zeros((2, 5, 7), device="npu")
    for head in range(3):
        scores = query[:, :, head].float() @ keys.float().transpose(-1, -2)
        expected += weights[:, :, head].unsqueeze(-1) * scores.clamp(min=0) * 16**-0.5
    assert_close(actual, expected)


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
