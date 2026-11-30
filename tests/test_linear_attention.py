"""Numerical tests for linear_attention.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import (
    chunk_delta_h,
    chunk_scaled_dot_kkt,
    gla_recurrence,
    retention_recurrence,
    rwkv_time_mix,
    wy_fast,
)

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]


def assert_close(
    actual: torch.Tensor, expected: torch.Tensor, tolerance: float = 0.1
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


def test_chunk_components() -> None:
    key = random_tensor((1, 3, 2, 4), torch.float32, 609)
    value = random_tensor((1, 3, 2, 4), torch.float32, 610)
    beta = torch.rand((1, 3, 2), device="npu")
    decay = torch.nn.functional.logsigmoid(random_tensor((1, 3, 2), torch.float32, 611))
    kkt = chunk_scaled_dot_kkt(key)
    expected_score = (key[0, 0, 0].float() @ key[0, 1, 0].float().t()) / 2
    assert_close(kkt[0, 0, 1, 0], expected_score)
    assert_close(kkt[0, 0, 0, 1], torch.tensor(0.0, device="npu"))
    weights, updated_values, coefficients = wy_fast(key, value, beta, decay)
    assert_close(weights, key * beta.unsqueeze(-1), tolerance=1e-5)
    assert_close(updated_values, value * beta.unsqueeze(-1), tolerance=1e-5)
    assert coefficients.shape == (1, 2, 3, 3)
    states = chunk_delta_h(key, weights, updated_values, decay)
    state = torch.zeros((1, 2, 4, 4), device="npu")
    state = state * torch.exp(decay[:, 0]).view(1, 2, 1, 1)
    state = state + weights[:, 0].unsqueeze(-1) * updated_values[:, 0].unsqueeze(-2)
    assert_close(states[:, 0], state, tolerance=1e-4)


def test_gla_retention_rwkv() -> None:
    query = random_tensor((1, 2, 1, 3), torch.float32, 612)
    key = random_tensor((1, 2, 1, 3), torch.float32, 613)
    value = random_tensor((1, 2, 1, 3), torch.float32, 614)
    decay = torch.nn.functional.logsigmoid(random_tensor((1, 2, 1), torch.float32, 615))
    gla_output, _ = gla_recurrence(query, key, value, decay)
    retention_output, _ = retention_recurrence(query, key, value, decay)
    assert_close(gla_output, retention_output, tolerance=1e-5)
    state = torch.zeros((1, 1, 3, 3), device="npu")
    state = state + key[:, 0].unsqueeze(-1) * value[:, 0].unsqueeze(-2)
    expected = (query[:, 0].unsqueeze(-2) @ state).squeeze(-2) * 3**-0.5
    assert_close(gla_output[:, 0], expected, tolerance=1e-4)
    bonus = torch.rand((1, 2, 1), device="npu")
    rwkv_output, _ = rwkv_time_mix(query, key, value, decay, bonus)
    rwkv_expected = (query[:, 0].unsqueeze(-2) @ state).squeeze(-2)
    rwkv_expected = rwkv_expected + bonus[:, 0].unsqueeze(-1) * (
        key[:, 0].unsqueeze(-1) * value[:, 0].unsqueeze(-2)
    )
    assert_close(rwkv_output[:, 0], rwkv_expected, tolerance=1e-4)
