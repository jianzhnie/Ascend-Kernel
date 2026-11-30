"""Numerical tests for inference.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import (
    apply_repetition_penalty,
    argmax_sample,
    multinomial_sample,
    temperature_scale,
    topk_sample,
    topp_sample,
    varlen_attention,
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


def test_varlen_attention_matches_individual_sequences() -> None:
    query = random_tensor((5, 2, 16), torch.bfloat16, 701)
    key = random_tensor((7, 2, 16), torch.bfloat16, 702)
    value = random_tensor((7, 2, 16), torch.bfloat16, 703)
    cumulative_query = torch.tensor([0, 2, 5], device="npu")
    cumulative_key = torch.tensor([0, 4, 7], device="npu")
    actual = varlen_attention(
        query, key, value, cumulative_query, cumulative_key, is_causal=True
    )
    from ascendkernel.triton import flash_attention

    expected_first = flash_attention(
        query[:2].unsqueeze(0),
        key[:4].unsqueeze(0),
        value[:4].unsqueeze(0),
        is_causal=True,
    )[0]
    expected_second = flash_attention(
        query[2:].unsqueeze(0),
        key[4:].unsqueeze(0),
        value[4:].unsqueeze(0),
        is_causal=True,
    )[0]
    assert_close(actual[:2], expected_first)
    assert_close(actual[2:], expected_second)


def test_sampling_processors() -> None:
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.0]], device="npu")
    assert_close(temperature_scale(logits, 2.0), logits / 2)
    assert argmax_sample(logits).item() == 1
    previous = torch.tensor([[1, 1, 0]], device="npu")
    adjusted = apply_repetition_penalty(logits, previous, 2.0)
    assert_close(adjusted, torch.tensor([[0.5, 1.5, 2.0, 0.0]], device="npu"))
    generator = torch.Generator(device="npu").manual_seed(7)
    token, _ = topk_sample(logits, 2, generator)
    assert token.item() in (0, 1, 2)
    generator = torch.Generator(device="npu").manual_seed(7)
    token, _ = topp_sample(logits, 0.7, generator)
    assert token.item() in (0, 1, 2)
    probabilities = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device="npu")
    assert multinomial_sample(probabilities).item() == 1
