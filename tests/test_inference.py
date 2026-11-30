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
    expected = []
    for query_part, key_part, value_part in (
        (query[:2], key[:4], value[:4]),
        (query[2:], key[4:], value[4:]),
    ):
        query_float = query_part.float().permute(1, 0, 2)
        key_float = key_part.float().permute(1, 0, 2)
        value_float = value_part.float().permute(1, 0, 2)
        scores = query_float @ key_float.transpose(-1, -2) * query.shape[-1] ** -0.5
        query_positions = torch.arange(query_part.shape[0], device="npu")[:, None]
        key_positions = torch.arange(key_part.shape[0], device="npu")[None, :]
        causal_mask = key_positions <= (
            query_positions + key_part.shape[0] - query_part.shape[0]
        )
        scores = scores.masked_fill(~causal_mask, float("-inf"))
        expected.append((torch.softmax(scores, -1) @ value_float).permute(1, 0, 2))
    assert_close(actual, torch.cat(expected))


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
    token, _ = topp_sample(logits, 0.6, generator)
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    probabilities = torch.softmax(sorted_logits, dim=-1)
    keep = probabilities.cumsum(-1) - probabilities < 0.6
    keep[..., 0] = True
    filtered = torch.softmax(sorted_logits.masked_fill(~keep, float("-inf")), -1)
    reference_generator = torch.Generator(device="npu").manual_seed(7)
    sampled = torch.multinomial(filtered, 1, generator=reference_generator)
    expected_token = sorted_indices.gather(-1, sampled).item()
    assert token.item() == expected_token
    probabilities = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device="npu")
    assert multinomial_sample(probabilities).item() == 1
