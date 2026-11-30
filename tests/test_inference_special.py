"""Numerical tests for inference_special.py and prefix_cache.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import (
    PrefixKVCache,
    apply_grammar_bitmask,
    apply_lora,
    build_tree_attention_mask,
    lora_gather,
    lora_scatter,
    speculative_verify,
)

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]


def assert_close(
    actual: torch.Tensor, expected: torch.Tensor, tolerance: float = 1e-4
) -> None:
    torch.npu.synchronize()
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=tolerance, atol=tolerance
    )


def test_tree_mask_and_speculative_verify() -> None:
    parents = torch.tensor([-1, 0, 0, 2], device="npu")
    mask = build_tree_attention_mask(parents)
    expected = torch.tensor(
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 1, 1]],
        dtype=torch.bool,
        device="npu",
    )
    assert mask.cpu().tolist() == expected.cpu().tolist()
    accepted, correction = speculative_verify(
        torch.tensor([[2, 4, 6, 8]], device="npu"),
        torch.tensor([[2, 4, 7, 9]], device="npu"),
    )
    assert accepted.item() == 2
    assert correction.item() == 7


def test_grammar_and_lora() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device="npu")
    allowed = torch.tensor([[True, False, True, False]], device="npu")
    actual = apply_grammar_bitmask(logits, allowed)
    expected = torch.tensor([[1.0, float("-inf"), 3.0, float("-inf")]], device="npu")
    assert_close(actual, expected)
    hidden_states = torch.arange(12, dtype=torch.float32, device="npu").reshape(4, 3)
    indices = torch.tensor([0, 3], device="npu")
    assert_close(lora_gather(hidden_states, indices), hidden_states[indices])
    expected_scatter = torch.cat(
        (hidden_states[:1], torch.zeros(2, 3, device="npu"), hidden_states[3:])
    )
    assert_close(lora_scatter(hidden_states[indices], indices, 4), expected_scatter)
    left = torch.ones((1, 3, 2), device="npu")
    right = torch.ones((1, 2, 3), device="npu")
    adapter_indices = torch.tensor([0, 0, 0, 0], device="npu")
    output = apply_lora(hidden_states, left, right, adapter_indices)
    expected = (hidden_states @ left[0] @ right[0]).reshape(4, 3)
    assert_close(output, expected)


def test_prefix_cache() -> None:
    cache = PrefixKVCache()
    key = torch.ones((1, 2, 1, 4), device="npu")
    value = torch.full_like(key, 2.0)
    cache.append(3, key, value)
    entry = cache.append(3, key, value)
    assert entry.token_count == 4
    assert entry.key.shape == (1, 4, 1, 4)
    cache.remove(3)
    assert cache.get(3) is None
