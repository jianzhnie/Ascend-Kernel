"""Numerical tests for kv_cache.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import (
    dequantize_paged_kv_cache,
    dsa_decode,
    dsa_prefill,
    flash_attention,
    paged_attention,
    quantize_paged_kv_cache,
    quantized_dsa_decode,
    read_paged_kv_cache,
    write_paged_kv_cache,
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


def test_paged_cache_read_write_and_quantization() -> None:
    key = random_tensor((1, 3, 2, 16), torch.bfloat16, 604)
    value = random_tensor((1, 3, 2, 16), torch.bfloat16, 605)
    key_cache = torch.zeros((1, 2, 2, 2, 16), dtype=torch.bfloat16, device="npu")
    value_cache = torch.zeros_like(key_cache)
    block_table = torch.tensor([[1, 0]], device="npu")
    positions = torch.tensor([[0, 1, 2]], device="npu")
    key_cache, value_cache = write_paged_kv_cache(
        key_cache, value_cache, key, value, block_table, positions
    )
    lengths = torch.tensor([3], device="npu")
    read_key, read_value, valid_mask = read_paged_kv_cache(
        key_cache, value_cache, block_table, lengths
    )
    assert_close(read_key[0, 0], key[0, 0])
    assert_close(read_key[0, 1], key[0, 1])
    assert_close(read_key[0, 2], key[0, 2])
    assert valid_mask.cpu().tolist() == [[True, True, True]]
    quantized_key, key_scale, quantized_value, value_scale = quantize_paged_kv_cache(
        read_key, read_value
    )
    dequantized_key, dequantized_value = dequantize_paged_kv_cache(
        quantized_key, key_scale, quantized_value, value_scale, read_key.dtype
    )
    assert_close(dequantized_key, read_key, tolerance=0.2)
    assert_close(dequantized_value, read_value, tolerance=0.2)


def test_dsa_prefill_and_decode() -> None:
    query = random_tensor((1, 1, 2, 16), torch.bfloat16, 606)
    key = random_tensor((1, 4, 1, 16), torch.bfloat16, 607)
    value = random_tensor((1, 4, 1, 16), torch.bfloat16, 608)
    indices = torch.tensor([[[3, 0, -1]]], device="npu")
    expected = dsa_prefill(query, key, value, indices)
    key_cache, value_cache = write_paged_kv_cache(
        torch.zeros((1, 2, 1, 2, 16), dtype=torch.bfloat16, device="npu"),
        torch.zeros((1, 2, 1, 2, 16), dtype=torch.bfloat16, device="npu"),
        key,
        value,
        torch.tensor([[1, 0]], device="npu"),
        torch.arange(4, device="npu").unsqueeze(0),
    )
    actual = dsa_decode(
        query,
        key_cache,
        value_cache,
        torch.tensor([[1, 0]], device="npu"),
        torch.tensor([4], device="npu"),
        indices,
    )
    assert_close(actual, expected)
    quantized_key, key_scale, quantized_value, value_scale = quantize_paged_kv_cache(
        key_cache, value_cache
    )
    quantized_actual = quantized_dsa_decode(
        query,
        quantized_key,
        key_scale,
        quantized_value,
        value_scale,
        torch.tensor([[1, 0]], device="npu"),
        torch.tensor([4], device="npu"),
        indices,
    )
    dequantized_key, dequantized_value = dequantize_paged_kv_cache(
        quantized_key, key_scale, quantized_value, value_scale, query.dtype
    )
    quantized_expected = dsa_decode(
        query,
        dequantized_key,
        dequantized_value,
        torch.tensor([[1, 0]], device="npu"),
        torch.tensor([4], device="npu"),
        indices,
    )
    assert_close(quantized_actual, quantized_expected)


def test_paged_attention_matches_contiguous_across_page_boundaries() -> None:
    query = random_tensor((2, 5, 2, 8), torch.bfloat16, 630)
    key = random_tensor((2, 5, 1, 8), torch.bfloat16, 631)
    value = random_tensor((2, 5, 1, 8), torch.bfloat16, 632)
    block_table = torch.tensor([[2, 0, 1], [1, 2, 0]], device="npu")
    key_cache = torch.zeros((2, 3, 1, 2, 8), dtype=torch.bfloat16, device="npu")
    value_cache = torch.zeros_like(key_cache)
    key_cache, value_cache = write_paged_kv_cache(
        key_cache,
        value_cache,
        key,
        value,
        block_table,
        torch.arange(5, device="npu").expand(2, 5),
    )
    sequence_lengths = torch.tensor([5, 5], dtype=torch.int32, device="npu")
    actual = paged_attention(
        query, key_cache, value_cache, block_table, sequence_lengths
    )
    expected = flash_attention(query, key, value, is_causal=True)
    assert_close(actual, expected)
