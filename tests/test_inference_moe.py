"""Numerical tests for inference_moe.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import (
    contiguous_grouped_gemm,
    masked_grouped_gemm,
    moe_align_block_size,
    moe_permute_with_padding,
    rotary_position_embedding_qk,
    rotary_qk_cache_update,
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


def test_grouped_gemm_layouts() -> None:
    left = random_tensor((2, 4, 8), torch.bfloat16, 711)
    right = random_tensor((2, 8, 6), torch.bfloat16, 712)
    counts = torch.tensor([2, 3], device="npu", dtype=torch.int64)
    actual = masked_grouped_gemm(left, right, counts)
    expected_first = left[0, :2] @ right[0]
    expected_second = left[1, :3] @ right[1]
    assert_close(actual[0, :2], expected_first)
    assert_close(actual[1, :3], expected_second)
    assert_close(actual[0, 2:], torch.zeros_like(actual[0, 2:]))
    assert_close(actual[1, 3:], torch.zeros_like(actual[1, 3:]))
    contiguous_counts = torch.tensor([4, 4], device="npu", dtype=torch.int64)
    contiguous = contiguous_grouped_gemm(left.reshape(8, 8), right, contiguous_counts)
    expected_contiguous = torch.cat(
        (
            expected_first,
            expected_first.new_zeros((2, 6)),
            expected_second,
            expected_second.new_zeros((1, 6)),
        )
    )
    assert_close(contiguous, expected_contiguous)


def test_moe_align_and_padding() -> None:
    indices = torch.tensor([[0, 1], [0, 2], [1, 0]], device="npu")
    padded, experts, total = moe_align_block_size(indices, 2)
    assert total == 8
    assert experts.cpu().tolist() == [0, 0, 0, 0, 1, 1, 2, 2]
    hidden_states = random_tensor((3, 3), torch.float32, 713)
    output = moe_permute_with_padding(hidden_states, padded, 2)
    repeated = hidden_states.repeat_interleave(2, dim=0)
    expected = repeated[padded.clamp(min=0)]
    expected *= (padded >= 0).unsqueeze(-1).to(expected.dtype)
    assert_close(output, expected)


def test_rotary_qk_cache_update() -> None:
    query = random_tensor((1, 2, 2, 16), torch.bfloat16, 714)
    key = random_tensor((1, 2, 1, 16), torch.bfloat16, 715)
    positions = torch.arange(2, device="npu", dtype=torch.float32)
    frequencies = torch.arange(8, device="npu", dtype=torch.float32) / 8
    angles = positions[:, None] * frequencies[None, :]
    cosine = torch.cat((angles.cos(), angles.cos()), -1).bfloat16()
    sine = torch.cat((angles.sin(), angles.sin()), -1).bfloat16()
    key_cache = torch.zeros((1, 1, 1, 2, 16), dtype=torch.bfloat16, device="npu")
    value_cache = torch.zeros_like(key_cache)
    block_table = torch.tensor([[0]], device="npu")
    actual_query, actual_cache, _ = rotary_qk_cache_update(
        query,
        key,
        key,
        cosine,
        sine,
        key_cache,
        value_cache,
        block_table,
        positions.long().unsqueeze(0),
    )
    expected_query, expected_key = rotary_position_embedding_qk(
        query, key, cosine, sine
    )
    expected_cache, _ = write_paged_kv_cache(
        key_cache,
        value_cache,
        expected_key,
        key,
        block_table,
        positions.long().unsqueeze(0),
    )
    assert_close(actual_query, expected_query)
    assert_close(actual_cache, expected_cache)
