"""Numerical tests for the public Triton-Ascend kernels."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import (
    flash_attention,
    gemm,
    grouped_gemm,
    rms_norm,
    rotary_position_embedding,
    swiglu,
)

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.npu.synchronize()
    tolerance = {torch.float32: 2e-4, torch.float16: 3e-2, torch.bfloat16: 8e-2}[
        actual.dtype
    ]
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gemm_matches_torch_with_partial_tiles(dtype: torch.dtype) -> None:
    generator = torch.Generator(device="npu").manual_seed(11)
    left = torch.randn((37, 51), device="npu", dtype=dtype, generator=generator)
    right = torch.randn((51, 29), device="npu", dtype=dtype, generator=generator)
    expected = left.float() @ right.float()
    assert_close(gemm(left, right), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_grouped_gemm_matches_independent_groups(dtype: torch.dtype) -> None:
    generator = torch.Generator(device="npu").manual_seed(12)
    counts_list = [0, 17, 3, 32]
    left = torch.randn((52, 35), device="npu", dtype=dtype, generator=generator)
    right = torch.randn((4, 35, 27), device="npu", dtype=dtype, generator=generator)
    counts = torch.tensor(counts_list, device="npu", dtype=torch.int64)
    expected_parts = []
    row_start = 0
    for group_index, row_count in enumerate(counts_list):
        group = left[row_start : row_start + row_count].float()
        expected_parts.append(group @ right[group_index].float())
        row_start += row_count
    expected = torch.cat(expected_parts)
    assert_close(grouped_gemm(left, right, counts), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rms_norm_matches_float32_reference(dtype: torch.dtype) -> None:
    generator = torch.Generator(device="npu").manual_seed(13)
    hidden_states = torch.randn(
        (3, 5, 67), device="npu", dtype=dtype, generator=generator
    )
    weight = torch.randn((67,), device="npu", dtype=dtype, generator=generator)
    states_float = hidden_states.float()
    expected = (
        states_float
        * torch.rsqrt(states_float.square().mean(-1, keepdim=True) + 1e-5)
        * weight.float()
    )
    assert_close(rms_norm(hidden_states, weight, epsilon=1e-5), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_swiglu_matches_torch_silu(dtype: torch.dtype) -> None:
    generator = torch.Generator(device="npu").manual_seed(14)
    hidden_states = torch.randn(
        (7, 3, 94), device="npu", dtype=dtype, generator=generator
    )
    values, gates = hidden_states.float().chunk(2, dim=-1)
    expected = values * torch.nn.functional.silu(gates)
    assert_close(swiglu(hidden_states), expected)


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_flash_attention_matches_reference_with_gqa(
    is_causal: bool, dtype: torch.dtype
) -> None:
    generator = torch.Generator(device="npu").manual_seed(15)
    query = torch.randn((2, 35, 4, 36), device="npu", dtype=dtype, generator=generator)
    key = torch.randn((2, 67, 2, 36), device="npu", dtype=dtype, generator=generator)
    value = torch.randn((2, 67, 2, 28), device="npu", dtype=dtype, generator=generator)
    scale = 36**-0.5
    query_float = query.float().permute(0, 2, 1, 3)
    key_float = key.float().permute(0, 2, 1, 3)
    value_float = value.float().permute(0, 2, 1, 3)
    key_float = key_float.repeat_interleave(2, dim=1)
    value_float = value_float.repeat_interleave(2, dim=1)
    scores = query_float @ key_float.transpose(-1, -2) * scale
    if is_causal:
        query_positions = torch.arange(35, device="npu")[:, None] + 32
        key_positions = torch.arange(67, device="npu")[None, :]
        scores = scores.masked_fill(
            key_positions > query_positions, torch.finfo(scores.dtype).min
        )
    expected = torch.softmax(scores, dim=-1) @ value_float
    expected = expected.permute(0, 2, 1, 3)
    actual = flash_attention(query, key, value, is_causal=is_causal)
    assert_close(actual, expected)


def test_flash_attention_decode_with_mqa() -> None:
    generator = torch.Generator(device="npu").manual_seed(17)
    query = torch.randn(
        (2, 1, 4, 32), device="npu", dtype=torch.float16, generator=generator
    )
    key = torch.randn(
        (2, 65, 1, 32), device="npu", dtype=torch.float16, generator=generator
    )
    value = torch.randn(
        (2, 65, 1, 32), device="npu", dtype=torch.float16, generator=generator
    )
    query_float = query.float().permute(0, 2, 1, 3)
    key_float = key.float().permute(0, 2, 1, 3)
    value_float = value.float().permute(0, 2, 1, 3)
    scores = query_float @ key_float.transpose(-1, -2) * 32**-0.5
    expected = torch.softmax(scores, dim=-1) @ value_float
    expected = expected.permute(0, 2, 1, 3)
    actual = flash_attention(query, key, value, is_causal=True)
    assert_close(actual, expected)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rope_matches_layout_reference(interleaved: bool, dtype: torch.dtype) -> None:
    generator = torch.Generator(device="npu").manual_seed(16)
    hidden_states = torch.randn(
        (2, 11, 3, 34), device="npu", dtype=dtype, generator=generator
    )
    positions = torch.arange(11, device="npu", dtype=torch.float32)
    frequencies = torch.arange(17, device="npu", dtype=torch.float32) / 17
    angles = positions[:, None] * frequencies[None, :]
    if interleaved:
        cosine = angles.cos().repeat_interleave(2, dim=-1).to(dtype)
        sine = angles.sin().repeat_interleave(2, dim=-1).to(dtype)
        first = hidden_states.float()[..., 0::2]
        second = hidden_states.float()[..., 1::2]
        rotated = torch.stack((-second, first), dim=-1).flatten(-2)
    else:
        cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype)
        sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype)
        first, second = hidden_states.float().chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
    cosine_float = cosine.float()[None, :, None, :]
    sine_float = sine.float()[None, :, None, :]
    expected = hidden_states.float() * cosine_float + rotated * sine_float
    actual = rotary_position_embedding(hidden_states, cosine, sine, interleaved)
    assert_close(actual, expected)


def test_non_contiguous_input_is_rejected() -> None:
    left = torch.randn((16, 32), device="npu", dtype=torch.float16).t()
    right = torch.randn((16, 16), device="npu", dtype=torch.float16)
    with pytest.raises(ValueError, match="contiguous"):
        gemm(left, right)
