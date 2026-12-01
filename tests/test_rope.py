"""Numerical and gradient tests for rope.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import (
    rotary_position_embedding,
    rotary_position_embedding_inplace,
    rotary_position_embedding_qk,
    rotary_position_embedding_qk_inplace,
)

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.npu.synchronize()
    tolerance = {torch.float32: 3e-4, torch.float16: 4e-2, torch.bfloat16: 1e-1}[
        actual.dtype
    ]
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=tolerance, atol=tolerance
    )


def random_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, seed: int
) -> torch.Tensor:
    generator = torch.Generator(device="npu").manual_seed(seed)
    return torch.randn(shape, device="npu", dtype=dtype, generator=generator)


def rope_reference(
    hidden_states: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    interleaved: bool,
) -> torch.Tensor:
    rotary_dimension = cosine.shape[-1]
    rotary_states = hidden_states[..., :rotary_dimension]
    if interleaved:
        first = rotary_states[..., 0::2]
        second = rotary_states[..., 1::2]
        rotated = torch.stack((-second, first), dim=-1).flatten(-2)
    else:
        first, second = rotary_states.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
    result = rotary_states * cosine[None, :, None, :]
    result = result + rotated * sine[None, :, None, :]
    return torch.cat((result, hidden_states[..., rotary_dimension:]), dim=-1)


def rotation_tables(
    sequence_length: int, pairs: int, dtype: torch.dtype, interleaved: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    positions = torch.arange(sequence_length, device="npu", dtype=torch.float32)
    frequencies = torch.arange(pairs, device="npu", dtype=torch.float32) / pairs
    angles = positions[:, None] * frequencies[None, :]
    if interleaved:
        cosine = angles.cos().repeat_interleave(2, dim=-1).to(dtype)
        sine = angles.sin().repeat_interleave(2, dim=-1).to(dtype)
    else:
        cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype)
        sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype)
    return cosine, sine


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rope_matches_layout_reference(interleaved: bool, dtype: torch.dtype) -> None:
    hidden_states = random_tensor((2, 11, 3, 34), dtype, 16)
    cosine, sine = rotation_tables(11, 17, dtype, interleaved)
    expected = rope_reference(
        hidden_states.float(), cosine.float(), sine.float(), interleaved
    )
    actual = rotary_position_embedding(hidden_states, cosine, sine, interleaved)
    assert_close(actual, expected)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_partial_rope_forward_and_backward(
    interleaved: bool, dtype: torch.dtype
) -> None:
    hidden_states = random_tensor((2, 7, 3, 36), dtype, 111).requires_grad_()
    cosine, sine = rotation_tables(7, 8, dtype, interleaved)
    cosine = cosine.requires_grad_()
    sine = sine.requires_grad_()
    reference_states = hidden_states.detach().clone().requires_grad_()
    reference_cosine = cosine.detach().clone().requires_grad_()
    reference_sine = sine.detach().clone().requires_grad_()
    expected = rope_reference(
        reference_states.float(),
        reference_cosine.float(),
        reference_sine.float(),
        interleaved,
    )
    actual = rotary_position_embedding(
        hidden_states, cosine, sine, interleaved, rotary_dimension=16
    )
    assert_close(actual, expected)
    gradient = random_tensor(actual.shape, dtype, 99)
    actual_gradients = torch.autograd.grad(
        actual, (hidden_states, cosine, sine), gradient
    )
    expected_gradients = torch.autograd.grad(
        expected, (reference_states, reference_cosine, reference_sine), gradient.float()
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("interleaved", [False, True])
def test_inplace_rope_identity_and_gradients(interleaved: bool) -> None:
    source_states = random_tensor((2, 7, 3, 36), torch.float32, 116).requires_grad_()
    hidden_states = source_states * 1.0
    original_states = hidden_states.detach().clone().requires_grad_()
    cosine, sine = rotation_tables(7, 8, torch.float32, interleaved)
    cosine = cosine.requires_grad_()
    sine = sine.requires_grad_()
    reference_cosine = cosine.detach().clone().requires_grad_()
    reference_sine = sine.detach().clone().requires_grad_()
    actual = rotary_position_embedding_inplace(
        hidden_states, cosine, sine, interleaved, rotary_dimension=16
    )
    expected = rope_reference(
        original_states, reference_cosine, reference_sine, interleaved
    )
    assert actual.data_ptr() == hidden_states.data_ptr()
    assert_close(actual, expected)
    gradient = random_tensor(actual.shape, actual.dtype, 117)
    actual_gradients = torch.autograd.grad(
        actual, (source_states, cosine, sine), gradient
    )
    expected_gradients = torch.autograd.grad(
        expected, (original_states, reference_cosine, reference_sine), gradient
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient)


def test_inplace_qk_rope_identity() -> None:
    query = random_tensor((1, 5, 2, 16), torch.bfloat16, 118)
    key = random_tensor((1, 5, 1, 16), torch.bfloat16, 119)
    expected_query = query.clone()
    expected_key = key.clone()
    cosine, sine = rotation_tables(5, 8, torch.bfloat16, False)
    actual_query, actual_key = rotary_position_embedding_qk_inplace(
        query, key, cosine, sine
    )
    assert actual_query.data_ptr() == query.data_ptr()
    assert actual_key.data_ptr() == key.data_ptr()
    assert_close(actual_query, rope_reference(expected_query, cosine, sine, False))
    assert_close(actual_key, rope_reference(expected_key, cosine, sine, False))


def test_qk_rope_forward_and_backward() -> None:
    dtype = torch.bfloat16
    query = random_tensor((2, 7, 4, 32), dtype, 112).requires_grad_()
    key = random_tensor((2, 7, 2, 32), dtype, 113).requires_grad_()
    reference_query = query.detach().clone().requires_grad_()
    reference_key = key.detach().clone().requires_grad_()
    cosine, sine = rotation_tables(7, 8, dtype, False)
    expected_query = rope_reference(
        reference_query.float(), cosine.float(), sine.float(), False
    )
    expected_key = rope_reference(
        reference_key.float(), cosine.float(), sine.float(), False
    )
    actual_query, actual_key = rotary_position_embedding_qk(
        query, key, cosine, sine, rotary_dimension=16
    )
    assert_close(actual_query, expected_query)
    assert_close(actual_key, expected_key)
    query_gradient = random_tensor(query.shape, dtype, 114)
    key_gradient = random_tensor(key.shape, dtype, 115)
    actual_gradients = torch.autograd.grad(
        (actual_query, actual_key), (query, key), (query_gradient, key_gradient)
    )
    expected_gradients = torch.autograd.grad(
        (expected_query, expected_key),
        (reference_query, reference_key),
        (query_gradient.float(), key_gradient.float()),
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient)
