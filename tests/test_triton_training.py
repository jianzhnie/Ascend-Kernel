"""Forward and gradient tests for Triton-Ascend training kernels."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import (
    add_rms_norm,
    clipped_swiglu,
    l2_norm,
    rms_norm,
    rotary_position_embedding,
    rotary_position_embedding_qk,
    swiglu,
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


def compare_gradients(
    actual: torch.Tensor,
    expected: torch.Tensor,
    actual_inputs: tuple[torch.Tensor, ...],
    expected_inputs: tuple[torch.Tensor, ...],
) -> None:
    gradient = random_tensor(actual.shape, actual.dtype, 99)
    actual_gradients = torch.autograd.grad(actual, actual_inputs, gradient)
    expected_gradients = torch.autograd.grad(
        expected, expected_inputs, gradient.float()
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_l2_norm_forward_and_backward(dtype: torch.dtype) -> None:
    hidden_states = random_tensor((4, 7, 35), dtype, 101).requires_grad_()
    reference_states = hidden_states.detach().clone().requires_grad_()
    expected = reference_states.float() * torch.rsqrt(
        reference_states.float().square().sum(-1, keepdim=True) + 1e-5
    )
    actual = l2_norm(hidden_states, epsilon=1e-5)
    assert_close(actual, expected)
    compare_gradients(actual, expected, (hidden_states,), (reference_states,))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rms_norm_forward_and_backward(dtype: torch.dtype) -> None:
    hidden_states = random_tensor((3, 5, 67), dtype, 102).requires_grad_()
    weight = random_tensor((67,), dtype, 103).requires_grad_()
    reference_states = hidden_states.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    states_float = reference_states.float()
    expected = (
        states_float
        * torch.rsqrt(states_float.square().mean(-1, keepdim=True) + 1e-5)
        * reference_weight.float()
    )
    actual = rms_norm(hidden_states, weight, epsilon=1e-5)
    assert_close(actual, expected)
    compare_gradients(
        actual,
        expected,
        (hidden_states, weight),
        (reference_states, reference_weight),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_add_rms_norm_forward_and_backward(dtype: torch.dtype) -> None:
    hidden_states = random_tensor((3, 5, 33), dtype, 104).requires_grad_()
    residual = random_tensor((3, 5, 33), dtype, 105).requires_grad_()
    weight = random_tensor((33,), dtype, 106).requires_grad_()
    reference_states = hidden_states.detach().clone().requires_grad_()
    reference_residual = residual.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    summed = reference_states.float() + reference_residual.float()
    expected = (
        summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-5)
    ) * reference_weight.float()
    actual, actual_sum = add_rms_norm(hidden_states, residual, weight, epsilon=1e-5)
    assert_close(actual, expected)
    assert_close(actual_sum, summed)
    output_gradient = random_tensor(actual.shape, dtype, 107)
    sum_gradient = random_tensor(actual_sum.shape, dtype, 108)
    actual_gradients = torch.autograd.grad(
        (actual, actual_sum),
        (hidden_states, residual, weight),
        (output_gradient, sum_gradient),
    )
    expected_gradients = torch.autograd.grad(
        (expected, summed),
        (reference_states, reference_residual, reference_weight),
        (output_gradient.float(), sum_gradient.float()),
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_swiglu_forward_and_backward(dtype: torch.dtype) -> None:
    hidden_states = random_tensor((5, 3, 62), dtype, 109).requires_grad_()
    reference_states = hidden_states.detach().clone().requires_grad_()
    values, gates = reference_states.float().chunk(2, dim=-1)
    expected = values * torch.nn.functional.silu(gates)
    actual = swiglu(hidden_states)
    assert_close(actual, expected)
    compare_gradients(actual, expected, (hidden_states,), (reference_states,))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_clipped_swiglu_forward_and_backward(dtype: torch.dtype) -> None:
    hidden_states = (random_tensor((5, 3, 62), dtype, 110) * 3).requires_grad_()
    reference_states = hidden_states.detach().clone().requires_grad_()
    values, gates = reference_states.float().chunk(2, dim=-1)
    values = values.clamp(-2.0, 2.0)
    gates = gates.clamp(max=2.0)
    expected = (values + 0.3) * gates * torch.sigmoid(gates * 1.7)
    actual = clipped_swiglu(hidden_states, limit=2.0, alpha=1.7, bias=0.3)
    assert_close(actual, expected)
    compare_gradients(actual, expected, (hidden_states,), (reference_states,))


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


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_partial_rope_forward_and_backward(
    interleaved: bool, dtype: torch.dtype
) -> None:
    hidden_states = random_tensor((2, 7, 3, 36), dtype, 111).requires_grad_()
    positions = torch.arange(7, device="npu", dtype=torch.float32)
    frequencies = torch.arange(8, device="npu", dtype=torch.float32) / 8
    angles = positions[:, None] * frequencies[None, :]
    if interleaved:
        cosine = angles.cos().repeat_interleave(2, dim=-1).to(dtype).requires_grad_()
        sine = angles.sin().repeat_interleave(2, dim=-1).to(dtype).requires_grad_()
    else:
        cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype)
        sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype)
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
    compare_gradients(
        actual,
        expected,
        (hidden_states, cosine, sine),
        (reference_states, reference_cosine, reference_sine),
    )


def test_qk_rope_forward_and_backward() -> None:
    dtype = torch.bfloat16
    query = random_tensor((2, 7, 4, 32), dtype, 112).requires_grad_()
    key = random_tensor((2, 7, 2, 32), dtype, 113).requires_grad_()
    reference_query = query.detach().clone().requires_grad_()
    reference_key = key.detach().clone().requires_grad_()
    positions = torch.arange(7, device="npu", dtype=torch.float32)
    frequencies = torch.arange(8, device="npu", dtype=torch.float32) / 8
    angles = positions[:, None] * frequencies[None, :]
    cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype)
    sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype)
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
