"""Numerical and gradient tests for normalization.py and regularization.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import (
    add_rms_norm,
    l2_norm,
    layer_norm,
    rms_norm,
    rms_norm_without_weight,
    softmax,
)

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.npu.synchronize()
    tolerance = {torch.float32: 5e-4, torch.float16: 5e-2, torch.bfloat16: 1.2e-1}[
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
    seed: int = 200,
) -> None:
    gradient = random_tensor(actual.shape, actual.dtype, seed)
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
def test_rms_norm_matches_float32_reference(dtype: torch.dtype) -> None:
    hidden_states = random_tensor((3, 5, 67), dtype, 13)
    weight = random_tensor((67,), dtype, 13)
    states_float = hidden_states.float()
    expected = (
        states_float
        * torch.rsqrt(states_float.square().mean(-1, keepdim=True) + 1e-5)
        * weight.float()
    )
    assert_close(rms_norm(hidden_states, weight, epsilon=1e-5), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [67, 1536])
def test_rms_norm_forward_and_backward(dtype: torch.dtype, width: int) -> None:
    hidden_states = random_tensor((3, 5, width), dtype, 102).requires_grad_()
    weight = random_tensor((width,), dtype, 103).requires_grad_()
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
def test_rms_norm_without_weight_forward_and_backward(dtype: torch.dtype) -> None:
    hidden_states = random_tensor((3, 5, 67), dtype, 109).requires_grad_()
    reference_states = hidden_states.detach().clone().requires_grad_()
    states_float = reference_states.float()
    expected = states_float * torch.rsqrt(
        states_float.square().mean(-1, keepdim=True) + 1e-5
    )
    actual = rms_norm_without_weight(hidden_states, epsilon=1e-5)
    assert_close(actual, expected)
    compare_gradients(actual, expected, (hidden_states,), (reference_states,))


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
def test_layer_norm_forward_and_backward(dtype: torch.dtype) -> None:
    hidden_states = random_tensor((3, 5, 37), dtype, 201).requires_grad_()
    weight = random_tensor((37,), dtype, 202).requires_grad_()
    bias = random_tensor((37,), dtype, 203).requires_grad_()
    reference_states = hidden_states.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference_bias = bias.detach().clone().requires_grad_()
    expected = torch.nn.functional.layer_norm(
        reference_states.float(),
        (37,),
        reference_weight.float(),
        reference_bias.float(),
        1e-5,
    )
    actual = layer_norm(hidden_states, weight, bias, epsilon=1e-5)
    assert_close(actual, expected)
    compare_gradients(
        actual,
        expected,
        (hidden_states, weight, bias),
        (reference_states, reference_weight, reference_bias),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_softmax_forward_and_backward(dtype: torch.dtype) -> None:
    hidden_states = random_tensor((4, 6, 53), dtype, 204).requires_grad_()
    reference_states = hidden_states.detach().clone().requires_grad_()
    expected = torch.softmax(reference_states.float(), dim=-1)
    actual = softmax(hidden_states)
    assert_close(actual, expected)
    compare_gradients(actual, expected, (hidden_states,), (reference_states,))
