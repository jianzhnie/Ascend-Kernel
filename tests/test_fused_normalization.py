"""Numerical and gradient tests for fused_normalization.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import dropout_add_rms_norm, gated_rms_norm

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
) -> None:
    gradient = random_tensor(actual.shape, actual.dtype, 200)
    actual_gradients = torch.autograd.grad(actual, actual_inputs, gradient)
    expected_gradients = torch.autograd.grad(
        expected, expected_inputs, gradient.float()
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gated_rms_norm_forward_and_backward(dtype: torch.dtype) -> None:
    hidden_states = random_tensor((3, 5, 33), dtype, 205).requires_grad_()
    gate = random_tensor((3, 5, 33), dtype, 206).requires_grad_()
    weight = random_tensor((33,), dtype, 207).requires_grad_()
    reference_states = hidden_states.detach().clone().requires_grad_()
    reference_gate = gate.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    states_float = reference_states.float()
    normalized = states_float * torch.rsqrt(
        states_float.square().mean(-1, keepdim=True) + 1e-5
    )
    expected = normalized * reference_weight.float()
    expected *= torch.nn.functional.silu(reference_gate.float())
    actual = gated_rms_norm(hidden_states, gate, weight, epsilon=1e-5)
    assert_close(actual, expected)
    compare_gradients(
        actual,
        expected,
        (hidden_states, gate, weight),
        (reference_states, reference_gate, reference_weight),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_dropout_add_rms_norm_matches_torch(dtype: torch.dtype) -> None:
    torch.npu.manual_seed(208)
    hidden_states = random_tensor((4, 5, 31), dtype, 209).requires_grad_()
    residual = random_tensor((4, 5, 31), dtype, 210).requires_grad_()
    weight = random_tensor((31,), dtype, 211).requires_grad_()
    actual, actual_sum = dropout_add_rms_norm(
        hidden_states, residual, weight, dropout_probability=0.25, epsilon=1e-5
    )
    torch.npu.manual_seed(208)
    random_values = torch.rand(
        hidden_states.shape, dtype=torch.float32, device=hidden_states.device
    )
    mask = (random_values >= 0.25).float()
    reference_states = hidden_states.detach().clone().requires_grad_()
    reference_residual = residual.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    summed = reference_states.float() * mask / 0.75 + reference_residual.float()
    expected = summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-5)
    expected *= reference_weight.float()
    assert_close(actual, expected)
    assert_close(actual_sum, summed)
    output_gradient = random_tensor(actual.shape, dtype, 212)
    sum_gradient = random_tensor(actual_sum.shape, dtype, 213)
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
