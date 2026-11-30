"""Numerical and gradient tests for activation.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import clipped_swiglu, swiglu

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
def test_swiglu_matches_torch_silu(dtype: torch.dtype) -> None:
    hidden_states = random_tensor((7, 3, 94), dtype, 14)
    values, gates = hidden_states.float().chunk(2, dim=-1)
    expected = values * torch.nn.functional.silu(gates)
    assert_close(swiglu(hidden_states), expected)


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
