"""Numerical and gradient tests for convolution.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import causal_conv1d, causal_conv1d_update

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


@pytest.mark.parametrize("activate", [False, True])
def test_causal_conv1d_forward_and_backward(activate: bool) -> None:
    dtype = torch.bfloat16
    hidden_states = random_tensor((2, 7, 19), dtype, 304).requires_grad_()
    weight = random_tensor((4, 19), dtype, 305).requires_grad_()
    bias = random_tensor((19,), dtype, 306).requires_grad_()
    residual = random_tensor((2, 7, 19), dtype, 307).requires_grad_()
    reference_states = hidden_states.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference_bias = bias.detach().clone().requires_grad_()
    reference_residual = residual.detach().clone().requires_grad_()
    padded = torch.nn.functional.pad(reference_states.float(), (0, 0, 3, 0))
    expected = torch.nn.functional.conv1d(
        padded.transpose(1, 2), reference_weight.float().t().unsqueeze(1), groups=19
    ).transpose(1, 2)
    expected += reference_bias.float()
    if activate:
        expected = torch.nn.functional.silu(expected)
    expected += reference_residual.float()
    actual = causal_conv1d(hidden_states, weight, bias, residual, activate=activate)
    assert_close(actual, expected)
    gradient = random_tensor(actual.shape, dtype, 308)
    actual_gradients = torch.autograd.grad(
        actual, (hidden_states, weight, bias, residual), gradient
    )
    expected_gradients = torch.autograd.grad(
        expected,
        (reference_states, reference_weight, reference_bias, reference_residual),
        gradient.float(),
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient)


def test_causal_conv1d_decode_update() -> None:
    dtype = torch.float32
    hidden_states = random_tensor((2, 5, 1), dtype, 309)
    conv_state = random_tensor((2, 5, 3), dtype, 310)
    weight = random_tensor((5, 4), dtype, 311)
    bias = random_tensor((5,), dtype, 312)
    actual, new_state = causal_conv1d_update(hidden_states, conv_state, weight, bias)
    history = torch.cat((conv_state, hidden_states), dim=-1)
    expected = (history * weight.unsqueeze(0)).sum(-1, keepdim=True) + bias[
        None, :, None
    ]
    expected = torch.nn.functional.silu(expected)
    assert_close(actual, expected)
    assert_close(new_state, history[..., 1:])
