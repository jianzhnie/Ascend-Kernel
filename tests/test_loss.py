"""Numerical and gradient tests for loss.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import cross_entropy, fused_linear_cross_entropy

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


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_cross_entropy_forward_and_backward(reduction: str) -> None:
    dtype = torch.bfloat16
    logits = random_tensor((3, 5, 67), dtype, 214).requires_grad_()
    labels = torch.randint(0, 67, (3, 5), device="npu", dtype=torch.int64)
    labels[0, 0] = -100
    labels[1, 1] = -100
    reference_logits = logits.detach().clone().requires_grad_()
    expected = torch.nn.functional.cross_entropy(
        reference_logits.float().reshape(-1, 67),
        labels.reshape(-1),
        ignore_index=-100,
        reduction=reduction,
    )
    actual = cross_entropy(logits, labels, reduction=reduction)
    if reduction == "none":
        expected = expected.reshape(labels.shape)
    assert_close(actual, expected)
    compare_gradients(actual, expected, (logits,), (reference_logits,))


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_fused_linear_cross_entropy_forward_and_backward(reduction: str) -> None:
    dtype = torch.bfloat16
    hidden_states = random_tensor((7, 23), dtype, 215).requires_grad_()
    weight = random_tensor((67, 23), dtype, 216).requires_grad_()
    labels = torch.randint(0, 67, (7,), device="npu", dtype=torch.int64)
    labels[0] = -100
    labels[3] = -100
    reference_states = hidden_states.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    expected_logits = reference_states.float() @ reference_weight.float().t()
    expected = torch.nn.functional.cross_entropy(
        expected_logits, labels, ignore_index=-100, reduction=reduction
    )
    actual = fused_linear_cross_entropy(
        hidden_states,
        weight,
        labels,
        vocabulary_tile_size=17,
        reduction=reduction,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=5e-2)
    compare_gradients(
        actual,
        expected,
        (hidden_states, weight),
        (reference_states, reference_weight),
    )
