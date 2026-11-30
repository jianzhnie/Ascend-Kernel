"""Numerical and gradient tests for moe.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import moe_token_permute, moe_token_unpermute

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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_moe_permute_unpermute_forward_and_backward(dtype: torch.dtype) -> None:
    hidden_states = random_tensor((5, 13), dtype, 301).requires_grad_()
    topk_indices = torch.tensor(
        [[2, 0], [1, 2], [0, 0], [3, 1], [2, 2]],
        device="npu",
        dtype=torch.int64,
    )
    topk_weights = random_tensor((5, 2), dtype, 302).requires_grad_()
    permuted, sorted_indices, counts = moe_token_permute(hidden_states, topk_indices, 4)
    assert counts.cpu().tolist() == [3, 2, 4, 1]
    expected_permuted = hidden_states.float().repeat_interleave(2, dim=0)
    expected_permuted = expected_permuted[sorted_indices]
    assert_close(permuted, expected_permuted)
    actual = moe_token_unpermute(permuted, sorted_indices, 2, topk_weights.flatten())
    expected = (
        expected_permuted[torch.argsort(sorted_indices)].reshape(5, 2, 13)
        * topk_weights.float().unsqueeze(-1)
    ).sum(1)
    assert_close(actual, expected)
    gradient = random_tensor(actual.shape, dtype, 303)
    actual_gradients = torch.autograd.grad(
        actual, (hidden_states, topk_weights), gradient
    )
    expected_gradients = torch.autograd.grad(
        expected, (hidden_states, topk_weights), gradient.float()
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient)
