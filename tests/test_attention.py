"""Numerical and gradient tests for attention.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import flash_attention

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.npu.synchronize()
    tolerance = {torch.float32: 8e-4, torch.float16: 6e-2, torch.bfloat16: 1.5e-1}[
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


def reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    is_causal: bool,
) -> torch.Tensor:
    query_float = query.float().permute(0, 2, 1, 3)
    key_float = key.float().permute(0, 2, 1, 3)
    value_float = value.float().permute(0, 2, 1, 3)
    groups = query.shape[2] // key.shape[2]
    key_float = key_float.repeat_interleave(groups, dim=1)
    value_float = value_float.repeat_interleave(groups, dim=1)
    scores = query_float @ key_float.transpose(-1, -2) * query.shape[-1] ** -0.5
    if is_causal:
        query_positions = torch.arange(query.shape[1], device="npu")[:, None]
        query_positions += key.shape[1] - query.shape[1]
        key_positions = torch.arange(key.shape[1], device="npu")[None, :]
        scores = scores.masked_fill(
            key_positions > query_positions, torch.finfo(scores.dtype).min
        )
    expected = torch.softmax(scores, dim=-1) @ value_float
    return expected.permute(0, 2, 1, 3)


def compare_gradients(
    actual: torch.Tensor,
    expected: torch.Tensor,
    actual_inputs: tuple[torch.Tensor, ...],
    expected_inputs: tuple[torch.Tensor, ...],
    seed: int,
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


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_flash_attention_matches_reference_with_gqa(
    is_causal: bool, dtype: torch.dtype
) -> None:
    query = random_tensor((2, 35, 4, 36), dtype, 15)
    key = random_tensor((2, 67, 2, 36), dtype, 15)
    value = random_tensor((2, 67, 2, 28), dtype, 15)
    expected = reference_attention(query, key, value, is_causal)
    actual = flash_attention(query, key, value, is_causal=is_causal)
    assert_close(actual, expected)


def test_flash_attention_decode_with_mqa() -> None:
    query = random_tensor((2, 1, 4, 32), torch.float16, 17)
    key = random_tensor((2, 65, 1, 32), torch.float16, 17)
    value = random_tensor((2, 65, 1, 32), torch.float16, 17)
    expected = reference_attention(query, key, value, True)
    actual = flash_attention(query, key, value, is_causal=True)
    assert_close(actual, expected)


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_flash_attention_forward_and_backward(
    is_causal: bool, dtype: torch.dtype
) -> None:
    query = random_tensor((2, 19, 4, 20), dtype, 407).requires_grad_()
    key = random_tensor((2, 29, 2, 20), dtype, 408).requires_grad_()
    value = random_tensor((2, 29, 2, 16), dtype, 409).requires_grad_()
    expected = reference_attention(query, key, value, is_causal)
    actual = flash_attention(query, key, value, is_causal=is_causal)
    assert_close(actual, expected)
    compare_gradients(
        actual,
        expected,
        (query, key, value),
        (query, key, value),
        410,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("query_length", [7, 31, 32])
def test_empty_and_late_masked_tiles(dtype: torch.dtype, query_length: int) -> None:
    """A fully hidden first tile must not poison later keys or any gradients."""
    generator = torch.Generator().manual_seed(319)
    host = [
        torch.randn(shape, generator=generator, dtype=dtype)
        for shape in ((1, query_length, 4, 18), (1, 73, 2, 18), (1, 73, 2, 21))
    ]
    keep = torch.zeros((1, query_length, 73), dtype=torch.bool)
    keep[:, 1:, 64:] = True
    keep[:, 3, :10] = True
    device_inputs = [t.to("npu").requires_grad_() for t in host]
    cpu_inputs = [t.double().requires_grad_() for t in host]
    query, key, value = cpu_inputs
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.repeat_interleave(2, 2).transpose(1, 2),
        value.repeat_interleave(2, 2).transpose(1, 2),
        attn_mask=keep[:, None],
    ).transpose(1, 2)
    actual = flash_attention(*device_inputs, attention_mask=keep.to("npu"))
    upstream = torch.randn(expected.shape, generator=generator, dtype=dtype)
    gradients = torch.autograd.grad(actual, device_inputs, upstream.to("npu"))
    targets = torch.autograd.grad(expected, cpu_inputs, upstream.double())
    torch.npu.synchronize()
    assert actual[0, 0].cpu().count_nonzero() == 0
    assert gradients[0][0, 0].cpu().count_nonzero() == 0
    for gradient in gradients[1:]:
        assert gradient.cpu()[:, 10:64].count_nonzero() == 0
    for result, reference in zip(
        (actual, *gradients), (expected, *targets), strict=True
    ):
        error = (result.detach().cpu().double() - reference).norm() / reference.norm()
        assert error < max(2 * torch.finfo(dtype).eps, 2e-5)
