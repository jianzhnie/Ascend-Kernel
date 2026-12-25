"""Numerical and gradient tests for matmul.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import bmm, gemm, grouped_gemm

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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gemm_matches_torch_with_partial_tiles(dtype: torch.dtype) -> None:
    left = random_tensor((37, 51), dtype, 11)
    right = random_tensor((51, 29), dtype, 11)
    expected = left.float() @ right.float()
    assert_close(gemm(left, right), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_grouped_gemm_matches_independent_groups(dtype: torch.dtype) -> None:
    counts_list = [0, 17, 3, 32]
    left = random_tensor((52, 35), dtype, 12)
    right = random_tensor((4, 35, 27), dtype, 12)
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
def test_gemm_forward_and_backward(dtype: torch.dtype) -> None:
    left = random_tensor((19, 27), dtype, 401).requires_grad_()
    right = random_tensor((27, 21), dtype, 402).requires_grad_()
    reference_left = left.detach().clone().requires_grad_()
    reference_right = right.detach().clone().requires_grad_()
    expected = reference_left.float() @ reference_right.float()
    actual = gemm(left, right)
    assert_close(actual, expected)
    compare_gradients(
        actual, expected, (left, right), (reference_left, reference_right), 403
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_grouped_gemm_forward_and_backward(dtype: torch.dtype) -> None:
    counts_list = [0, 7, 3, 6]
    left = random_tensor((16, 19), dtype, 404).requires_grad_()
    right = random_tensor((4, 19, 21), dtype, 405).requires_grad_()
    counts = torch.tensor(counts_list, device="npu", dtype=torch.int64)
    reference_left = left.detach().clone().requires_grad_()
    reference_right = right.detach().clone().requires_grad_()
    expected_parts = []
    row_start = 0
    for group_index, row_count in enumerate(counts_list):
        group = reference_left[row_start : row_start + row_count].float()
        expected_parts.append(group @ reference_right[group_index].float())
        row_start += row_count
    expected = torch.cat(expected_parts)
    actual = grouped_gemm(left, right, counts)
    assert_close(actual, expected)
    compare_gradients(
        actual, expected, (left, right), (reference_left, reference_right), 406
    )


def test_non_contiguous_input_is_rejected() -> None:
    left = torch.randn((16, 32), device="npu", dtype=torch.float16).t()
    right = torch.randn((16, 16), device="npu", dtype=torch.float16)
    with pytest.raises(ValueError, match="contiguous"):
        gemm(left, right)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_strided_batch_product_and_gradients(dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(74)
    left = torch.randn(3, 33, 17, dtype=dtype, generator=generator)
    right = torch.randn(3, 21, 33, dtype=dtype, generator=generator)
    gradient = torch.randn(3, 17, 21, dtype=dtype, generator=generator)
    inputs = [t.to("npu").transpose(1, 2).requires_grad_() for t in (left, right)]
    cpu = [t.double().transpose(1, 2).requires_grad_() for t in (left, right)]
    expected = torch.bmm(*cpu)
    actual = bmm(*inputs)
    gradients = torch.autograd.grad(actual, inputs, gradient.to("npu"))
    targets = torch.autograd.grad(expected, cpu, gradient.double())
    torch.npu.synchronize()
    for result, reference in zip(
        (actual, *gradients), (expected, *targets), strict=True
    ):
        assert result.dtype == dtype
        difference = result.detach().cpu().double() - reference
        assert difference.norm() / reference.norm() < max(torch.finfo(dtype).eps, 2e-5)
