"""CPU and NPU differential tests for unified BF16 GEMM."""

import pytest
import torch

from ascendkernel.api.gemm import gemm
from benchmarks.validation.comparator import (
    assert_numerically_close,
    compare_tensors,
)
from benchmarks.validation.inputs import make_gemm_inputs
from benchmarks.validation.tolerances import BF16_GEMM_V2


def check_forward_and_gradients(
    backend: str, row_count: int, output_columns: int, reduction_size: int, seed: int
) -> None:
    device = torch.device("npu" if backend in ("cann", "native") else "cpu")
    input_tensor, weight = make_gemm_inputs(
        row_count, output_columns, reduction_size, torch.bfloat16, device, seed
    )
    input_tensor.requires_grad_()
    weight.requires_grad_()
    output = gemm(input_tensor, weight, backend=backend, strict=True)
    reference_float = (
        input_tensor.detach().cpu().double() @ weight.detach().cpu().double().T
    )
    assert (
        compare_tensors(output, reference_float).relative_l2
        <= BF16_GEMM_V2.relative_l2_max
    )
    assert_numerically_close(output, reference_float.bfloat16(), BF16_GEMM_V2)
    output_gradient = torch.randn(
        output.shape, dtype=output.dtype, device=output.device
    )
    input_gradient, weight_gradient = torch.autograd.grad(
        output, (input_tensor, weight), output_gradient
    )
    reference_gradient = output_gradient.cpu().double()
    reference_input = input_tensor.detach().cpu().double()
    reference_weight = weight.detach().cpu().double()
    assert_numerically_close(
        input_gradient, (reference_gradient @ reference_weight).bfloat16(), BF16_GEMM_V2
    )
    assert_numerically_close(
        weight_gradient,
        (reference_gradient.T @ reference_input).bfloat16(),
        BF16_GEMM_V2,
    )
    if device.type == "npu":
        torch.npu.synchronize()


@pytest.mark.parametrize(
    ("rows", "columns", "reduction"),
    [(1, 1, 1), (17, 19, 33), (0, 4, 3), (4, 0, 3), (4, 5, 0)],
)
def test_reference_forward_and_gradients(
    rows: int, columns: int, reduction: int
) -> None:
    check_forward_and_gradients("reference", rows, columns, reduction, 42)


@pytest.mark.npu
@pytest.mark.parametrize("backend", ["cann", "native"])
@pytest.mark.parametrize(
    ("rows", "columns", "reduction"),
    [(1, 1, 16), (17, 19, 33), (128, 256, 64)],
)
def test_npu_forward_dx_dw(
    backend: str, rows: int, columns: int, reduction: int
) -> None:
    check_forward_and_gradients(backend, rows, columns, reduction, 42)


@pytest.mark.npu
@pytest.mark.parametrize("backend", ["cann", "native"])
@pytest.mark.parametrize(
    ("rows", "columns", "reduction"),
    [(0, 4, 3), (4, 0, 3), (4, 5, 0)],
)
def test_npu_empty_dimensions(
    backend: str, rows: int, columns: int, reduction: int
) -> None:
    check_forward_and_gradients(backend, rows, columns, reduction, 42)
