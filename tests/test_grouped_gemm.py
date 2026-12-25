"""Differential and gradient tests for packed M-grouped BF16 GEMM."""

from pathlib import Path

import pytest
import torch

from ascendkernel.api.grouped_gemm import grouped_gemm
from ascendkernel.backends.grouped_gemm import (
    CannGroupedGemmBackend,
    NativeGroupedGemmBackend,
    select_grouped_gemm_backend,
)
from validation.comparator import assert_numerically_close, load_tolerance

TOLERANCE = load_tolerance(Path("configs/tolerances/bf16_gemm_v2.json"))


def check_grouped_gemm(
    backend: str,
    group_sizes: list[int],
    output_columns: int,
    reduction_size: int,
) -> None:
    device = torch.device("npu" if backend in ("cann", "native") else "cpu")
    generator = torch.Generator(device=device).manual_seed(42)
    input_tensor = torch.randn(
        (sum(group_sizes), reduction_size),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ).requires_grad_()
    weight = torch.randn(
        (len(group_sizes), output_columns, reduction_size),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ).requires_grad_()
    sizes = torch.tensor(group_sizes, dtype=torch.int64)
    output = grouped_gemm(input_tensor, weight, sizes, backend=backend, strict=True)

    reference_outputs = []
    row_start = 0
    for expert_index, row_count in enumerate(group_sizes):
        row_end = row_start + row_count
        reference_outputs.append(
            input_tensor.detach().cpu()[row_start:row_end].double()
            @ weight.detach().cpu()[expert_index].double().T
        )
        row_start = row_end
    reference = torch.cat(reference_outputs).bfloat16()
    assert_numerically_close(output, reference, TOLERANCE)

    output_gradient = torch.randn(
        output.shape,
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    input_gradient, weight_gradient = torch.autograd.grad(
        output, (input_tensor, weight), output_gradient
    )
    reference_input_gradients = []
    reference_weight_gradients = []
    row_start = 0
    for expert_index, row_count in enumerate(group_sizes):
        row_end = row_start + row_count
        expert_gradient = output_gradient.cpu()[row_start:row_end].double()
        expert_input = input_tensor.detach().cpu()[row_start:row_end].double()
        reference_input_gradients.append(
            expert_gradient @ weight.detach().cpu()[expert_index].double()
        )
        reference_weight_gradients.append(expert_gradient.T @ expert_input)
        row_start = row_end
    assert_numerically_close(
        input_gradient, torch.cat(reference_input_gradients).bfloat16(), TOLERANCE
    )
    assert_numerically_close(
        weight_gradient, torch.stack(reference_weight_gradients).bfloat16(), TOLERANCE
    )
    if device.type == "npu":
        torch.npu.synchronize()
    assert weight_gradient.cpu()[sizes == 0].count_nonzero() == 0


@pytest.mark.parametrize(
    ("group_sizes", "output_columns", "reduction_size"),
    [
        ([2, 0, 3, 1], 5, 7),
        ([0, 0, 0], 4, 3),
        ([1, 2], 0, 3),
        ([1, 2], 4, 0),
    ],
)
def test_reference_forward_dx_dw(
    group_sizes: list[int], output_columns: int, reduction_size: int
) -> None:
    check_grouped_gemm("reference", group_sizes, output_columns, reduction_size)


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("backend", ["cann", "native"])
@pytest.mark.parametrize(
    ("group_sizes", "output_columns", "reduction_size"),
    [
        ([2, 0, 3, 1], 5, 7),
        ([17, 0, 31, 5], 19, 33),
        ([0, 0, 0], 4, 3),
        ([1, 2], 0, 3),
        ([1, 2], 4, 0),
    ],
)
def test_npu_forward_dx_dw(
    backend: str,
    group_sizes: list[int],
    output_columns: int,
    reduction_size: int,
) -> None:
    check_grouped_gemm(backend, group_sizes, output_columns, reduction_size)


@pytest.mark.parametrize(
    "group_sizes",
    [
        torch.tensor([1, -1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([1, 1], dtype=torch.int64),
    ],
)
def test_rejects_invalid_group_sizes(group_sizes: torch.Tensor) -> None:
    input_tensor = torch.zeros((1, 3), dtype=torch.bfloat16)
    weight = torch.zeros((2, 4, 3), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="group_sizes"):
        grouped_gemm(input_tensor, weight, group_sizes, backend="reference")


def test_auto_npu_selection_prefers_measured_cann_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        CannGroupedGemmBackend, "is_available", lambda self, device_type: True
    )
    monkeypatch.setattr(
        NativeGroupedGemmBackend, "is_available", lambda self, device_type: True
    )
    backend = select_grouped_gemm_backend("auto", "npu", strict=True)
    assert isinstance(backend, CannGroupedGemmBackend)
    assert isinstance(
        select_grouped_gemm_backend("native", "npu", strict=True),
        NativeGroupedGemmBackend,
    )


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("backend", ["cann", "native"])
def test_npu_group_sizes_match_cpu_group_sizes(backend: str) -> None:
    generator = torch.Generator(device="npu").manual_seed(42)
    input_tensor = torch.randn(
        (6, 7), dtype=torch.bfloat16, device="npu", generator=generator
    ).requires_grad_()
    weight = torch.randn(
        (4, 5, 7), dtype=torch.bfloat16, device="npu", generator=generator
    ).requires_grad_()
    group_sizes = torch.tensor([2, 0, 3, 1], dtype=torch.int64)
    output_gradient = torch.randn(
        (6, 5), dtype=torch.bfloat16, device="npu", generator=generator
    )
    expected_output = grouped_gemm(
        input_tensor, weight, group_sizes, backend=backend, strict=True
    )
    expected_gradients = torch.autograd.grad(
        expected_output, (input_tensor, weight), output_gradient
    )
    actual_output = grouped_gemm(
        input_tensor, weight, group_sizes.npu(), backend=backend, strict=True
    )
    actual_gradients = torch.autograd.grad(
        actual_output, (input_tensor, weight), output_gradient
    )
    torch.testing.assert_close(actual_output, expected_output, rtol=0, atol=0)
    for actual, expected in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.npu.synchronize()
