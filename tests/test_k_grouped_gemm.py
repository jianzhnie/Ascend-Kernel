"""Differential and gradient tests for K-grouped BF16 GEMM."""

from pathlib import Path

import pytest
import torch

from ascendkernel.api.k_grouped_gemm import k_grouped_gemm
from ascendkernel.backends.k_grouped_gemm import (
    CannKGroupedGemmBackend,
    NativeKGroupedGemmBackend,
    select_k_grouped_gemm_backend,
)
from validation.comparator import assert_numerically_close, load_tolerance

TOLERANCE = load_tolerance(Path("configs/tolerances/bf16_gemm_v2.json"))


def check_k_grouped_gemm(
    backend: str, group_sizes: list[int], row_count: int, output_columns: int
) -> None:
    device = torch.device("npu" if backend in ("cann", "native") else "cpu")
    generator = torch.Generator(device=device).manual_seed(42)
    input_tensor = torch.randn(
        (row_count, sum(group_sizes)),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ).requires_grad_()
    weight = torch.randn(
        (len(group_sizes), max(group_sizes), output_columns),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ).requires_grad_()
    sizes = torch.tensor(group_sizes, dtype=torch.int64)
    output = k_grouped_gemm(input_tensor, weight, sizes, backend=backend, strict=True)

    reference_outputs = []
    column_start = 0
    for expert_index, column_count in enumerate(group_sizes):
        column_end = column_start + column_count
        reference_outputs.append(
            input_tensor.detach().cpu()[:, column_start:column_end].double()
            @ weight.detach().cpu()[expert_index, :column_count].double()
        )
        column_start = column_end
    reference = torch.stack(reference_outputs).bfloat16()
    assert_numerically_close(output, reference, TOLERANCE)

    output_gradient = torch.randn(
        output.shape, dtype=torch.bfloat16, device=device, generator=generator
    )
    input_gradient, weight_gradient = torch.autograd.grad(
        output, (input_tensor, weight), output_gradient
    )
    reference_input_gradients = []
    reference_weight_gradients = []
    column_start = 0
    for expert_index, column_count in enumerate(group_sizes):
        column_end = column_start + column_count
        expert_input = input_tensor.detach().cpu()[:, column_start:column_end].double()
        expert_weight = weight.detach().cpu()[expert_index, :column_count]
        expert_gradient = output_gradient.cpu()[expert_index].double()
        reference_input_gradients.append(expert_gradient @ expert_weight.double().T)
        reference_weight_gradients.append(expert_input.T @ expert_gradient)
        column_start = column_end
    assert_numerically_close(
        input_gradient,
        torch.cat(reference_input_gradients, dim=1).bfloat16(),
        TOLERANCE,
    )
    reference_weight = torch.zeros_like(weight.detach().cpu())
    for expert_index, column_count in enumerate(group_sizes):
        reference_weight[expert_index, :column_count] = reference_weight_gradients[
            expert_index
        ]
    assert_numerically_close(weight_gradient, reference_weight.bfloat16(), TOLERANCE)
    if device.type == "npu":
        torch.npu.synchronize()


@pytest.mark.parametrize(
    ("group_sizes", "row_count", "output_columns"),
    [([2, 0, 3, 1], 4, 5), ([0, 0, 0], 3, 4), ([1, 2], 0, 4), ([1, 2], 3, 0)],
)
def test_reference_forward_dx_dw(
    group_sizes: list[int], row_count: int, output_columns: int
) -> None:
    check_k_grouped_gemm("reference", group_sizes, row_count, output_columns)


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("backend", ["cann", "native"])
@pytest.mark.parametrize(
    ("group_sizes", "row_count", "output_columns"),
    [
        ([2, 0, 3, 1], 4, 5),
        ([17, 0, 31, 5], 8, 19),
        ([0, 0, 0], 3, 4),
        ([1, 2], 0, 4),
        ([1, 2], 3, 0),
    ],
)
def test_npu_forward_dx_dw(
    backend: str, group_sizes: list[int], row_count: int, output_columns: int
) -> None:
    check_k_grouped_gemm(backend, group_sizes, row_count, output_columns)


@pytest.mark.parametrize(
    "group_sizes",
    [
        torch.tensor([1, -1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([1, 1], dtype=torch.int64),
    ],
)
def test_rejects_invalid_group_sizes(group_sizes: torch.Tensor) -> None:
    input_tensor = torch.zeros((2, 3), dtype=torch.bfloat16)
    weight = torch.zeros((2, 3, 4), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="group_sizes"):
        k_grouped_gemm(input_tensor, weight, group_sizes, backend="reference")


def test_auto_npu_selection_prefers_measured_cann_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        CannKGroupedGemmBackend, "is_available", lambda self, device_type: True
    )
    monkeypatch.setattr(
        NativeKGroupedGemmBackend, "is_available", lambda self, device_type: True
    )
    backend = select_k_grouped_gemm_backend("auto", "npu", strict=True)
    assert isinstance(backend, CannKGroupedGemmBackend)
    assert isinstance(
        select_k_grouped_gemm_backend("native", "npu", strict=True),
        NativeKGroupedGemmBackend,
    )
