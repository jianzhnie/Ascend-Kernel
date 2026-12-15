"""Differential tests for differentiable masked M-grouped BF16 GEMM."""

from pathlib import Path

import pytest
import torch

from ascendkernel.api.masked_grouped_gemm import masked_grouped_gemm
from validation.comparator import assert_numerically_close, load_tolerance

TOLERANCE = load_tolerance(Path("configs/tolerances/bf16_gemm_v2.json"))


def check_masked_grouped_gemm(
    backend: str,
    group_sizes: list[int],
    maximum_rows: int,
    output_columns: int,
    reduction_size: int,
) -> None:
    device = torch.device("npu" if backend in ("cann", "native") else "cpu")
    generator = torch.Generator(device=device).manual_seed(42)
    input_tensor = torch.randn(
        (len(group_sizes), maximum_rows, reduction_size),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    for expert_index, row_count in enumerate(group_sizes):
        input_tensor[expert_index, row_count:] = 1_000_000
    input_tensor.requires_grad_()
    weight = torch.randn(
        (len(group_sizes), output_columns, reduction_size),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    ).requires_grad_()
    sizes = torch.tensor(group_sizes, dtype=torch.int64)
    output = masked_grouped_gemm(
        input_tensor, weight, sizes, backend=backend, strict=True
    )
    reference_input = input_tensor.detach().cpu()
    valid_rows = torch.arange(maximum_rows).unsqueeze(0) < sizes.unsqueeze(1)
    reference_input = torch.where(
        valid_rows.unsqueeze(-1), reference_input, torch.zeros_like(reference_input)
    )
    reference_outputs = []
    for expert_index in range(len(group_sizes)):
        reference_outputs.append(
            reference_input[expert_index].double()
            @ weight.detach().cpu()[expert_index].double().T
        )
    reference = torch.stack(reference_outputs).bfloat16()
    reference = torch.where(
        valid_rows.unsqueeze(-1), reference, torch.zeros_like(reference)
    )
    assert_numerically_close(output, reference, TOLERANCE)

    output_gradient = torch.randn(
        output.shape, dtype=torch.bfloat16, device=device, generator=generator
    )
    input_gradient, weight_gradient = torch.autograd.grad(
        output, (input_tensor, weight), output_gradient
    )
    masked_output_gradient = torch.where(
        valid_rows.unsqueeze(-1),
        output_gradient.cpu(),
        torch.zeros_like(output_gradient.cpu()),
    )
    reference_input_gradients = []
    reference_weight_gradients = []
    for expert_index in range(len(group_sizes)):
        expert_gradient = masked_output_gradient[expert_index].double()
        expert_input = reference_input[expert_index].double()
        expert_weight = weight.detach().cpu()[expert_index].double()
        reference_input_gradients.append(expert_gradient @ expert_weight)
        reference_weight_gradients.append(expert_gradient.T @ expert_input)
    expected_input_gradient = torch.stack(reference_input_gradients).bfloat16()
    assert_numerically_close(input_gradient, expected_input_gradient, TOLERANCE)
    assert_numerically_close(
        weight_gradient, torch.stack(reference_weight_gradients).bfloat16(), TOLERANCE
    )
    if device.type == "npu":
        torch.npu.synchronize()


@pytest.mark.parametrize(
    ("group_sizes", "maximum_rows", "output_columns", "reduction_size"),
    [([2, 0, 3, 1], 4, 7, 5), ([0, 0], 3, 4, 2), ([1, 2], 2, 0, 3), ([1, 2], 2, 4, 0)],
)
def test_reference_forward_dx_dw(
    group_sizes: list[int], maximum_rows: int, output_columns: int, reduction_size: int
) -> None:
    check_masked_grouped_gemm(
        "reference", group_sizes, maximum_rows, output_columns, reduction_size
    )


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("backend", ["cann", "native"])
@pytest.mark.parametrize(
    ("group_sizes", "maximum_rows", "output_columns", "reduction_size"),
    [([2, 0, 3, 1], 4, 7, 5), ([0, 0], 3, 4, 2), ([1, 2], 2, 0, 3), ([1, 2], 2, 4, 0)],
)
def test_npu_forward_dx_dw(
    backend: str,
    group_sizes: list[int],
    maximum_rows: int,
    output_columns: int,
    reduction_size: int,
) -> None:
    check_masked_grouped_gemm(
        backend, group_sizes, maximum_rows, output_columns, reduction_size
    )


@pytest.mark.parametrize(
    "group_sizes",
    [
        torch.tensor([1, -1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([1, 4], dtype=torch.int64),
    ],
)
def test_rejects_invalid_group_sizes(group_sizes: torch.Tensor) -> None:
    input_tensor = torch.zeros((2, 3, 5), dtype=torch.bfloat16)
    weight = torch.zeros((2, 4, 5), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="group_sizes"):
        masked_grouped_gemm(input_tensor, weight, group_sizes, backend="reference")
