"""Tests for the public dense GEMM input contract."""

import pytest
import torch

from ascendkernel.core.contracts.gemm import GemmContract


def test_contract_rejects_non_contiguous_input() -> None:
    input_tensor = torch.randn((8, 12), dtype=torch.bfloat16).T
    weight = torch.randn((4, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="contiguous"):
        GemmContract().validate(input_tensor, weight)


@pytest.mark.parametrize(
    ("input_shape", "weight_shape", "message"),
    [
        ((2, 3, 4), (5, 4), "rank-2"),
        ((2, 3), (5, 4), "same K"),
    ],
)
def test_contract_rejects_invalid_shapes(
    input_shape: tuple[int, ...], weight_shape: tuple[int, ...], message: str
) -> None:
    input_tensor = torch.randn(input_shape, dtype=torch.bfloat16)
    weight = torch.randn(weight_shape, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=message):
        GemmContract().validate(input_tensor, weight)


def test_contract_rejects_non_finite_values() -> None:
    input_tensor = torch.ones((2, 3), dtype=torch.bfloat16)
    input_tensor[0, 0] = torch.nan
    weight = torch.ones((4, 3), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="finite"):
        GemmContract().validate(input_tensor, weight)
