"""Deterministic GEMM input generation for reproducible validation."""

from typing import Literal

import torch


def make_gemm_inputs(
    row_count: int,
    output_columns: int,
    reduction_size: int,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
    distribution: Literal["normal", "long_tail", "zeros"] = "normal",
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (row_count + output_columns, reduction_size)
    if distribution == "zeros":
        values = torch.zeros(shape, dtype=dtype, device=device)
    else:
        values = torch.randn(shape, dtype=dtype, device=device, generator=generator)
        if distribution == "long_tail":
            values = values * torch.where(
                torch.rand(shape, device=device, generator=generator) < 0.01,
                100.0,
                1.0,
            )
    return values[:row_count].contiguous(), values[row_count:].contiguous()
