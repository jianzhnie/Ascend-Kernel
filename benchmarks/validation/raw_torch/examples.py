"""Repeatable input generation and exact per-output dtype contracts."""

from dataclasses import dataclass, field
from functools import partial
from typing import Protocol

import torch

from benchmarks.validation.raw_torch import BaselineCase


class TensorOperation(Protocol):
    def __call__(
        self, *tensors: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, ...]: ...


@dataclass(kw_only=True)
class Examples:
    device: torch.device
    dtype: torch.dtype
    seed: int
    boundary: bool
    generator: torch.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.generator = torch.Generator().manual_seed(self.seed)

    def sample(self, *shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=self.generator) * 0.25).to(self.dtype)

    def case(
        self,
        name: str,
        operation: TensorOperation,
        inputs: tuple[torch.Tensor, ...],
        reference: torch.Tensor | tuple[torch.Tensor, ...],
        *,
        direction: str = "forward",
    ) -> BaselineCase:
        """FP64 references denote a final cast to the input precision."""
        references = reference if isinstance(reference, tuple) else (reference,)
        output_dtypes = tuple(
            self.dtype if value.dtype == torch.float64 else value.dtype
            for value in references
        )
        arguments = tuple(value.to(self.device) for value in inputs)
        return BaselineCase(
            name,
            arguments,
            partial(operation, *arguments),
            reference,
            output_dtypes,
            direction,
        )
