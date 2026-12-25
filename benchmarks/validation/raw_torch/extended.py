"""Eager benchmark families on a single device."""

from collections.abc import Iterator

from benchmarks.validation.raw_torch import BaselineCase
from benchmarks.validation.raw_torch.attention import cache_cases, sparse_cases
from benchmarks.validation.raw_torch.examples import Examples
from benchmarks.validation.raw_torch.experts import expert_cases
from benchmarks.validation.raw_torch.primitives import fusion_cases, tensor_cases
from benchmarks.validation.raw_torch.quantization import quantization_cases
from benchmarks.validation.raw_torch.sampling import sampling_cases
from benchmarks.validation.raw_torch.sequence import sequence_cases
from benchmarks.validation.raw_torch.training import objective_cases, optimizer_cases

FAMILIES = {
    "tensor": tensor_cases,
    "fusion": fusion_cases,
    "quantization": quantization_cases,
    "sampling": sampling_cases,
    "sparse": sparse_cases,
    "cache": cache_cases,
    "sequence": sequence_cases,
    "expert": expert_cases,
    "objective": objective_cases,
    "optimizer": optimizer_cases,
}


def extended_cases(
    examples: Examples, family: str | None = None
) -> Iterator[BaselineCase]:
    for name, generate in FAMILIES.items():
        if family is None or name == family:
            examples.generator.manual_seed(examples.seed)
            yield from generate(examples)
