"""Layouts and contracts shared by explicit Ascend device launchers."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Protocol

try:
    import torch
except ImportError:
    torch = None


class Program(Protocol):
    def __call__(self, name: str, *parameters: int | str | float) -> Callable: ...


def bind(operation: Callable, program: Program) -> Callable:
    """Keep device selection explicit through both forward and backward."""
    bound = partial(operation, program)
    bound.__doc__ = operation.__doc__
    bound.__name__ = operation.__name__
    return bound


def validate(*tensors: torch.Tensor) -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for Ascend operators")
    first = tensors[0]
    if first.device.type != "npu" or first.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("expected FP16, BF16 or FP32 NPU tensors")
    if any(
        t.device != first.device
        or t.dtype != first.dtype
        or not t.numel()
        or not t.ndim
        for t in tensors
    ):
        raise ValueError("expected nonempty tensors with matching dtype and device")
