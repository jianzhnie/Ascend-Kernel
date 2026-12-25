"""Layouts and contracts shared by explicit Ascend device launchers."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from typing import Protocol

try:
    import torch
except ImportError:
    torch = None


try:
    from torch_npu._C import _npu_getCurrentRawStream as raw_stream
except ImportError:

    def raw_stream(device_index: int) -> int:
        return torch.npu.current_stream(device_index).npu_stream


def device_guard(device: torch.device):
    if device.index == torch.npu.current_device():
        return nullcontext()
    return torch.npu.device(device)


class Program(Protocol):
    def __call__(self, name: str, *parameters: int | str | float) -> Callable: ...


def bind(operation: Callable, program: Program) -> Callable:
    """Keep device selection explicit through both forward and backward."""
    bound = partial(operation, program)
    bound.__doc__ = operation.__doc__
    bound.__name__ = operation.__name__
    return bound


DTYPE_NAMES = (
    {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}
    if torch is not None
    else {}
)


def validate(first: torch.Tensor, *others: torch.Tensor) -> str:
    """Check NPU inputs and resolve the backend dtype once."""
    if torch is None:
        raise RuntimeError("PyTorch is required for Ascend operators")
    dtype = DTYPE_NAMES.get(first.dtype)
    device = first.device
    if device.type != "npu" or dtype is None:
        raise ValueError("expected FP16, BF16 or FP32 NPU tensors")
    if not first.ndim or not first.numel():
        raise ValueError("expected nonempty tensors with matching dtype and device")
    for tensor in others:
        if (
            tensor.device != device
            or tensor.dtype != first.dtype
            or not tensor.ndim
            or not tensor.numel()
        ):
            raise ValueError("expected nonempty tensors with matching dtype and device")
    return dtype


def packed_rows(program: Program, states: torch.Tensor, weight=None, epsilon=0.0):
    """Pad contiguous RMSNorm and SwiGLU inputs to the selected device tile."""
    gated = weight is None
    width = states.size(-1) // 2 if gated else states.size(-1)
    rows = states.numel() // states.size(-1)
    dtype = DTYPE_NAMES[states.dtype]
    launch = program("packed", "swiglu" if gated else "rms_norm", dtype, width, epsilon)
    tile = launch.row_width
    extra = -rows % launch.row_group
    if not gated and not extra and width == tile and states.ndim == 2:
        result = states.new_empty((rows, width))
        launch(states, weight, result)
        return result
    values = states.view(rows, states.size(-1))
    if tile != width or extra:
        if gated:
            values = torch.nn.functional.pad(
                values.view(rows, 2, width), (0, tile - width, 0, 0, 0, extra)
            ).flatten(1)
        else:
            values = torch.nn.functional.pad(values, (0, tile - width, 0, extra))
            if tile != width:
                weight = torch.nn.functional.pad(weight, (0, tile - width))
    result = states.new_empty((rows + extra, tile))
    launch(values, values if gated else weight, result)
    if extra or tile != width:
        result = result[:rows, :width].contiguous()
    return result.view(*states.shape[:-1], width)
