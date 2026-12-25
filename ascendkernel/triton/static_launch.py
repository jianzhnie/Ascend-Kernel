"""Reuse Triton's compiled grid for inference with tensor-only runtime arguments."""

import os

try:
    import torch
except ImportError:
    torch = None

try:
    from torch_npu._C import _npu_getCurrentRawStreamNoWait as current_stream
except ImportError:
    current_stream = None

# Keep only executable launchers. Inputs, outputs and ACL streams belong to each call.
runners = {}


def launch(kernel, grid: tuple[int, int, int], tensors: tuple, constants: tuple):
    """Launch same-dtype buffers with compile-time scalars on the current stream."""
    first = tensors[0]
    if first.device.index != torch.npu.current_device():
        with torch.npu.device(first.device):
            return kernel[grid](*tensors, *constants)
    if (
        getattr(kernel, "pre_run_hooks", True)
        or os.environ.get("TRITON_DEBUG") == "1"
        or any(tensor.data_ptr() % 16 for tensor in tensors)
    ):
        return kernel[grid](*tensors, *constants)
    key = (kernel, first.device, first.dtype, grid, constants)
    runner = runners.get(key)
    if runner is None:
        compiled = kernel[grid](*tensors, *constants)
        if compiled is not None:
            if len(runners) >= 256:
                runners.clear()
            runners[key] = compiled[grid]
    elif current_stream is not None:
        # Triton-Ascend enqueues the launch on the same task queue as torch-npu.
        runner(*tensors, stream=current_stream(first.device.index))
    else:
        runner(*tensors)
