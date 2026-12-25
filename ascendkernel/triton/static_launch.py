"""Reuse Triton's compiled grid for inference with tensor-only runtime arguments."""

import os

try:
    import torch
except ImportError:
    torch = None

try:
    from torch_npu._C import _npu_getCurrentRawStreamNoWait as current_stream
    from triton.compiler import CompiledKernel
except ImportError:
    current_stream = None

# Keep only executable launchers. Inputs, outputs and ACL streams belong to each call.
runners = {}


def launch(kernel, grid: tuple[int, int, int], tensors: tuple, constants: tuple):
    """Launch same-dtype buffers with compile-time scalars on the current stream."""
    first = tensors[0]
    device = first.device
    if device.index != torch.npu.current_device():
        with torch.npu.device(device):
            return kernel[grid](*tensors, *constants)
    if getattr(kernel, "pre_run_hooks", True) or os.environ.get("TRITON_DEBUG") == "1":
        return kernel[grid](*tensors, *constants)
    addresses = []
    for tensor in tensors:
        address = tensor.data_ptr()
        if address % 16:
            return kernel[grid](*tensors, *constants)
        addresses.append(address)
    key = (kernel, device, first.dtype, grid, constants)
    runner = runners.get(key)
    if runner is None:
        compiled = kernel[grid](*tensors, *constants)
        if compiled is not None:
            if len(runners) >= 256:
                runners.clear()
            runners[key] = compiled[grid]
    elif current_stream is not None:
        # Use the validated addresses once. Profiling hooks still need tensor shapes.
        if (
            CompiledKernel.launch_enter_hook is not None
            or CompiledKernel.launch_exit_hook is not None
            or torch.autograd._profiler_enabled()
        ):
            runner(*tensors, stream=current_stream(device.index))
        else:
            runner(*addresses, stream=current_stream(device.index))
    else:
        runner(*tensors)
