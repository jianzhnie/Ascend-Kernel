"""Reuse Triton's compiled grid for inference with tensor-only runtime arguments."""

import os

try:
    import torch
except ImportError:
    torch = None

try:
    from torch_npu._C import _npu_getCurrentRawStreamNoWait as current_stream
    from triton import __version__ as triton_version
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
    cached = runners.get(key)
    if cached is None:
        compiled = kernel[grid](*tensors, *constants)
        if compiled is not None:
            if len(runners) >= 256:
                runners.clear()
            runner = compiled[grid]
            dispatch = None
            # Triton-Ascend 3.2 checks binary handles on every access to compiled.run.
            if current_stream is not None and triton_version == "3.2.0":
                dispatch = compiled.run, compiled.function, compiled.packed_metadata
            runners[key] = runner, dispatch
        return
    runner, dispatch = cached
    if current_stream is None:
        runner(*tensors)
        return
    stream = current_stream(device.index)
    if (
        CompiledKernel.launch_enter_hook is not None
        or CompiledKernel.launch_exit_hook is not None
        or torch.autograd._profiler_enabled()
    ):
        runner(*tensors, stream=stream)
    elif dispatch is None:
        runner(*addresses, stream=stream)
    else:
        run, function, metadata = dispatch
        run(*grid, stream, function, metadata, None, None, None, *addresses)
