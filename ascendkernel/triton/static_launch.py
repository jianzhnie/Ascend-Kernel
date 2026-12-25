"""Reuse Triton's compiled grid for inference with tensor-only runtime arguments."""

from __future__ import annotations

import os
from types import ModuleType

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
gemm_plans: dict[tuple[int, ...], tuple] = {}


def cached_gemm(
    host: ModuleType, kernel, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor | None:
    """Respect hooks even on a plan hit after profiling has been enabled."""
    if (
        not gemm_plans
        or kernel.pre_run_hooks
        or CompiledKernel.launch_enter_hook is not None
        or CompiledKernel.launch_exit_hook is not None
    ):
        return None
    return host.triton(left, right, gemm_plans)


def launch(
    kernel,
    grid: tuple[int, int, int],
    tensors: tuple,
    constants: tuple,
    *,
    gemm_host: ModuleType | None = None,
):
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
        if compiled is None:
            return
        if len(runners) >= 256:
            runners.clear()
            gemm_plans.clear()
        runner = compiled[grid]
        dispatch = None
        # Triton-Ascend 3.2 checks binary handles on every access to compiled.run.
        if current_stream is not None and triton_version == "3.2.0":
            dispatch = compiled.run, compiled.function, compiled.packed_metadata
        runners[key] = runner, dispatch
    else:
        runner, dispatch = cached
    if gemm_host is not None and dispatch is not None:
        plan_key = gemm_host.geometry(first, tensors[1])
        if plan_key is not None:
            gemm_plans[plan_key] = (*dispatch, grid[0], runner)
    if cached is None:
        return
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
