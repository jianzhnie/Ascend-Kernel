"""Optional host dispatch for contiguous inference matrices on torch-npu 2.14."""

from __future__ import annotations

import os
import shutil
import warnings
from functools import cache
from pathlib import Path
from types import ModuleType

from ascendkernel.core.runtime import torch


@cache
def gemm_host() -> ModuleType | None:
    """Use the installed PyTorch ABI when the NPU toolchain is available."""
    if (
        torch is None
        or not torch.__version__.startswith("2.14.")
        or os.environ.get("ASCEND_KERNEL_GEMM_HOST") == "0"
        or os.environ.get("PYTORCH_NO_NPU_MEMORY_CACHING") == "1"
        or not os.environ.get("ASCEND_HOME_PATH")
        or not shutil.which("ninja")
        or not shutil.which(os.environ.get("CXX", "c++"))
    ):
        return None
    import torch_npu
    from torch.utils.cpp_extension import load

    root = Path(torch_npu.__file__).parent
    if not torch_npu.__version__.startswith("2.14."):
        return None
    try:
        return load(
            name="ascendkernel_gemm_plans",
            sources=[str(Path(__file__).with_name("host.cpp"))],
            extra_include_paths=[str(root / "include")],
            extra_cflags=["-O2", "-fvisibility=hidden"],
            extra_ldflags=[
                f"-L{root / 'lib'}",
                f"-L{os.environ['ASCEND_HOME_PATH']}/lib64",
                "-ltorch_npu",
                "-lascendcl",
            ],
            with_cuda=False,
        )
    except (OSError, ImportError, RuntimeError) as error:
        warnings.warn(
            f"GEMM host extension unavailable, using Python launchers: {error}",
            stacklevel=2,
        )
        return None


def projection_host(
    left: torch.Tensor, right: torch.Tensor, *, initialized: bool = False
) -> ModuleType | None:
    """Avoid bypassing tensor subclass dispatch and non-NPU backends."""
    if (
        torch is None
        or type(left) is not torch.Tensor
        or type(right) not in (torch.Tensor, torch.nn.Parameter)
        or (not initialized and left.device.type != "npu")
    ):
        return None
    return gemm_host()


def host_projection(
    left: torch.Tensor, right: torch.Tensor
) -> tuple[ModuleType, int, int, int] | None:
    """Resolve the shape for a contiguous inference projection."""
    host = projection_host(left, right)
    if host is None:
        return None
    shape = host.geometry(left, right)
    if shape is None:
        return None
    rows, columns, depth, _, _ = shape
    return host, rows, columns, depth
