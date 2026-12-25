"""Build once for CANN 9.1 A2/A3 and dispatch on the current ACL stream."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from ascendkernel.llm.runtime import device_guard, raw_stream, torch

ARCH = "dav-2201"
KINDS = (
    "rms_norm",
    "softmax",
    "sum",
    "amax",
    "silu",
    "sigmoid",
    "gelu_tanh",
    "swiglu",
    "weighted_pair",
    "adamw",
    "transpose",
    "gather_rows",
    "scatter_rows",
)


@dataclass(frozen=True)
class Launch:
    kernel: str
    tile: tuple[int, ...]
    dtype: str
    blocks: int


recording: ContextVar[list[Launch] | None] = ContextVar(
    "ascendc_launches", default=None
)


@contextmanager
def capture_launches() -> Iterator[list[Launch]]:
    entries = []
    token = recording.set(entries)
    try:
        # Keep autograd in this context during inspection, outside timed calls.
        with torch.autograd.set_multithreading_enabled(False):
            yield entries
    finally:
        recording.reset(token)


@cache
def library() -> tuple[ctypes.CDLL, dict]:
    compiler = shutil.which("bisheng")
    root = os.environ.get("ASCEND_HOME_PATH")
    if not compiler or not root:
        raise RuntimeError("Source CANN 9.1 with bisheng before using Ascend C")
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[
        0
    ]
    src = Path(__file__).with_name("kernels.cpp")
    with TemporaryDirectory(prefix="ascendkernel-") as directory:
        binary = Path(directory) / "operators.so"
        start = time.perf_counter()
        process = subprocess.run(
            [
                compiler,
                f"--npu-arch={ARCH}",
                "-std=c++17",
                "-O2",
                "-xasc",
                f"-I{root}/include",
                f"-I{root}/pkg_inc",
                f"-I{root}/pkg_inc/runtime",
                f"-L{root}/lib64",
                "-lruntime",
                "-lascendcl",
                "-fPIC",
                "--shared",
                str(src),
                "-o",
                str(binary),
            ],
            cwd=directory,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if process.returncode:
            raise RuntimeError(f"Ascend C compilation failed\n{process.stdout}")
        duration = (time.perf_counter() - start) * 1000
        lib = ctypes.CDLL(str(binary))
    pointer, integer = ctypes.c_void_p, ctypes.c_uint32
    lib.launch_cube.argtypes = [pointer, integer] + [pointer] * 3 + [integer] * 6
    lib.launch_vector.argtypes = (
        [pointer, integer] + [pointer] * 7 + [integer] * 4 + [ctypes.c_float] * 3
    )
    lib.launch_packed.argtypes = (
        [pointer, integer] + [pointer] * 3 + [integer] * 4 + [ctypes.c_float]
    )
    lib.launch_packed.restype = ctypes.c_int
    lib.launch_cube.restype = lib.launch_vector.restype = ctypes.c_int
    return lib, {
        "ascendc_compiler": version,
        "ascendc_arch": ARCH,
        "ascendc_compile_ms": duration,
    }


def environment() -> dict:
    return library()[1].copy()


def cube(lib, stream, tensors, dtype, large, wide):
    a, b, result = tensors
    batch, rows, depth = a.shape
    columns = result.size(-1)
    if depth > 65535 or rows % 64 or columns % 64 or depth % 32:
        raise ValueError("Cube requires 64x64x32 padding and K stride at most 65535")
    code = ("float16", "bfloat16", "float32", "int8").index(dtype)
    if code < 2 and wide:
        code += 4
    panel = (batch, columns, depth) if code >= 2 else (batch, depth, columns)
    if b.shape != panel or result.shape != (batch, rows, columns):
        raise ValueError("invalid Cube layout")
    side, step = (128, 64) if large else (64, 32)
    blocks = min(24, batch * (rows // side) * (columns // side))
    status = lib.launch_cube(
        stream,
        blocks,
        a.data_ptr(),
        b.data_ptr(),
        result.data_ptr(),
        batch,
        rows,
        columns,
        depth,
        code,
        large,
    )
    return status, Launch("cube_product", (side, side, step), dtype, blocks)


def vector(lib, stream, tensors, kind, parameters):
    first = tensors[0]
    width = 2048
    count = first.numel() // width
    valid = 0
    factors = (0.0, 0.0, 0.0)
    tile = (width,)
    if kind in ("rms_norm", "softmax", "sum", "amax"):
        _, width, valid, epsilon = parameters
        count = first.size(0)
        factors = (epsilon, 0.0, 0.0)
        tile = (1, width)
    elif kind == "transpose":
        count, width = first.shape
        if max(count, width) > 524288:
            raise ValueError("transpose exceeds the DMA stride limit")
        tile = (32, 32)
    elif kind in ("gather_rows", "scatter_rows"):
        count = tensors[1].numel()
        width = first.size(1)
        valid = tensors[2].size(0) if kind == "scatter_rows" else first.size(0)
        tile = (1, min(width, 2048))
    elif kind == "adamw":
        step, rate, decay = parameters
        factors = (rate / (1 - 0.9**step), 1 / (1 - 0.999**step), 1 - rate * decay)
    tasks = count * width // 1024 if kind == "transpose" else count
    blocks = min(48, tasks)
    pointers = [tensor.data_ptr() for tensor in tensors]
    pointers.extend([None] * (7 - len(pointers)))
    status = lib.launch_vector(
        stream, blocks, *pointers, KINDS.index(kind), count, width, valid, *factors
    )
    return status, Launch(kind, tile, "float32", blocks)


@cache
def program(name: str, *parameters):
    """Select the device entry once per specialization, with no alternate backend."""
    lib, _ = library()
    if name in ("point", "row", "cube"):
        kind = parameters[0]
    elif name == "packed":
        kind, dtype, width, epsilon = parameters
        if not 0 < width <= 4096:
            raise ValueError("packed width exceeds local memory")
        code = ("float16", "bfloat16", "float32").index(dtype)
        gated = kind == "swiglu"
    elif name == "index":
        kind = "scatter_rows" if parameters[0] else "gather_rows"
    else:
        kind = {"transpose": "transpose", "combine": "weighted_pair", "adam": "adamw"}[
            name
        ]

    def run(*tensors):
        device = tensors[0].device
        if device.type != "npu" or any(
            t.device != device or not t.is_contiguous() or not 0 < t.numel() < 2**32
            for t in tensors
        ):
            raise ValueError(
                "expected contiguous 32-bit addressable tensors on one NPU"
            )
        with device_guard(device):
            stream = raw_stream(device.index)
            if name == "cube":
                status, launch = cube(lib, stream, tensors, *parameters)
            elif name == "packed":
                x, weight, result = tensors
                rows = x.size(0)
                blocks = min(rows, 48)
                status = lib.launch_packed(
                    stream,
                    blocks,
                    x.data_ptr(),
                    weight.data_ptr(),
                    result.data_ptr(),
                    rows,
                    width,
                    code,
                    gated,
                    epsilon,
                )
                launch = Launch("packed_" + kind, (1, width), dtype, blocks)
            else:
                status, launch = vector(lib, stream, tensors, kind, parameters)
        if status:
            raise RuntimeError(
                f"Ascend C {launch.kernel} launch failed with ACL error {status}"
            )
        log = recording.get()
        if log is not None:
            log.append(launch)

    if name == "packed":
        run.row_width = width
        run.row_group = 1
    run.transpose_right = name == "cube" and (
        kind in ("float32", "int8") or parameters[2]
    )
    return run
