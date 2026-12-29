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
from functools import cache, lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

from ascendkernel.core.ops.matmul import Projection
from ascendkernel.core.runtime import device_guard, raw_stream, torch

ARCH = "dav-2201"
KINDS = (
    "rms_norm",
    "l2_norm",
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


@lru_cache(maxsize=256)
def cube_layout(
    rows: int,
    columns: int,
    depth: int,
    batch: int,
    batched: bool,
    dtype: str,
    tile_rows: int,
    wide: bool,
) -> tuple[int, Launch]:
    """Cache launch parameters without keeping any stream or tensor alive."""
    if depth > 65535 or (batched and (rows % 64 or columns % 64 or depth % 32)):
        raise ValueError("Cube requires 64x64x32 padding and K stride at most 65535")
    code = ("float16", "bfloat16", "float32", "int8").index(dtype)
    if code < 2 and wide:
        code += 4
    elif code == 2 and not batched and not wide:
        code = 6
    tile_columns = 64 if tile_rows == 16 else tile_rows
    step = 32 if tile_rows == 64 else 64
    if tile_rows == 32 or (
        dtype != "int8" and depth >= 512 and (tile_rows < 128 or dtype != "float32")
    ):
        step = 128
    row_tiles = (rows + tile_rows - 1) // tile_rows
    column_tiles = (columns + tile_columns - 1) // tile_columns
    blocks = min(24, batch * row_tiles * column_tiles)
    return code, Launch("cube_product", (tile_rows, tile_columns, step), dtype, blocks)


def cube(lib, stream, tensors, dtype, tile_rows, wide):
    a, b, result = tensors
    rows, depth = a.size(-2), a.size(-1)
    columns = result.size(-1)
    batched = a.ndim == 3
    batch = a.size(0) if batched else 1
    code, launch = cube_layout(
        rows, columns, depth, batch, batched, dtype, tile_rows, wide
    )
    prefix = (batch,) if batched else ()
    panel = (columns, depth) if 2 <= code <= 5 else (depth, columns)
    if b.shape != prefix + panel or result.shape != prefix + (rows, columns):
        raise ValueError("invalid Cube layout")
    status = lib.launch_cube(
        stream,
        launch.blocks,
        a.data_ptr(),
        b.data_ptr(),
        result.data_ptr(),
        batch,
        rows,
        columns,
        depth,
        code,
        tile_rows,
    )
    return status, launch


def vector(lib, stream, tensors, kind, parameters):
    first = tensors[0]
    width = 2048
    count = first.numel() // width
    valid = 0
    factors = (0.0, 0.0, 0.0)
    tile = (width,)
    if kind in ("rms_norm", "l2_norm", "softmax", "sum", "amax"):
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
    if name == "projection":
        dtype, tile_rows, transpose = parameters[:3]
        dispatch = lib.launch_cube
        entry = ctypes.cast(dispatch, ctypes.c_void_p).value

        def bind_projection(rows: int, columns: int, depth: int) -> Projection:
            if max(rows * depth, depth * columns, rows * columns) >= 2**32:
                raise ValueError("expected 32-bit addressable matrices")
            code, launch = cube_layout(
                rows, columns, depth, 1, False, dtype, tile_rows, transpose
            )

            def project(
                left: torch.Tensor, right: torch.Tensor, host: ModuleType | None
            ) -> torch.Tensor:
                if host is not None:
                    output = host.cube(
                        left, right, entry, launch.blocks, code, tile_rows
                    )
                else:
                    output = left.new_empty((rows, columns))
                    status = dispatch(
                        raw_stream(left.device.index),
                        launch.blocks,
                        left.data_ptr(),
                        right.data_ptr(),
                        output.data_ptr(),
                        1,
                        rows,
                        columns,
                        depth,
                        code,
                        tile_rows,
                    )
                    if status:
                        raise RuntimeError(
                            f"Ascend C cube_product failed with ACL error {status}"
                        )
                launches = recording.get()
                if launches is not None:
                    launches.append(launch)
                return output

            return project

        return bind_projection
    if name in ("point", "row", "cube"):
        kind = parameters[0]
        if name == "cube":
            parameters = (kind, 128 if parameters[1] else 64, parameters[2])
    elif name == "packed":
        kind, dtype, width, epsilon = parameters
        if not 0 < width <= (16384 if kind == "rms_norm" else 4096):
            raise ValueError("packed width exceeds local memory")
        code = ("float16", "bfloat16", "float32").index(dtype)
        gated = kind == "swiglu"
        packed_name = "wide_rms_norm" if width > 4096 else "packed_" + kind
        packed_tile = (1, min(width, 4096))
    elif name == "index":
        kind = "scatter_rows" if parameters[0] else "gather_rows"
    else:
        kind = {"transpose": "transpose", "combine": "weighted_pair", "adam": "adamw"}[
            name
        ]

    def run(*tensors):
        device = tensors[0].device
        if device.type != "npu":
            raise ValueError(
                "expected contiguous 32-bit addressable tensors on one NPU"
            )
        for tensor in tensors:
            if (
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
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
                if status or recording.get() is not None:
                    launch = Launch(packed_name, packed_tile, dtype, blocks)
                else:
                    return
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
