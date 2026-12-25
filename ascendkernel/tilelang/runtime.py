"""Optional Ascend JIT and per-call launch accounting for TileLang kernels."""

from __future__ import annotations

import ctypes
import hashlib
import multiprocessing
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import ModuleType
from typing import Protocol

from ascendkernel.core.ops.matmul import Projection
from ascendkernel.core.runtime import device_guard, raw_stream

try:
    import torch
except ImportError:
    torch = None


@cache
def backend():
    try:
        import tilelang
        import tilelang.language as language
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "TileLang-Ascend and a compatible CANN runtime are required"
        ) from error
    if not hasattr(language, "alloc_ub") or not hasattr(language, "gemm_v0"):
        raise RuntimeError("Install the Ascend A2/A3 distribution of TileLang")
    return tilelang, language


def compiler_versions() -> dict[str, str]:
    tilelang, _ = backend()
    return {
        "tilelang_version": version("tilelang"),
        "tilelang_build": tilelang.__version__,
        "tilelang_target": "ascendc",
    }


@dataclass(frozen=True)
class Launch:
    kernel: str
    tile: tuple[int, ...]
    dtype: str
    jit_ms: float


recording: ContextVar[list[Launch] | None] = ContextVar(
    "tilelang_launches", default=None
)


projection_plans: dict[tuple[int, ...], tuple] = {}


@contextmanager
def capture_launches() -> Iterator[list[Launch]]:
    launches = []
    token = recording.set(launches)
    try:
        # Keep autograd in this context during inspection, outside timed calls.
        with torch.autograd.set_multithreading_enabled(False):
            yield launches
    finally:
        recording.reset(token)


class Program:
    """Compile once per specialization and record only completed dispatches."""

    def __init__(
        self,
        function,
        name: str,
        tile: tuple[int, ...],
        dtype: str = "float32",
        *,
        direct_float: bool = False,
    ) -> None:
        tilelang, _ = backend()
        start = time.perf_counter()
        flags = []
        if direct_float:
            _, columns, depth = tile
            header = Path(__file__).with_name("float_panel.h")
            flags = [
                f"-include{header}",
                f"-DASCENDKERNEL_PANEL_DEPTH={depth}",
                f"-DASCENDKERNEL_PANEL_COLUMNS={columns}",
                f"-DASCENDKERNEL_PANEL_{hashlib.sha256(header.read_bytes()).hexdigest()}",
            ]
        self.compiled = tilelang.compile(
            function,
            target="ascendc",
            compile_flags=flags,
            pass_configs={
                tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
                tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
                tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
            },
        )
        self.launch = Launch(name, tile, dtype, (time.perf_counter() - start) * 1000)


@cache
def compiler() -> ProcessPoolExecutor:
    # TBE and TileLang load incompatible global TVM registries.
    return ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    )


@cache
def environment() -> dict[str, str]:
    return compiler().submit(compiler_versions).result()


@dataclass(frozen=True)
class Artifact:
    launch: Launch
    library: bytes
    arity: int
    dimensions: tuple[tuple[int, int], ...]


def compile_program(name: str, parameters: tuple[int | str | float, ...]) -> Artifact:
    from ascendkernel.tilelang import kernels

    factories = {
        "cube": kernels.cube_program,
        "projection": kernels.projection_program,
        "packed": kernels.packed_program,
        "point": kernels.point_program,
        "row": kernels.row_program,
        "transpose": kernels.transpose_program,
        "index": kernels.index_program,
        "adam": kernels.adam_program,
        "combine": kernels.combine_program,
    }
    program = factories[name](*parameters)
    adapter = program.compiled.adapter
    if adapter.result_idx or adapter.workspace_idx or adapter.auto_gm_idx:
        raise RuntimeError("TileLang launcher requires explicit output buffers")
    dimensions = tuple(
        (int(i), int(j)) for i, j in adapter.dynamic_symbolic_map.values()
    )
    return Artifact(
        program.launch,
        Path(adapter.lib._name).read_bytes(),
        len(adapter.params),
        dimensions,
    )


class Launcher:
    """Invoke the generated C entry point on the current ACL stream."""

    def __init__(self, artifact: Artifact) -> None:
        with NamedTemporaryFile(suffix=".so") as library:
            library.write(artifact.library)
            library.flush()
            self.dispatch = ctypes.CDLL(library.name).call
        if artifact.launch.kernel.startswith("packed_"):
            group, self.row_width = artifact.launch.tile
            self.row_group = group
        elif artifact.launch.kernel == "wide_rms_norm":
            _, strip, chunks = artifact.launch.tile
            self.row_width = strip * chunks
            self.row_group = 2
        self.arity = artifact.arity
        self.dimensions = artifact.dimensions
        self.launch = artifact.launch
        self.transpose_right = self.launch.dtype in ("float32", "int8")
        self.dispatch.restype = None
        self.dispatch.argtypes = (
            [ctypes.c_void_p] * self.arity
            + [ctypes.c_int64] * len(self.dimensions)
            + [ctypes.c_void_p]
        )

    def bind_projection(self, rows: int, columns: int, depth: int) -> Projection:
        """Resolve symbolic dimensions once for validated contiguous matrices."""
        right_shape = (columns, depth) if self.transpose_right else (depth, columns)
        shapes = ((rows, depth), right_shape, (rows, columns))
        sizes = tuple(shapes[i][j] for i, j in self.dimensions)
        if self.arity != 3 or len(sizes) != 3:
            raise ValueError("expected three matrices and three symbolic dimensions")
        first, second, third = sizes
        entry = ctypes.cast(self.dispatch, ctypes.c_void_p).value

        def project(
            left: torch.Tensor, right: torch.Tensor, host: ModuleType | None
        ) -> torch.Tensor:
            if host is not None:
                if len(projection_plans) >= 256:
                    projection_plans.clear()
                key = host.geometry(left, right)
                projection_plans[key] = (entry, first, second, third, self)
                output = host.launch_tilelang(left, right, entry, first, second, third)
            else:
                output = left.new_empty((rows, columns))
                self.dispatch(
                    left.data_ptr(),
                    right.data_ptr(),
                    output.data_ptr(),
                    first,
                    second,
                    third,
                    raw_stream(left.device.index),
                )
            launches = recording.get()
            if launches is not None:
                launches.append(self.launch)
            return output

        return project

    def __call__(self, *tensors: torch.Tensor) -> None:
        device = tensors[0].device
        if len(tensors) != self.arity or device.type != "npu":
            raise ValueError("expected contiguous input and output buffers on one NPU")
        arguments = []
        for tensor in tensors:
            if tensor.device != device or not tensor.is_contiguous():
                raise ValueError(
                    "expected contiguous input and output buffers on one NPU"
                )
            arguments.append(tensor.data_ptr())
        for index, axis in self.dimensions:
            arguments.append(tensors[index].size(axis))
        with device_guard(device):
            arguments.append(raw_stream(device.index))
            self.dispatch(*arguments)
        launches = recording.get()
        if launches is not None:
            launches.append(self.launch)


class ProjectionFactory(Protocol):
    def __call__(self, rows: int, columns: int, depth: int) -> Projection: ...


@cache
def program(name: str, *parameters: int | str | float) -> Launcher | ProjectionFactory:
    artifact = compiler().submit(compile_program, name, parameters).result()
    launcher = Launcher(artifact)
    if name == "projection":
        launcher.transpose_right = parameters[2]
        return launcher.bind_projection
    if name == "cube" and parameters[2]:
        launcher.transpose_right = True
    return launcher
