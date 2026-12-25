"""Optional Ascend JIT and per-call launch accounting for TileLang kernels."""

from __future__ import annotations

import ctypes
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


def validate(*tensors: torch.Tensor) -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for TileLang-Ascend")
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


@dataclass(frozen=True)
class Launch:
    kernel: str
    tile: tuple[int, ...]
    dtype: str
    jit_ms: float


recording: ContextVar[list[Launch] | None] = ContextVar(
    "tilelang_launches", default=None
)


@contextmanager
def capture_launches() -> Iterator[list[Launch]]:
    launches = []
    token = recording.set(launches)
    try:
        yield launches
    finally:
        recording.reset(token)


class Program:
    """Compile once per specialization and record only completed dispatches."""

    def __init__(
        self, function, name: str, tile: tuple[int, ...], dtype: str = "float32"
    ) -> None:
        tilelang, _ = backend()
        start = time.perf_counter()
        self.compiled = tilelang.compile(
            function,
            target="ascendc",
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
        self.arity = artifact.arity
        self.dimensions = artifact.dimensions
        self.launch = artifact.launch
        self.dispatch.restype = None
        self.dispatch.argtypes = (
            [ctypes.c_void_p] * self.arity
            + [ctypes.c_int64] * len(self.dimensions)
            + [ctypes.c_void_p]
        )

    def __call__(self, *tensors: torch.Tensor) -> None:
        device = tensors[0].device
        if (
            len(tensors) != self.arity
            or device.type != "npu"
            or any(t.device != device or not t.is_contiguous() for t in tensors)
        ):
            raise ValueError("expected contiguous input and output buffers on one NPU")
        pointers = [t.data_ptr() for t in tensors]
        sizes = [tensors[i].size(j) for i, j in self.dimensions]
        with torch.npu.device(device):
            self.dispatch(
                *pointers, *sizes, torch.npu.current_stream(device).npu_stream
            )
        launches = recording.get()
        if launches is not None:
            launches.append(self.launch)


@cache
def program(name: str, *parameters: int | str | float) -> Launcher:
    artifact = compiler().submit(compile_program, name, parameters).result()
    return Launcher(artifact)
