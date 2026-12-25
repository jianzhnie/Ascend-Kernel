"""Run the native collective pairs in a single torchrun group."""

import os
from collections.abc import Iterator
from functools import partial
from importlib.util import find_spec

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as distributed

from validation.raw_examples import Examples
from validation.torch_npu import check_pair
from validation.torch_npu_distributed import distributed_pairs

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif("LOCAL_RANK" not in os.environ, reason="requires torchrun"),
]


@pytest.fixture(scope="module")
def device() -> Iterator[torch.device]:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    distributed.init_process_group("hccl")
    try:
        yield torch.device("npu", rank)
    finally:
        distributed.destroy_process_group()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("boundary", [False, True])
def test_native_collectives(
    device: torch.device, dtype: torch.dtype, boundary: bool
) -> None:
    examples = Examples(device=device, dtype=dtype, seed=2026, boundary=boundary)
    names = set()
    for pair in distributed_pairs(examples):
        check_pair(pair)
        names.add(pair.raw.name)
    assert names == {
        "all_gather_gemm",
        "gemm_reduce_scatter",
        "gemm_all_reduce",
        "expert_parallel",
    }


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("boundary", [False, True])
def test_triton_collectives(
    device: torch.device, dtype: torch.dtype, boundary: bool
) -> None:
    pytest.importorskip("triton")
    from validation.triton_ascend import candidates

    examples = Examples(device=device, dtype=dtype, seed=2026, boundary=boundary)
    implementations = candidates(dtype)
    for pair in distributed_pairs(examples):
        _, operation = implementations[pair.raw.name]
        check_pair(pair, triton=partial(operation, *pair.raw.inputs))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("boundary", [False, True])
def test_tilelang_collectives(
    device: torch.device, dtype: torch.dtype, boundary: bool
) -> None:
    if find_spec("tilelang") is None:
        pytest.skip("requires TileLang-Ascend")
    pytest.importorskip("triton")
    from ascendkernel.tilelang.runtime import capture_launches
    from validation.tilelang_ascend import candidates as tilelang_candidates
    from validation.triton_ascend import candidates as triton_candidates

    examples = Examples(device=device, dtype=dtype, seed=2026, boundary=boundary)
    tilelang = tilelang_candidates(dtype)
    triton = triton_candidates(dtype)
    for pair in distributed_pairs(examples):
        name = pair.raw.name
        with capture_launches() as launches:
            check_pair(
                pair,
                triton=partial(triton[name][1], *pair.raw.inputs),
                tilelang=partial(tilelang[name], *pair.raw.inputs),
            )
        assert any(launch.kernel == "cube_product" for launch in launches)
