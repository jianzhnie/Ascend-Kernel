"""Run the native collective pairs in a single torchrun group."""

import os
import shutil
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


@pytest.mark.skipif(not shutil.which("bisheng"), reason="requires CANN compiler")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("boundary", [False, True])
def test_ascendc_collectives(device, dtype, boundary):
    from ascendkernel.ascendc.runtime import capture_launches
    from validation.ascendc import candidates

    examples = Examples(device=device, dtype=dtype, seed=2026, boundary=boundary)
    operations = candidates(dtype)
    for pair in distributed_pairs(examples):
        with capture_launches() as launches:
            check_pair(
                pair, ascendc=partial(operations[pair.raw.name], *pair.raw.inputs)
            )
        assert any(entry.kernel == "cube_product" for entry in launches)


@pytest.mark.skipif(not shutil.which("bisheng"), reason="requires CANN compiler")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "name",
    ["all_gather_gemm", "gemm_all_reduce", "gemm_reduce_scatter", "expert_parallel"],
)
def test_ascendc_global_gradients(device, dtype, name):
    """Rank-local gradients must include contributions from remote output losses."""
    from validation.ascendc import candidates

    rank, world = distributed.get_rank(), distributed.get_world_size()
    generator = torch.Generator().manual_seed(55)
    tokens = world * 8

    def sample(*shape):
        return (
            (torch.randn(world, *shape, generator=generator) * 0.25)
            .to(dtype)
            .double()
            .requires_grad_()
        )

    states = sample(tokens, 33)
    inputs = [states]
    if name == "expert_parallel":
        gate, up, down = sample(tokens, world), sample(33, 32), sample(16, 33)
        inputs.extend([gate, up, down])
        combined = []
        for expert in range(world):
            value, activation = (states @ up[expert]).chunk(2, -1)
            combined.append(
                (value * torch.nn.functional.silu(activation) @ down[expert])
                * gate[..., expert, None]
            )
        reference = torch.stack(combined).sum(0)
    else:
        weight = sample(33, 17)
        inputs.append(weight)
        if name == "all_gather_gemm":
            reference = states.flatten(0, 1) @ weight
        else:
            total = (states @ weight).sum(0)
            reference = (
                total.expand(world, -1, -1)
                if name == "gemm_all_reduce"
                else total.reshape(world, -1, 17)
            )
    upstream = torch.randn(reference.shape, generator=generator, dtype=dtype)
    targets = torch.autograd.grad(reference, inputs, upstream.double())
    local = [x[rank].detach().to(device, dtype).requires_grad_() for x in inputs]
    args = list(local)
    if name == "expert_parallel":
        args.insert(1, torch.arange(world, device=device).repeat(tokens, 1))
    actual = candidates(dtype)[name](*args)
    gradients = torch.autograd.grad(actual, local, upstream[rank].to(device))
    torch.npu.synchronize(device)
    for result, target in zip(gradients, targets, strict=True):
        expected = target[rank]
        error = (result.cpu().double() - expected).norm() / expected.norm()
        # One input-dtype rounding at the projection and another at the collective.
        assert error < 2 * torch.finfo(dtype).eps
