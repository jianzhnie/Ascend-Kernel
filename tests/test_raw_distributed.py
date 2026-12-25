"""Single-process-group differential tests for the raw HCCL baselines."""

import os
from collections.abc import Iterator

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as distributed
import torch.nn.functional as functional

from ascendkernel.raw_torch import communication
from validation.raw_distributed import distributed_cases
from validation.raw_examples import Examples
from validation.raw_torch import check_outputs

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif("RANK" not in os.environ, reason="requires torchrun"),
]


@pytest.fixture(scope="module")
def device() -> Iterator[torch.device]:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    distributed.init_process_group("hccl")
    try:
        yield torch.device("npu", local_rank)
    finally:
        distributed.destroy_process_group()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("boundary", [True, False])
def test_distributed_cases(
    device: torch.device, dtype: torch.dtype, boundary: bool
) -> None:
    examples = Examples(device=device, dtype=dtype, seed=2026, boundary=boundary)
    for case in distributed_cases(examples):
        originals = [value.clone() for value in case.inputs]
        check_outputs(case)
        for previous, value in zip(originals, case.inputs, strict=True):
            torch.testing.assert_close(previous.cpu(), value.cpu(), rtol=0, atol=0)


def test_local_vocab_gradient(device: torch.device) -> None:
    rank, size = distributed.get_rank(), distributed.get_world_size()
    generator = torch.Generator().manual_seed(92)
    labels = torch.tensor([0, 5, size * 5 - 1, -100])
    logits = torch.randn(4, size * 5, generator=generator)
    local = logits.chunk(size, 1)[rank].contiguous().to(device).requires_grad_()
    actual = torch.autograd.grad(
        communication.distributed_ce(local, labels.to(device)), local
    )[0]
    expected = logits.double().requires_grad_()
    reference = torch.autograd.grad(
        functional.cross_entropy(expected, labels), expected
    )[0]
    torch.npu.synchronize(device)
    torch.testing.assert_close(actual.cpu(), reference.chunk(size, 1)[rank].float())


def test_moe_gradients(device: torch.device) -> None:
    rank, size = distributed.get_rank(), distributed.get_world_size()
    generator = torch.Generator().manual_seed(76)
    states = torch.randn(size, 3, 5, generator=generator) * 0.2
    up = torch.randn(size, 5, 8, generator=generator) * 0.2
    down = torch.randn(size, 4, 5, generator=generator) * 0.2
    ids = torch.arange(size).expand(3, -1).contiguous()
    weights = torch.rand(size, 3, size, generator=generator)
    inputs = tuple(
        t[rank].to(device).requires_grad_() for t in (states, weights, up, down)
    )
    output = communication.distributed_moe(inputs[0], ids.to(device), *inputs[1:])
    actual = torch.autograd.grad(output.sum(), inputs)
    reference = tuple(t.double().requires_grad_() for t in (states, weights, up, down))
    x, w, projection, output_projection = reference
    value, gate = torch.einsum("rtd,edf->rtef", x, projection).chunk(2, -1)
    result = torch.einsum(
        "rtef,efd,rte->rtd", value * functional.silu(gate), output_projection, w
    )
    gradients = torch.autograd.grad(result.sum(), reference)
    torch.npu.synchronize(device)
    for gradient, expected in zip(actual, gradients, strict=True):
        torch.testing.assert_close(gradient.cpu(), expected[rank].float())
