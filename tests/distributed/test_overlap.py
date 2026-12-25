"""HCCL differential tests for differentiable AllReduce-GEMM overlap."""

import os

import pytest
import torch
import torch.distributed as distributed

from ascendkernel.distributed import (
    all_reduce_gemm_overlap_train,
    destroy_process_group,
    initialize_process_group,
    rank_environment,
)
from ascendkernel.triton import gemm


def test_rank_environment_without_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RANK", "5")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert rank_environment() == (5, 8, 1)


def gather_tensors(tensor: torch.Tensor) -> list[torch.Tensor]:
    outputs = [torch.empty_like(tensor) for _ in range(distributed.get_world_size())]
    distributed.all_gather(outputs, tensor)
    return outputs


@pytest.mark.npu
@pytest.mark.skipif("RANK" not in os.environ, reason="requires torchrun")
def test_overlap_forward_and_weight_gradient_match_global_reference() -> None:
    rank, world_size, local_rank = rank_environment()
    initialize_process_group(rank, world_size, local_rank)
    device = torch.device("npu", local_rank)
    generator = torch.Generator(device=device).manual_seed(42 + rank)
    left = torch.randn(
        (4, 3), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    right = torch.randn(
        (3, 2), dtype=torch.bfloat16, device=device, generator=generator
    ).requires_grad_()
    output = all_reduce_gemm_overlap_train(left, right, chunk_count=2)
    output_gradient = torch.randn(
        output.shape, dtype=output.dtype, device=device, generator=generator
    )
    input_gradient, weight_gradient = torch.autograd.grad(
        output, (left, right), output_gradient
    )
    gathered_left = gather_tensors(left.detach())
    gathered_right = gather_tensors(right.detach())
    gathered_gradient = gather_tensors(output_gradient)
    expected_output = torch.zeros(output.shape, dtype=torch.float64, device="cpu")
    for source_left in gathered_left:
        expected_output += (
            source_left.cpu().double() @ gathered_right[rank].cpu().double()
        )
    expected_input_gradient = (
        gathered_gradient[rank].cpu().double() @ gathered_right[rank].cpu().double().T
    )
    torch.testing.assert_close(
        output.cpu().double(), expected_output, rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(
        input_gradient.cpu().double(),
        (output_gradient @ right.detach().T).cpu().double(),
        rtol=2e-2,
        atol=2e-2,
    )
    torch.testing.assert_close(
        input_gradient.cpu().double(),
        expected_input_gradient,
        rtol=2e-2,
        atol=2e-2,
    )
    local_weight_gradient = gemm(left.detach().t().contiguous(), output_gradient)
    torch.testing.assert_close(
        local_weight_gradient.cpu().double(),
        (left.detach().t() @ output_gradient).cpu().double(),
        rtol=2e-2,
        atol=2e-2,
    )
    gathered_local_gradients = gather_tensors(local_weight_gradient)
    summed_local_gradient = torch.stack(gathered_local_gradients).sum(dim=0)
    expected_weight_gradient = summed_local_gradient.to("cpu", torch.float64)
    torch.testing.assert_close(
        weight_gradient.to("cpu", torch.float64),
        expected_weight_gradient,
        rtol=2e-2,
        atol=2e-2,
    )
    torch.npu.synchronize()
    destroy_process_group()
