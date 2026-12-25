"""HCCL collective communication for distributed Ascend training and inference."""

from __future__ import annotations

import os

import torch
import torch.distributed as distributed

from ascendkernel.triton.matmul import gemm


def initialize_process_group(rank: int, world_size: int, local_rank: int) -> None:
    """Initialize an HCCL process group from the environment."""
    if distributed.is_initialized():
        return
    import torch_npu  # noqa: F401 - registers NPU tensors and the HCCL backend

    torch.npu.set_device(local_rank)
    distributed.init_process_group(backend="hccl", rank=rank, world_size=world_size)


def destroy_process_group() -> None:
    """Destroy the current process group if initialized."""
    if distributed.is_initialized():
        distributed.destroy_process_group()


def all_reduce(hidden_states: torch.Tensor) -> torch.Tensor:
    """Sum a tensor across all ranks and return a new tensor."""
    if not distributed.is_initialized():
        raise RuntimeError("process group is not initialized")
    output = hidden_states.clone()
    distributed.all_reduce(output, op=distributed.ReduceOp.SUM)
    return output


def all_gather(hidden_states: torch.Tensor) -> torch.Tensor:
    """Gather equal-shaped tensors and stack them along a new rank dimension."""
    if not distributed.is_initialized():
        raise RuntimeError("process group is not initialized")
    world_size = distributed.get_world_size()
    outputs = [torch.empty_like(hidden_states) for _ in range(world_size)]
    distributed.all_gather(outputs, hidden_states)
    return torch.stack(outputs, dim=0)


def reduce_scatter(hidden_states: torch.Tensor) -> torch.Tensor:
    """Reduce equally sharded inputs and keep the local rank's shard."""
    if not distributed.is_initialized():
        raise RuntimeError("process group is not initialized")
    world_size = distributed.get_world_size()
    if hidden_states.shape[0] % world_size != 0:
        raise ValueError("the leading dimension must be divisible by world size")
    output = torch.empty(
        (hidden_states.shape[0] // world_size, *hidden_states.shape[1:]),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    distributed.reduce_scatter_tensor(output, hidden_states)
    return output


def all_to_all(hidden_states: torch.Tensor) -> torch.Tensor:
    """Exchange equal-sized tensor shards with every rank."""
    if not distributed.is_initialized():
        raise RuntimeError("process group is not initialized")
    world_size = distributed.get_world_size()
    if hidden_states.shape[0] % world_size != 0:
        raise ValueError("the leading dimension must be divisible by world size")
    output = torch.empty_like(hidden_states)
    distributed.all_to_all_single(output, hidden_states)
    return output


@torch.no_grad()
def all_reduce_gemm_overlap(
    left: torch.Tensor, right: torch.Tensor, chunk_count: int = 2
) -> torch.Tensor:
    """Overlap sharded HCCL AllReduce with independent GEMM chunks.

    This forward-only path uses a communication stream and FP32 GEMM accumulation.
    Inputs are not modified, and the output is a newly concatenated tensor.
    """
    if not distributed.is_initialized():
        raise RuntimeError("process group is not initialized")
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError("left and right must be compatible two-dimensional matrices")
    if chunk_count <= 0 or left.shape[0] % chunk_count != 0:
        raise ValueError("chunk_count must be positive and divide the left row count")
    if left.device != right.device or left.dtype != right.dtype:
        raise ValueError("left and right must share dtype and NPU")
    if not left.is_contiguous() or not right.is_contiguous():
        raise ValueError("left and right must be contiguous")
    compute_stream = torch.npu.current_stream()
    communication_stream = torch.npu.Stream()
    input_ready = torch.npu.Event()
    input_ready.record(compute_stream)
    communication_stream.wait_event(input_ready)
    shards = [shard.clone() for shard in left.chunk(chunk_count, dim=0)]
    work_items = []
    outputs = []
    for chunk_index, shard in enumerate(shards):
        with torch.npu.stream(communication_stream):
            work = distributed.all_reduce(
                shard, op=distributed.ReduceOp.SUM, async_op=True
            )
        work_items.append(work)
        if chunk_index > 0:
            work_items[chunk_index - 1].wait()
            outputs.append(gemm(shards[chunk_index - 1], right))
    work_items[-1].wait()
    outputs.append(gemm(shards[-1], right))
    return torch.cat(outputs, dim=0)


class AllReduceGemmOverlapFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        context: torch.autograd.function.FunctionCtx,
        left: torch.Tensor,
        right: torch.Tensor,
        chunk_count: int,
    ) -> torch.Tensor:
        context.save_for_backward(left, right)
        context.chunk_count = chunk_count
        return all_reduce_gemm_overlap(left, right, chunk_count)

    @staticmethod
    def backward(
        context: torch.autograd.function.FunctionCtx, output_gradient: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        left, right = context.saved_tensors
        output_gradient = output_gradient.contiguous()
        input_gradient = gemm(output_gradient, right.t().contiguous())
        weight_gradient = gemm(left.t().contiguous(), output_gradient)
        torch.npu.synchronize()
        distributed.all_reduce(weight_gradient, op=distributed.ReduceOp.SUM)
        return input_gradient, weight_gradient, None


def all_reduce_gemm_overlap_train(
    left: torch.Tensor, right: torch.Tensor, chunk_count: int = 2
) -> torch.Tensor:
    """Overlap sharded AllReduce with GEMM and reduce shared-weight gradients."""
    return AllReduceGemmOverlapFunction.apply(left, right, chunk_count)


def rank_environment() -> tuple[int, int, int]:
    """Read rank, world size, and local rank from standard environment variables."""
    return (
        int(os.environ["RANK"]),
        int(os.environ["WORLD_SIZE"]),
        int(os.environ["LOCAL_RANK"]),
    )
