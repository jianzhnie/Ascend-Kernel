"""HCCL collective communication for distributed Ascend training and inference."""

from __future__ import annotations

import os

import torch
import torch.distributed as distributed
import torch_npu  # noqa: F401 - registers NPU tensors and the HCCL backend


def initialize_process_group(rank: int, world_size: int, local_rank: int) -> None:
    """Initialize an HCCL process group from the environment."""
    if distributed.is_initialized():
        return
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


def rank_environment() -> tuple[int, int, int]:
    """Read rank, world size, and local rank from standard environment variables."""
    return (
        int(os.environ["RANK"]),
        int(os.environ["WORLD_SIZE"]),
        int(os.environ["LOCAL_RANK"]),
    )
