"""HCCL fused matrix and expert communication on the default process group."""

from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as distributed

from ascendkernel.torch_npu.runtime import HALF, backend, require_indices
from ascendkernel.torch_npu.vector import swiglu


@dataclass(frozen=True)
class HcclGroup:
    name: str
    rank: int
    size: int

    @classmethod
    def current(cls, device: torch.device) -> "HcclGroup":
        if (
            device.type != "npu"
            or not distributed.is_initialized()
            or distributed.get_backend() != "hccl"
        ):
            raise RuntimeError("initialize the default HCCL group on an NPU first")
        rank = distributed.get_rank()
        group = distributed.distributed_c10d._get_default_group()
        name = group._get_backend(device).get_hccl_comm_name(rank)
        return cls(name, rank, distributed.get_world_size())


def collective_gemm(
    states: torch.Tensor,
    weight: torch.Tensor,
    group: HcclGroup,
    operation: Literal[
        "gemm_all_reduce_composed",
        "gemm_all_reduce",
        "all_gather_gemm",
        "gemm_reduce_scatter",
    ],
) -> torch.Tensor:
    """Fuse [M,K] @ [K,N] with an equal-size rank collective."""
    if (
        group.size not in (2, 4, 8)
        or states.ndim != 2
        or weight.ndim != 2
        or states.size(1) != weight.size(0)
        or states.size(1) < 256
    ):
        raise ValueError(
            "expected 2, 4 or 8 ranks and compatible matrices with K >= 256"
        )
    extension = backend(states, weight, dtypes=HALF)
    if operation == "gemm_all_reduce":
        return extension.npu_mm_all_reduce_base(states, weight, group.name)
    if operation == "all_gather_gemm":
        return extension.npu_all_gather_base_mm(
            states, weight, group.name, group.size, gather_output=False
        )[0]
    if (
        operation in ("gemm_reduce_scatter", "gemm_all_reduce_composed")
        and states.size(0) % group.size == 0
    ):
        shard = extension.npu_mm_reduce_scatter_base(
            states, weight, group.name, group.size
        )
        if operation == "gemm_reduce_scatter":
            return shard
        output = shard.new_empty((states.size(0), weight.size(1)))
        distributed.all_gather_into_tensor(output, shard)
        return output
    raise ValueError("unsupported operation or nondivisible reduce-scatter rows")


def expert_parallel(
    states: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    group: HcclGroup,
    projections: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Dispatch to one expert per rank, transform rows and combine by route weights."""
    require_indices(states, indices)
    if (
        states.ndim != 2
        or not 1024 <= states.size(1) <= 8192
        or not 1 <= states.size(0) <= 512
        or indices.ndim != 2
        or weights.shape != indices.shape
        or states.size(0) != indices.size(0)
        or not 1 <= indices.size(1) <= group.size
    ):
        raise ValueError("invalid EP routes or unsupported token dimensions")
    extension = backend(states, weights, dtypes=HALF)
    up, down = projections
    if (
        down.ndim != 2
        or up.shape != (states.size(1), 2 * down.size(0))
        or down.size(1) != states.size(1)
    ):
        raise ValueError("invalid expert projection widths")
    backend(states, up, down, dtypes=HALF)
    ids = indices.int().contiguous()
    expanded, _, assist, _, counts, _, _ = extension.npu_moe_distribute_dispatch_v2(
        states, ids, group.name, group.size, group.rank, group.size
    )
    packed = extension.npu_linear(expanded, up.T)
    activated = swiglu(packed)
    transformed = extension.npu_linear(activated, down.T)
    return extension.npu_moe_distribute_combine_v2(
        transformed,
        ids,
        assist,
        counts,
        weights.float(),
        group.name,
        group.size,
        group.rank,
        group.size,
    )
