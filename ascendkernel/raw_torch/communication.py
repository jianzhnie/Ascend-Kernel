"""Eager operations on the initialized default torch.distributed process group."""

import torch
import torch.distributed as distributed
import torch.distributed.nn.functional as collective

from ascendkernel.raw_torch.objectives import masked_mean
from ascendkernel.raw_torch.quantization import quantize
from ascendkernel.raw_torch.sparse import merge_attention
from ascendkernel.raw_torch.vector import swiglu


def all_reduce(values: torch.Tensor) -> torch.Tensor:
    """Return a sum without modifying the caller's buffer."""
    output = values.contiguous().clone()
    distributed.all_reduce(output)
    return output


def all_gather(values: torch.Tensor) -> torch.Tensor:
    """Concatenate equal-sized rank tensors along the first dimension."""
    outputs = [
        torch.empty_like(values.contiguous())
        for _ in range(distributed.get_world_size())
    ]
    distributed.all_gather(outputs, values.contiguous())
    return torch.cat(outputs)


def reduce_scatter(values: torch.Tensor) -> torch.Tensor:
    """Sum and shard a tensor with equal first-dimension splits."""
    size = distributed.get_world_size()
    if values.size(0) % size:
        raise ValueError("leading axis must divide evenly across ranks")
    output = values.new_empty((values.size(0) // size, *values.shape[1:]))
    distributed.reduce_scatter_tensor(output, values.contiguous())
    return output


def exchange(values: torch.Tensor) -> torch.Tensor:
    """All-to-all with equal leading splits, including the autograd reverse path."""
    if values.size(0) % distributed.get_world_size():
        raise ValueError("leading axis must divide evenly across ranks")
    inputs = values.contiguous()
    output = torch.empty_like(inputs)
    if inputs.requires_grad:
        return collective.all_to_all_single(output, inputs)
    distributed.all_to_all_single(output, inputs)
    return output


def ring_shift(values: torch.Tensor) -> torch.Tensor:
    """Send to the next rank and receive the preceding rank's tensor."""
    size = distributed.get_world_size()
    rank = distributed.get_rank()
    if size == 1:
        return values.clone()
    inputs = values.contiguous()
    result = torch.empty_like(inputs)
    requests = [
        distributed.P2POp(distributed.isend, inputs, (rank + 1) % size),
        distributed.P2POp(distributed.irecv, result, (rank - 1) % size),
    ]
    for request in distributed.batch_isend_irecv(requests):
        request.wait()
    return result


def ring_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    """Rotate equal-sized KV shards, then merge in ring arrival order."""
    if key.shape != value.shape:
        raise ValueError("ring requires equal K and V shapes")
    pair = torch.stack((key, value))
    keys, values = [key], [value]
    for _ in range(distributed.get_world_size() - 1):
        pair = ring_shift(pair)
        keys.append(pair[0])
        values.append(pair[1])
    return merge_attention(query, tuple(keys), tuple(values))


def distributed_embedding(table: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Sum masked lookups on equal row shards for identical global token IDs."""
    local = indices - distributed.get_rank() * table.size(0)
    safe = local.clamp(0, table.size(0) - 1)
    selected = table[safe].masked_fill((local != safe).unsqueeze(-1), 0.0)
    return all_reduce(selected)


def distributed_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Replicated mean CE, with local gradients for equal disjoint vocabulary shards."""
    if logits.shape[:-1] != labels.shape or labels.dtype != torch.int64:
        raise ValueError("labels must be int64 and match the leading axes")
    maximum = logits.detach().float().amax(-1)
    distributed.all_reduce(maximum, op=distributed.ReduceOp.MAX)
    shifted = logits.float() - maximum.unsqueeze(-1)
    local = labels - distributed.get_rank() * logits.size(-1)
    positions = local.clamp(0, logits.size(-1) - 1)
    selected = (
        shifted.gather(-1, positions.unsqueeze(-1))
        .squeeze(-1)
        .masked_fill(local != positions, 0.0)
    )
    partials = torch.stack((shifted.exp().sum(-1), selected))
    # Only the local summand depends on this rank's vocabulary parameters.
    totals = all_reduce(partials.detach()) + (partials - partials.detach())
    return masked_mean(totals[0].log() - totals[1], labels != -100)


def distributed_moe(
    states: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    """Padded all-to-all dispatch and return with one SwiGLU expert per rank."""
    count = distributed.get_world_size()
    if (
        states.ndim != 2
        or indices.shape != weights.shape
        or indices.size(0) != states.size(0)
        or indices.dtype != torch.int64
        or up.shape != (states.size(1), 2 * down.size(0))
        or down.size(1) != states.size(1)
    ):
        raise ValueError("incompatible local expert or route dimensions")
    coefficients = states.new_zeros(
        (states.size(0), count), dtype=torch.float32
    ).scatter_add(1, indices, weights.float())
    owners = torch.arange(count, device=states.device)
    assigned = (indices[..., None] == owners).any(1).T
    dispatched = exchange(states.unsqueeze(0) * assigned.unsqueeze(-1).to(states.dtype))
    projected = swiglu(dispatched.float() @ up.float()) @ down.float()
    combined = exchange(projected) * coefficients.T.unsqueeze(-1)
    return combined.sum(0).to(states.dtype)


def broadcast(values: torch.Tensor) -> torch.Tensor:
    output = values.clone()
    distributed.broadcast(output, src=0)
    return output


def reduce(values: torch.Tensor) -> tuple[torch.Tensor, ...]:
    output = values.clone()
    distributed.reduce(output, dst=0)
    return (output,) if distributed.get_rank() == 0 else ()


def barrier(values: torch.Tensor) -> tuple[()]:
    distributed.barrier(
        device_ids=[values.device.index] if values.device.type == "npu" else None
    )
    return ()


def quant_dispatch(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    codes, scales = quantize(values)
    return exchange(codes), exchange(scales)
