"""Equal-sized torchrun workloads verified against a replicated CPU model."""

from collections.abc import Iterator

import torch
import torch.distributed as distributed
import torch.nn.functional as functional

from ascendkernel.raw_torch import communication
from benchmarks.validation.raw_torch import BaselineCase
from benchmarks.validation.raw_torch.attention import sdpa
from benchmarks.validation.raw_torch.examples import Examples
from benchmarks.validation.raw_torch.quantization import row_codes


def distributed_cases(examples: Examples) -> Iterator[BaselineCase]:
    make, sample = examples.case, examples.sample
    rank, size = distributed.get_rank(), distributed.get_world_size()
    if size < 2:
        raise ValueError("distributed verification needs at least two ranks")
    rows, width = (5, 11) if examples.boundary else (32, 64)
    states = sample(size, size * rows, width)
    local = states[rank]
    summed = states.double().sum(0)
    exchanged = states.reshape(size, size, rows, width)[:, rank].flatten(0, 1)
    yield make("all_reduce", communication.all_reduce, (local,), summed)
    yield make("all_gather", communication.all_gather, (local,), states.flatten(0, 1))
    yield make(
        "reduce_scatter",
        communication.reduce_scatter,
        (local,),
        summed.chunk(size)[rank],
    )
    yield make("all_to_all", communication.exchange, (local,), exchanged)
    yield make("broadcast", communication.broadcast, (local,), states[0])
    yield make("reduce", communication.reduce, (local,), (summed,) if rank == 0 else ())
    yield make("barrier", communication.barrier, (local,), ())
    yield make(
        "send_recv", communication.ring_shift, (local,), states[(rank - 1) % size]
    )
    codes, scales = row_codes(exchanged)
    yield make(
        "quant_dispatch", communication.quant_dispatch, (local,), (codes, scales)
    )
    matrix = sample(width, width)
    weights = sample(size, width, width)
    yield make(
        "all_gather_gemm",
        lambda x, w: communication.all_gather(x).float() @ w.float(),
        (local, matrix),
        (states.flatten(0, 1).double() @ matrix.double()).float(),
    )
    products = states.double() @ matrix.double()
    yield make(
        "gemm_all_reduce",
        lambda x, w: communication.all_reduce(x.float() @ w.float()),
        (local, matrix),
        products.sum(0).float(),
    )
    yield make(
        "gemm_reduce_scatter",
        lambda x, w: communication.reduce_scatter(x.float() @ w.float()),
        (local, matrix),
        products.sum(0).chunk(size)[rank].float(),
    )
    yield make(
        "gradient_gemm_reduce",
        lambda x, y: communication.all_reduce(x.float().T @ y.float()),
        (local, states[(rank + 1) % size]),
        torch.einsum(
            "rtk,rtn->kn", states.double(), states.double().roll(-1, 0)
        ).float(),
        direction="backward",
    )

    def dispatch_project(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        dispatched = communication.exchange(x)
        return torch.bmm(dispatched.reshape(size, rows, width).float(), w.float())

    yield make(
        "all_to_all_grouped_gemm",
        dispatch_project,
        (local, weights),
        torch.einsum(
            "rtd,rdh->rth",
            exchanged.reshape(size, rows, width).double(),
            weights.double(),
        ).float(),
    )
    table = sample(size, rows, width)
    tokens = torch.arange(size * rows).flip(0)
    yield make(
        "distributed_embedding",
        communication.distributed_embedding,
        (table[rank], tokens),
        table.flatten(0, 1)[tokens],
    )
    logits = sample(rows, size * width)
    labels = torch.randint(size * width, (rows,), generator=examples.generator)
    labels[0] = -100
    yield make(
        "distributed_ce",
        communication.distributed_ce,
        (logits.chunk(size, 1)[rank].contiguous(), labels),
        functional.cross_entropy(logits.double(), labels).float(),
    )
    q, k, v = (sample(size, 1, rows, 2, width) for _ in range(3))
    reference = sdpa(q[rank], torch.cat(k.unbind(), 1), torch.cat(v.unbind(), 1))
    yield make(
        "ring_attention",
        communication.ring_attention,
        (q[rank], k[rank], v[rank]),
        reference,
    )
    up = sample(size, width, width * 2)
    down = sample(size, width, width)
    scores = sample(size, size * rows, size)
    indices = (
        scores[rank]
        .double()
        .argsort(dim=1, descending=True, stable=True)[:, :2]
        .contiguous()
    )
    coefficients = scores[rank].double().gather(1, indices).softmax(-1).to(local.dtype)
    value, gate = torch.einsum("td,edf->tef", local.double(), up.double()).chunk(2, -1)
    results = torch.einsum("tef,efd->ted", value * functional.silu(gate), down.double())
    chosen = results[torch.arange(local.size(0))[:, None], indices]
    expected = (chosen * coefficients.double().unsqueeze(-1)).sum(1)
    yield make(
        "distributed_moe",
        communication.distributed_moe,
        (local, indices, coefficients, up[rank], down[rank]),
        expected,
    )
