"""Same-rank HCCL pairs with deterministic global CPU inputs."""

from collections.abc import Iterator
from functools import partial

import torch
import torch.nn.functional as functional

from ascendkernel import torch_npu as native
from ascendkernel.raw_torch import communication
from benchmarks.validation.raw_torch.examples import Examples
from benchmarks.validation.torch_npu import Pair


def distributed_pairs(examples: Examples) -> Iterator[Pair]:
    if examples.dtype == torch.float32:
        raise ValueError("HCCL fused comparisons require FP16 or BF16")
    group = native.HcclGroup.current(examples.device)
    rank, size = group.rank, group.size
    rows = 16 if examples.boundary else 256
    width = 512
    states = examples.sample(size, rows, width)
    weights = examples.sample(size, width, width)
    inputs = (states[rank], weights[rank])
    reduced = (states.double() @ weights.double()).sum(0)
    # MatmulAllReduce has no binary on Ascend910_93 in CANN 9.1.
    composed = torch.npu.get_device_name(examples.device.index).startswith(
        "Ascend910_93"
    )
    for name, api, operation, reference in (
        (
            "gemm_all_reduce",
            "npu_mm_reduce_scatter_base+all_gather_into_tensor"
            if composed
            else "npu_mm_all_reduce_base",
            lambda a, b: communication.all_reduce(a @ b),
            reduced,
        ),
        (
            "all_gather_gemm",
            "npu_all_gather_base_mm",
            lambda a, b: communication.all_gather(a) @ b,
            states.flatten(0, 1).double() @ weights[rank].double(),
        ),
        (
            "gemm_reduce_scatter",
            "npu_mm_reduce_scatter_base",
            lambda a, b: communication.reduce_scatter(a @ b),
            reduced.chunk(size)[rank],
        ),
    ):
        yield Pair(
            examples.case(name, operation, inputs, reference),
            api,
            partial(
                native.collective_gemm,
                group=group,
                operation="gemm_all_reduce_composed"
                if name == "gemm_all_reduce" and composed
                else name,
            ),
        )
    tokens = 1 if examples.boundary else 32
    hidden = 1024
    states = examples.sample(size, tokens, hidden)[rank]
    ids = (
        torch.rand((size, tokens, size), generator=examples.generator)
        .argsort(-1)[rank, :, :2]
        .contiguous()
    )
    weights = (
        examples.sample(size, tokens, 2)[rank].float().softmax(-1).to(examples.dtype)
    )
    up = examples.sample(size, hidden, 256) / 8
    down = examples.sample(size, 128, hidden) / 4
    values, gates = (states.double() @ up.double()).chunk(2, -1)
    outputs = (values * functional.silu(gates) @ down.double()).transpose(0, 1)
    selected = outputs[torch.arange(tokens)[:, None], ids]
    reference = (selected * weights.double().unsqueeze(-1)).sum(1)
    raw = examples.case(
        "expert_parallel",
        communication.distributed_moe,
        (states, ids, weights, up[rank], down[rank]),
        reference,
    )
    yield Pair(
        raw,
        "npu_moe_distribute_dispatch_v2+npu_moe_distribute_combine_v2",
        lambda a, b, c, u, d: native.expert_parallel(a, b, c, group, (u, d)),
    )
