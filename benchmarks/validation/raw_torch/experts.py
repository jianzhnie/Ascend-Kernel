"""Reference routing with explicit token and expert indexing."""

from collections.abc import Iterator
from functools import partial

import torch
import torch.nn.functional as functional

from ascendkernel.raw_torch import experts, fusions, quantization, training
from benchmarks.validation.raw_torch import BaselineCase
from benchmarks.validation.raw_torch.examples import Examples
from benchmarks.validation.raw_torch.quantization import row_codes


def expert_cases(examples: Examples) -> Iterator[BaselineCase]:
    make, sample = examples.case, examples.sample
    rows, width = (7, 9) if examples.boundary else (64, 32)
    states = sample(rows, width)
    router = sample(width, 8)
    projected = states.double() @ router.double()
    probabilities, selected = projected.softmax(-1).sort(
        dim=1, descending=True, stable=True
    )
    yield make(
        "router",
        partial(fusions.router, topk=2),
        (states, router),
        (probabilities[:, :2].float(), selected[:, :2]),
    )
    scores = sample(rows, 8)
    bias = sample(8)
    ranking = scores.double().sigmoid() + bias.double()
    winners = (
        ranking.reshape(rows, 4, 2)
        .sum(2)
        .argsort(dim=1, descending=True, stable=True)[:, :2]
    )
    eligible = (winners[:, :, None] * 2 + torch.arange(2)).flatten(1).sort().values
    order = ranking.gather(1, eligible).argsort(dim=1, descending=True, stable=True)
    grouped = eligible.gather(1, order[:, :2])
    raw = scores.double().sigmoid().gather(1, grouped)
    yield make(
        "grouped_topk",
        lambda x, b: experts.grouped_topk(
            x, 2, 4, 2, bias=b, sigmoid=True, group_score_count=2
        ),
        (scores, bias),
        (raw / raw.sum(1, keepdim=True), grouped),
    )
    indices = (
        scores.double()
        .argsort(dim=-1, descending=True, stable=True)[:, :2]
        .contiguous()
    )
    weights = scores.double().gather(1, indices).softmax(-1)
    yield make(
        "topk_normalize",
        partial(training.moe_topk_route, topk=2, normalize=True),
        (scores,),
        (weights, indices),
    )
    weights = weights.to(states.dtype)
    counts = indices.flatten().bincount(minlength=8)
    boundaries = torch.tensor([int(counts[:i].sum()) for i in range(9)])
    yield make(
        "expert_load",
        partial(experts.expert_load, experts=8),
        (indices,),
        (counts, boundaries),
    )
    auxiliary = scores.double().softmax(-1).sum(0) @ counts.double()
    yield make(
        "balance_loss",
        experts.balance_loss,
        (scores, indices),
        (auxiliary * 8 / (rows * indices.numel())).float(),
    )
    reference = bias.double() + 0.01 * torch.sign(indices.numel() / 8 - counts.double())
    yield make(
        "balance_bias",
        partial(experts.balance_bias, step=0.01),
        (bias, counts),
        reference,
    )
    order = torch.cat([torch.where(indices.flatten() == i)[0] for i in range(8)])
    packed = states[order // 2]
    yield make(
        "permute_tokens", experts.permute_tokens, (states, indices), (packed, order)
    )
    yield make(
        "topk_permute",
        lambda a, b: experts.permute_tokens(a, training.moe_topk_route(b, 2)[1]),
        (states, scores),
        (packed, order),
    )
    yield make(
        "permute_quant",
        lambda a, b: quantization.quantize(experts.permute_tokens(a, b)[0]),
        (states, indices),
        row_codes(packed),
    )
    outputs = sample(rows * 2, width)
    unpacked = outputs.double()[order.argsort()].reshape(rows, 2, width)
    yield make(
        "unpermute_reduce",
        experts.combine_tokens,
        (outputs, order, weights),
        torch.einsum("tk,tkd->td", weights.double(), unpacked),
    )
    up = sample(8, width, 2 * width)
    down = sample(8, width, width)
    route_inputs = states.double()[:, None, :].expand(-1, 2, -1)
    transformed = torch.einsum("tkd,tkdf->tkf", route_inputs, up.double()[indices])
    value, gate = transformed.chunk(2, -1)
    activated = value * functional.silu(gate)
    reduced = torch.einsum("tkf,tkfd->tkd", activated, down.double()[indices])
    combined = (reduced * weights.double().unsqueeze(-1)).sum(1)
    yield make(
        "moe_ffn", experts.expert_ffn, (states, indices, weights, up, down), combined
    )

    yield make(
        "grouped_gemm_swiglu",
        fusions.grouped_gemm_swiglu,
        (states, up, indices),
        activated.flatten(0, 1)[order].float(),
    )

    yield make(
        "grouped_gemm_combine",
        fusions.grouped_gemm_combine,
        (activated.flatten(0, 1)[order].float(), down, indices, order, weights),
        combined.float(),
    )
    # Binary grid inputs keep the second quantizer away from device-dependent GEMM ties.
    quant_states = (states.float() * 128).round().clamp(-127, 127) / 128
    quant_states[:, 0] = 127 / 128
    quant_states = quant_states.to(states.dtype)
    quant_up = (up * 16).round() / 16
    codes, scales = row_codes(quant_states)
    quantized_inputs = (codes.double() * scales.double())[:, None, :].expand(-1, 2, -1)
    value, gate = torch.einsum(
        "tkd,tkdf->tkf", quantized_inputs, quant_up.double()[indices]
    ).chunk(2, -1)
    codes, scales = row_codes(value * functional.silu(gate))
    contributions = torch.einsum(
        "tkf,tkfd->tkd", codes.double() * scales.double(), down.double()[indices]
    )
    yield make(
        "quantized_expert_ffn",
        partial(experts.expert_ffn, quantized=True),
        (quant_states, indices, weights, quant_up, down),
        (contributions * weights.double().unsqueeze(-1)).sum(1),
    )
