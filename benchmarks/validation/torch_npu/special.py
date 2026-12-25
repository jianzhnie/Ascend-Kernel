"""Native shape profiles and independent oracles for the same rounded operands."""

from collections.abc import Iterator
from functools import partial

import torch
import torch.nn.functional as functional

from ascendkernel import raw_torch as raw
from benchmarks.validation.raw_torch import BaselineCase
from benchmarks.validation.raw_torch.attention import sdpa
from benchmarks.validation.raw_torch.examples import Examples
from benchmarks.validation.raw_torch.quantization import row_codes


def special_cases(examples: Examples) -> Iterator[BaselineCase]:
    examples.generator.manual_seed(examples.seed)
    make, sample = examples.case, examples.sample
    rows = 1 if examples.boundary else 64
    logits = sample(rows, 4, 4)
    mixing = logits.double().exp()
    for _ in range(10):
        mixing /= mixing.sum(-1, keepdim=True)
        mixing /= mixing.sum(-2, keepdim=True)
    yield make("sinkhorn", raw.sinkhorn, (logits,), mixing.float())
    scores = (
        torch.rand((rows, 256), generator=examples.generator)
        .argsort(-1)
        .to(examples.dtype)
        / 32
    )
    probabilities, ids = scores.double().topk(8)
    probabilities = probabilities.softmax(-1)
    probabilities[probabilities.cumsum(-1) - probabilities >= 0.8] = 0
    expected = torch.zeros_like(scores, dtype=torch.float32).scatter_(
        1, ids, (probabilities / probabilities.sum(-1, keepdim=True)).float()
    )
    yield make(
        "topk_topp",
        partial(raw.sampling_probabilities, topk=8, topp=0.8),
        (scores,),
        expected,
    )
    right = torch.randint(
        -127, 128, (128, 256), dtype=torch.int8, generator=examples.generator
    )
    scales = torch.randint(1, 5, (128, 1), generator=examples.generator).float() / 128
    if examples.dtype == torch.float32:
        return
    left = torch.randint(
        -127, 128, (rows, 256), dtype=torch.int8, generator=examples.generator
    )
    left_scale = (
        torch.randint(1, 5, (rows, 1), generator=examples.generator).float() / 64
    )
    expected = (left.double() @ right.double().T) * left_scale * scales.T
    yield make(
        "w8a8",
        lambda a, b, c, d: raw.scaled_gemm(a, b, c, d).to(examples.dtype),
        (left, right, left_scale, scales),
        expected,
    )
    states = sample(rows, 256)
    for bits in (8, 4):
        codes = right if bits == 8 else right.clamp(-8, 7)
        packed = raw.pack_int4(codes) if bits == 4 else codes
        yield make(
            f"w{bits}a16",
            lambda a, b, c: raw.weight_only_gemm(a, b, c).to(a.dtype),
            (states, packed, scales),
            states.double() @ (codes.double() * scales).T,
        )
    states[0, :] = 0
    states[1:, 0] = 1
    states.clamp_(-1, 1)
    yield make("dynamic_quant", raw.quantize, (states,), row_codes(states))
    values = sample(rows, 256).mul(8).round().clamp(-4, 4)
    residual = sample(rows, 256).mul(4).round().clamp(-2, 2)
    weight = sample(256).abs().mul(4).round().clamp(1, 2)
    values[:, 0], residual[:, 0], weight[0] = 11, 2, 1
    total = values.double() + residual.double()
    normalized = functional.rms_norm(total, (256,), weight.double(), 1e-6)
    yield make(
        "add_rms_norm_quant",
        lambda a, b, w: (
            *raw.quantize(raw.rms_norm(a.float() + b.float(), w.float())),
            a + b,
        ),
        (values, residual, weight),
        (*row_codes(normalized), total),
    )
    packed = torch.cat((values, residual), -1)
    yield make(
        "swiglu_quant",
        lambda x: raw.quantize(raw.swiglu(x.float())),
        (packed,),
        row_codes(values.double() * functional.silu(residual.double())),
    )
    yield make(
        "rms_norm_quant",
        lambda a, w: raw.quantize(raw.rms_norm(a.float(), w.float())),
        (values, weight),
        row_codes(functional.rms_norm(values.double(), (256,), weight.double(), 1e-6)),
    )
    codes, scale = row_codes(states)
    yield make("quant_transpose", raw.quant_transpose, (states,), (codes.T, scale.T))
    table = torch.tensor([[2, 0], [1, 3]])
    lengths = torch.tensor([1, 129] if examples.boundary else [255, 167])
    keys, values = sample(4, 128, 1, 64), sample(4, 128, 1, 64)
    query = sample(2, 1, 4, 64)
    expected = torch.cat(
        [
            sdpa(
                query[i : i + 1],
                keys[table[i]].flatten(0, 1)[None, :n],
                values[table[i]].flatten(0, 1)[None, :n],
            )
            for i, n in enumerate(lengths.tolist())
        ]
    )
    yield make(
        "paged_decode",
        raw.paged_attention,
        (query, keys, values, table, lengths),
        expected,
    )
    length = 1 if examples.boundary else 4
    query = sample(1, length, 16, 128).abs()
    order = torch.randperm(128, generator=examples.generator)
    key = (order + 1).to(examples.dtype)[None, :, None].expand(
        1, 128, 128
    ).contiguous() / 128
    weights = sample(1, length, 16).abs()
    yield make(
        "lightning_indexer",
        lambda a, b, c: raw.lightning_indexer(a, b, c, 64)[1],
        (query, key, weights),
        order.topk(64).indices.expand(1, length, 64),
    )
    query = sample(1, length, 16, 512)
    key = sample(1, 256, 1, 512)
    selected = (
        torch.rand((1, length, 256), generator=examples.generator)
        .argsort(-1)[:, :, :128]
        .contiguous()
    )
    mask = torch.zeros((1, length, 256), dtype=torch.bool).scatter_(2, selected, True)
    yield make(
        "sparse_attention",
        raw.sparse_attention,
        (query, key, key, selected),
        sdpa(query, key, key, mask[:, None]),
    )
    if examples.dtype == torch.bfloat16:
        yield mla_case(examples, length)


def raw_mla_prolog(
    states: torch.Tensor,
    down_query: torch.Tensor,
    up_query: torch.Tensor,
    up_key: torch.Tensor,
    down_key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    sine: torch.Tensor,
    cosine: torch.Tensor,
    slots: torch.Tensor,
    latent: torch.Tensor,
    rotary: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Eager projections, adjacent-pair to half-split RoPE and cache writes."""
    compressed = raw.rms_norm(states @ down_query, query_weight, 1e-5)
    plain, rotated = (
        (compressed @ up_query).unflatten(-1, (-1, 192)).split((128, 64), -1)
    )
    queries = torch.einsum("bshd,hdf->bshf", plain, up_key)
    values, positions = (states @ down_key).unsqueeze(2).split((512, 64), -1)
    values = raw.rms_norm(values, key_weight, 1e-5)
    rotated = rotated.unflatten(-1, (32, 2)).transpose(-1, -2).flatten(-2)
    positions = positions.unflatten(-1, (32, 2)).transpose(-1, -2).flatten(-2)
    query_rope, key_rope = raw.qk_rope(rotated, positions, cosine[0], sine[0])
    return (
        queries,
        query_rope,
        raw.cache_write(latent, slots, values),
        raw.cache_write(rotary, slots, key_rope),
    )


def mla_case(examples: Examples, length: int) -> BaselineCase:
    sample = examples.sample
    states = sample(1, length, 7168)
    down_query = sample(7168, 1536) / 16
    up_query = sample(1536, 8 * 192) / 8
    up_key = sample(8, 128, 512) / 4
    down_key = sample(7168, 576) / 16
    qw, kw = sample(1536), sample(512)
    angles = sample(1, length, 32).float().repeat(1, 1, 2)
    sine, cosine = angles.sin().bfloat16(), angles.cos().bfloat16()
    slots = torch.arange(3, 3 + length)[None, :]
    latent = sample(1, 128, 1, 512)
    rotary = sample(1, 128, 1, 64)
    projected = (states.double() @ down_query.double()).bfloat16().double()
    normalized = (
        functional.rms_norm(projected, (1536,), qw.double(), 1e-5).bfloat16().double()
    )
    projected = (
        (normalized @ up_query.double()).bfloat16().double().view(1, length, 8, 192)
    )
    queries = torch.stack(
        [projected[:, :, i, :128] @ w.double() for i, w in enumerate(up_key)], 2
    )
    values, positions = (
        (states.double() @ down_key.double())
        .bfloat16()
        .double()
        .unsqueeze(2)
        .split((512, 64), -1)
    )
    normalized = functional.rms_norm(values, (512,), kw.double(), 1e-5)

    def rotate(x: torch.Tensor) -> torch.Tensor:
        first, second = x[..., ::2], x[..., 1::2]
        x = torch.cat((first, second), -1)
        return x * cosine.double().unsqueeze(2) + torch.cat(
            (-second, first), -1
        ) * sine.double().unsqueeze(2)

    expected_latent = latent.double()
    expected_rotary = rotary.double()
    expected_latent[:, 3 : 3 + length] = normalized
    expected_rotary[:, 3 : 3 + length] = rotate(positions)
    return examples.case(
        "mla_prolog",
        raw_mla_prolog,
        (
            states,
            down_query,
            up_query,
            up_key,
            down_key,
            qw,
            kw,
            sine,
            cosine,
            slots,
            latent,
            rotary,
        ),
        (queries, rotate(projected[..., 128:]), expected_latent, expected_rotary),
    )
