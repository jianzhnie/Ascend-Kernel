"""Direct CPU references for state evolution and conditional memory."""

from collections.abc import Iterator
from functools import partial

import torch
import torch.nn.functional as functional

from ascendkernel.raw_torch import sequence
from benchmarks.validation.raw_torch import BaselineCase
from benchmarks.validation.raw_torch.examples import Examples


def sequence_cases(examples: Examples) -> Iterator[BaselineCase]:
    sample, make = examples.sample, examples.case
    length, width = (5, 7) if examples.boundary else (32, 32)
    q, k, v = (sample(2, length, 2, width) for _ in range(3))
    scores = torch.einsum("bihd,bjhd->bhij", q.double(), k.double()).tril()
    expected = torch.einsum("bhij,bjhd->bihd", scores, v.double())
    yield make(
        "chunk_linear_attention",
        partial(sequence.chunk_linear_attention, chunk_size=4),
        (q, k, v),
        expected,
    )
    scalar = -sample(2, length, 2, 1).abs()
    channel = -sample(*q.shape).abs()
    beta = sample(2, length, 2).sigmoid()
    for name, decay, delta in (
        ("linear_attention", None, False),
        ("gla", scalar, False),
        ("delta_rule", None, True),
        ("gated_delta", scalar, True),
        ("kda", channel, True),
    ):
        memory = torch.zeros(2, 2, width, width, dtype=torch.double)
        outputs = []
        for i in range(length):
            keys = k[:, i].double()
            if decay is not None:
                memory = memory * decay[:, i].double().exp().unsqueeze(-1)
            update = v[:, i].double()
            if delta:
                predicted = torch.einsum("bhd,bhdv->bhv", keys, memory)
                update = beta[:, i, :, None].double() * (update - predicted)
            memory = memory + torch.einsum("bhd,bhv->bhdv", keys, update)
            outputs.append(torch.einsum("bhd,bhdv->bhv", q[:, i].double(), memory))
        reference = (torch.stack(outputs, 1), memory.float())
        if decay is None and not delta:
            yield make(name, sequence.recurrent_attention, (q, k, v), reference)
        elif decay is None:
            yield make(
                name,
                lambda a, b, c, d: sequence.recurrent_attention(a, b, c, beta=d),
                (q, k, v, beta),
                reference,
            )
        elif not delta:
            yield make(
                name,
                lambda a, b, c, d: sequence.recurrent_attention(a, b, c, log_decay=d),
                (q, k, v, decay),
                reference,
            )
        else:
            yield make(
                name,
                lambda a, b, c, d, e: sequence.recurrent_attention(
                    a, b, c, log_decay=d, beta=e
                ),
                (q, k, v, decay, beta),
                reference,
            )
    states = sample(2, length, width)
    steps = sample(*states.shape).abs()
    transition = -sample(width, 4).abs()
    input_factor, output_factor = sample(2, length, 4), sample(2, length, 4)
    elapsed = steps.double().cumsum(1)
    distances = (elapsed[:, :, None] - elapsed[:, None, :]).clamp_min(0)
    decay = (distances.unsqueeze(-1) * transition.double()).exp()
    contributions = (states.double() * steps.double()).unsqueeze(
        -1
    ) * input_factor.double().unsqueeze(-2)
    valid = torch.ones(length, length).tril()
    history = torch.einsum("bijdn,bjdn,ij->bidn", decay, contributions, valid.double())
    output = torch.einsum("bidn,bin->bid", history, output_factor.double())
    yield make(
        "selective_scan",
        sequence.selective_scan,
        (states, steps, transition, input_factor, output_factor),
        (output, history[:, -1].float()),
    )
    filters = sample(width, 3)

    def convolve(tensor: torch.Tensor) -> torch.Tensor:
        return functional.conv1d(
            tensor.transpose(1, 2), filters[:, None].double(), groups=width, padding=2
        )[..., :length].transpose(1, 2)

    yield make(
        "causal_conv",
        sequence.causal_convolution,
        (states, filters),
        (convolve(states.double()), states[:, -2:]),
    )
    tokens = torch.randint(12, (2, length), generator=examples.generator)
    table = sample(37, width)
    windows = functional.pad(tokens, (2, 0)).unfold(1, 3, 1)
    indices = (windows @ torch.tensor([257**2, 257, 1])) % 37
    yield make(
        "ngram_hash",
        partial(sequence.ngram_hash, order=3, buckets=37),
        (tokens,),
        indices,
    )
    yield make(
        "unique_lookup",
        sequence.unique_lookup,
        (table, indices),
        functional.embedding(indices, table),
    )
    projection = sample(width, 2 * width)
    keys, values = (table[indices].double() @ projection.double()).chunk(2, -1)
    similarity = (
        functional.rms_norm(keys, (width,), eps=1e-6)
        * functional.rms_norm(states.double(), (width,), eps=1e-6)
    ).sum(-1, keepdim=True)
    gated = values * torch.sigmoid(similarity / width**0.5)
    yield make(
        "engram",
        sequence.engram,
        (states, tokens, table, projection, filters),
        states.double() + gated + functional.silu(convolve(gated)),
    )
    streams = sample(length, 3, width)
    matrix = sample(3 * width, 15)
    controls = (
        functional.rms_norm(streams.double().flatten(1), (3 * width,), eps=1e-6)
        @ matrix.double()
    )
    pre, post, logits = controls.split((3, 3, 9), -1)

    def normalize(tensor: torch.Tensor) -> torch.Tensor:
        values = tensor.double().exp()
        for _ in range(10):
            values = values / values.sum(-1, keepdim=True)
            values = values / values.sum(-2, keepdim=True)
        return values.float()

    mixing = normalize(logits.reshape(length, 3, 3))
    pre_output = torch.einsum("lh,lhd->ld", pre.sigmoid(), streams.double())
    post_gates = (2 * post.sigmoid()).float()
    yield make(
        "sinkhorn",
        sequence.sinkhorn,
        (streams[:, :, :3],),
        normalize(streams[:, :, :3]),
    )
    yield make(
        "mhc_pre", sequence.mhc_pre, (streams, matrix), (pre_output, post_gates, mixing)
    )
    residual = torch.einsum("lij,ljd->lid", mixing.double(), streams.double())
    yield make(
        "mhc_post",
        sequence.mhc_post,
        (streams, states[0], post_gates, mixing),
        residual + post_gates.double()[..., None] * states[0, :, None].double(),
    )
