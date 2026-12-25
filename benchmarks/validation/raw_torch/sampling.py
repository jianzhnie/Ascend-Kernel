"""Independent filtered distributions and speculative branching cases."""

from collections.abc import Iterator
from functools import partial

import torch

from ascendkernel.raw_torch import sampling
from benchmarks.validation.raw_torch import BaselineCase
from benchmarks.validation.raw_torch.examples import Examples


def sampling_cases(examples: Examples) -> Iterator[BaselineCase]:
    make = examples.case
    rows, width = (3, 17) if examples.boundary else (32, 512)
    logits = examples.sample(rows, width)
    x = logits.double()
    history = torch.randint(width, (rows, 8), generator=examples.generator)
    allowed = torch.rand(rows, width, generator=examples.generator) > 0.3
    allowed[:, 0] = True
    bias = examples.sample(width)
    adjusted = x.clone() + bias.double()
    for row in range(rows):
        seen = history[row].unique()
        values = adjusted[row, seen]
        adjusted[row, seen] = torch.where(values < 0, values * 1.5, values / 1.5)
    adjusted[~allowed] = -torch.inf
    yield make(
        "temperature",
        partial(sampling.sampling_probabilities, temperature=0.7),
        (logits,),
        (x / 0.7).softmax(-1).float(),
    )
    yield make(
        "repetition_bias_grammar",
        lambda z, b, h, m: sampling.sampling_probabilities(
            z, bias=b, history=h, repetition_penalty=1.5, allowed=m
        ),
        (logits, bias, history, allowed),
        adjusted.softmax(-1).float(),
    )
    for name, k, p, minimum in (
        ("topk_topp", 9, 0.8, 0.0),
        ("min_p", width, 1.0, 0.65),
        ("top_p", width, 0.9, 0.0),
    ):
        ordered = x.sort(dim=-1, descending=True, stable=True)
        probabilities = ordered.values[:, :k].softmax(-1)
        below = probabilities.cumsum(1) - probabilities < p
        keep = below & (probabilities >= minimum * probabilities[:, :1])
        result = torch.zeros_like(x)
        result.scatter_(1, ordered.indices[:, :k], probabilities * keep)
        expected = (result / result.sum(-1, keepdim=True)).float()
        yield make(
            name,
            partial(sampling.sampling_probabilities, topk=k, topp=p, min_p=minimum),
            (logits,),
            expected,
        )
    probabilities = x.softmax(-1).float()
    draws = torch.rand(rows, generator=examples.generator)
    tokens = torch.searchsorted(
        probabilities.double().cumsum(-1), draws[:, None].double(), right=True
    ).squeeze(-1)
    yield make("multinomial", sampling.categorical, (probabilities, draws), tokens)
    yield make(
        "sampling",
        lambda a, b: sampling.categorical(sampling.sampling_probabilities(a), b),
        (logits, draws),
        tokens,
    )
    uniform = torch.rand(rows, width, generator=examples.generator).clamp(
        0.00001, 0.99999
    )
    yield make(
        "gumbel_max",
        sampling.gumbel_max,
        (logits, uniform),
        ((-uniform.double().log()) / x.exp()).argmin(-1),
    )
    proposals = torch.zeros((rows, 3), dtype=torch.long)
    target = torch.tensor([0.25, 0.25, 0.5]).expand(rows, 4, -1).contiguous()
    draft = torch.tensor([0.5, 0.25, 0.25]).expand(rows, 3, -1).contiguous()
    acceptance = torch.rand(rows, 3, generator=examples.generator)
    prefix = torch.tensor(
        [next((i for i, v in enumerate(row) if v >= 0.5), 3) for row in acceptance]
    )
    bonus = torch.where(draws < 0.25, 0, torch.where(draws < 0.5, 1, 2))
    yield make(
        "speculative_verify",
        sampling.speculative_verify,
        (target, draft, proposals, acceptance, draws),
        (prefix, torch.where(prefix == 3, bonus, 2)),
    )
    parents = torch.tensor([-1, 0, 0, 1, 1, 2, 5])
    edges = torch.zeros((7, 7), dtype=torch.double)
    edges[torch.arange(1, 7), parents[1:]] = 1
    reachable = torch.linalg.inv(torch.eye(7) - edges) > 0
    yield make("tree_mask", sampling.tree_mask, (parents,), reachable)
