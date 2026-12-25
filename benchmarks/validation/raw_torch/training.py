"""Distribution, policy and optimizer checks with independent CPU oracles."""

from collections.abc import Iterator
from functools import partial

import torch
import torch.nn.functional as functional

from ascendkernel.raw_torch import objectives, optimizers
from benchmarks.validation.raw_torch import BaselineCase
from benchmarks.validation.raw_torch.examples import Examples


def objective_cases(examples: Examples) -> Iterator[BaselineCase]:
    sample, make = examples.sample, examples.case
    rows, width = (7, 19) if examples.boundary else (128, 256)
    states = sample(rows, width)
    teacher = sample(rows, width)
    matrix = sample(width, width)
    labels = torch.randint(width, (rows,), generator=examples.generator)
    x, y = states.double(), teacher.double()
    projected = x @ matrix.double().T
    yield make(
        "linear_logprob",
        objectives.linear_logprob,
        (states, matrix, labels),
        -functional.cross_entropy(projected, labels, reduction="none").float(),
    )
    yield make(
        "nll",
        functional.nll_loss,
        (x.log_softmax(-1).float(), labels),
        functional.cross_entropy(x, labels).float(),
    )
    ignored = labels.clone()
    ignored[0] = -100
    yield make(
        "cut_cross_entropy",
        partial(objectives.cut_cross_entropy, chunk_size=13),
        (states, matrix, ignored),
        functional.cross_entropy(projected, ignored).float(),
    )
    yield make(
        "vocab_parallel_ce",
        lambda a, b: objectives.vocab_parallel_ce(a.tensor_split(3, -1), b),
        (states, ignored),
        functional.cross_entropy(x, ignored).float(),
    )
    p, q = x.softmax(-1), y.softmax(-1)
    mixture = (p + q) / 2
    yield make(
        "entropy",
        objectives.entropy,
        (states,),
        torch.distributions.Categorical(probs=p).entropy().float(),
    )
    yield make(
        "kl_divergence",
        objectives.divergence,
        (states, teacher),
        functional.kl_div(q.log(), p, reduction="none").sum(-1).float(),
    )
    js = (
        functional.kl_div(mixture.log(), p, reduction="none")
        + functional.kl_div(mixture.log(), q, reduction="none")
    ).sum(-1) / 2
    yield make(
        "js_divergence",
        partial(objectives.divergence, jensen_shannon=True),
        (states, teacher),
        js.float(),
    )
    distill = (
        functional.kl_div(
            (x / 2).log_softmax(-1), (y / 2).softmax(-1), reduction="batchmean"
        )
        * 4
    )
    yield make(
        "distillation",
        partial(objectives.distillation, temperature=2.0),
        (states, teacher),
        distill.float(),
    )
    tokens = labels[None, :]
    heads = torch.stack((states, teacher), 1)[None]
    shifted = (
        functional.cross_entropy(x[:-1], labels[1:])
        + functional.cross_entropy(y[:-2], labels[2:])
    ) / 2
    yield make(
        "mtp", objectives.multi_token_prediction, (heads, tokens), shifted.float()
    )
    advantage = sample(rows, width)
    mask = advantage > -0.1
    yield make(
        "masked_mean", objectives.masked_mean, (states, mask), x[mask].mean().float()
    )
    preference = ((x[:, 0] - x[:, 1]) - (y[:, 0] - y[:, 1])) * 0.1
    yield make(
        "dpo",
        partial(objectives.dpo_loss, beta=0.1),
        (states[:, :2], teacher[:, :2]),
        -preference.sigmoid().log().mean().float(),
    )
    yield make(
        "group_advantages",
        objectives.group_advantages,
        (advantage,),
        (
            (advantage.double() - advantage.double().mean(-1, keepdim=True))
            / (advantage.double().std(-1, correction=0, keepdim=True) + 1e-6)
        ).float(),
    )
    ratios = x.exp() / y.exp()

    def clipped(values: torch.Tensor) -> torch.Tensor:
        return -values * torch.where(
            values >= 0, ratios.clamp_max(1.2), ratios.clamp_min(0.8)
        )

    yield make(
        "ppo",
        partial(objectives.policy_loss, clip=0.2),
        (states, teacher, advantage, mask),
        clipped(advantage.double())[mask].mean().float(),
    )
    reference = sample(rows, width)
    rewards = advantage[:, :4].contiguous()
    normalized = (rewards.double() - rewards.double().mean(-1, keepdim=True)) / (
        rewards.double().std(-1, correction=0, keepdim=True) + 1e-6
    )
    ratio = reference.double().exp() / x.exp()
    grpo = clipped(normalized[:, :1]) + 0.05 * (ratio - 1 - ratio.log())
    yield make(
        "grpo",
        lambda a, b, c, m, r: objectives.policy_loss(
            a,
            b,
            objectives.group_advantages(c)[:, :1],
            m,
            0.2,
            reference=r,
            kl_weight=0.05,
        ),
        (states, teacher, rewards, mask, reference),
        grpo[mask].mean().float(),
    )


def polar_reference(matrix: torch.Tensor) -> torch.Tensor:
    left, singular, right = torch.linalg.svd(matrix.double(), full_matrices=False)
    values = singular / singular.norm().clamp_min(1e-7)
    for _ in range(5):
        values = 3.4445 * values - 4.775 * values**3 + 2.0315 * values**5
    return ((left * values) @ right).float()


def optimizer_cases(examples: Examples) -> Iterator[BaselineCase]:
    make, sample = examples.case, examples.sample
    rows, width = (5, 11) if examples.boundary else (32, 64)
    parameter = sample(rows, width)
    gradient = sample(rows, width)
    velocity = sample(rows, width).float()
    variance = sample(rows, width).float().abs()
    p, g = parameter.double(), gradient.double()
    other = sample(width)
    norm = torch.cat((g.flatten(), other.double())).norm()
    coefficient = min(1.0, 0.7 / (float(norm) + 1e-6))
    yield make(
        "gradient_norm",
        lambda a, b: torch.stack([a.float().norm(), b.float().norm()]).norm(),
        (gradient, other),
        norm.float(),
    )
    yield make(
        "clip_gradients",
        lambda a, b: optimizers.clip_gradients((a, b), 0.7),
        (gradient, other),
        (norm.float(), g * coefficient, other.double() * coefficient),
    )
    yield make(
        "unscale_check",
        lambda a, b: optimizers.unscale_check((a, b), 128),
        (gradient, other),
        (torch.tensor(False), g.float() / 128, other.float() / 128),
    )
    rate = 0.01
    momentum = 0.9 * velocity.double() + g + 0.02 * p
    yield make(
        "sgd",
        partial(optimizers.sgd, learning_rate=rate, momentum=0.9, decay=0.02),
        (parameter, gradient, velocity),
        (p - rate * momentum, momentum.float()),
    )
    for name, decoupled in (("adam", False), ("adamw", True)):
        model = p.clone().requires_grad_()
        model.grad = g.clone()
        optimizer_type = torch.optim.AdamW if decoupled else torch.optim.Adam
        optimizer = optimizer_type([model], lr=rate, weight_decay=0.02, foreach=False)
        state = optimizer.state[model]
        state.update(
            step=torch.tensor(2.0),
            exp_avg=velocity.double().clone(),
            exp_avg_sq=variance.double().clone(),
        )
        optimizer.step()
        yield make(
            name,
            partial(
                optimizers.adam,
                step=3,
                learning_rate=rate,
                decay=0.02,
                decoupled=decoupled,
            ),
            (parameter, gradient, velocity, variance),
            (model.detach(), state["exp_avg"].float(), state["exp_avg_sq"].float()),
        )
    row = variance.mean(1)
    column = variance.mean(0)
    squares = g**2 + 1e-12
    updated_row = row.double().lerp(squares.mean(1), 0.01)
    updated_column = column.double().lerp(squares.mean(0), 0.01)
    estimate = torch.outer(updated_row, updated_column) / updated_row.mean()
    update = g / estimate.sqrt()
    adjusted = update / max(1.0, float(update.norm()) / update.numel() ** 0.5)
    yield make(
        "adafactor",
        partial(optimizers.adafactor, learning_rate=rate),
        (parameter, gradient, row, column),
        (p - rate * adjusted, updated_row.float(), updated_column.float()),
    )
    yield make(
        "newton_schulz", optimizers.newton_schulz, (gradient,), polar_reference(g)
    )
    updated = velocity.double().lerp(g, 0.05)
    direction = g.lerp(updated, 0.95)
    yield make(
        "muon",
        partial(optimizers.muon, learning_rate=rate),
        (parameter, gradient, velocity),
        (p - rate * polar_reference(direction), updated.float()),
    )
    yield make(
        "multi_tensor_apply",
        lambda a, b: tuple(torch._foreach_mul([a, b], 0.5)),
        (gradient, other),
        (g * 0.5, other.double() * 0.5),
    )
