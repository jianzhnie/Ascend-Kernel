"""Token, sharded vocabulary and preference objectives with FP32 reductions."""

import torch
import torch.nn.functional as functional

from ascendkernel.raw_torch.training import cross_entropy, selective_log_softmax
from ascendkernel.raw_torch.vector import validate_inputs


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Reduce over selected entries, with zero loss and gradient for an empty mask."""
    if mask.shape != values.shape or mask.dtype != torch.bool:
        raise ValueError("expected a same-shape boolean mask")
    return values.float().masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def linear_logprob(
    states: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Return FP32 target log probabilities using [V,H] output weights."""
    validate_inputs(states, weight)
    return selective_log_softmax(states.float() @ weight.float().T, labels)


def vocab_parallel_ce(
    shards: tuple[torch.Tensor, ...], labels: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    """Combine contiguous, uneven vocabulary partitions without joining logits."""
    if (
        not shards
        or labels.dtype != torch.long
        or any(part.shape[:-1] != labels.shape for part in shards)
    ):
        raise ValueError("invalid vocabulary shards or labels")
    validate_inputs(*shards)
    maximum = torch.stack([part.float().amax(-1) for part in shards]).amax(0)
    denominator = torch.zeros_like(maximum)
    target = torch.zeros_like(maximum)
    offset = 0
    for shard in shards:
        local = labels - offset
        shifted = shard.float() - maximum.unsqueeze(-1)
        denominator = denominator + shifted.exp().sum(-1)
        positions = local.clamp(0, shard.size(-1) - 1)
        selected = shifted.gather(-1, positions.unsqueeze(-1)).squeeze(-1)
        target = target + selected.masked_fill(local != positions, 0)
        offset += shard.size(-1)
    return masked_mean(denominator.log() - target, labels != ignore_index)


def cut_cross_entropy(
    states: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Stream [V,H] weights without materializing full logits, ignoring -100."""
    validate_inputs(states, weight)
    if (
        chunk_size <= 0
        or weight.ndim != 2
        or labels.shape != states.shape[:-1]
        or labels.dtype != torch.long
    ):
        raise ValueError("incompatible linear CE inputs or chunk size")
    partition = states.new_full(labels.shape, -torch.inf, dtype=torch.float32)
    for chunk in weight.split(chunk_size):
        logits = states.float() @ chunk.float().T
        partition = torch.logaddexp(partition, logits.logsumexp(-1))
    valid = labels != -100
    chosen = functional.embedding(labels.masked_fill(~valid, 0), weight)
    return masked_mean(partition - (states.float() * chosen.float()).sum(-1), valid)


def entropy(logits: torch.Tensor) -> torch.Tensor:
    """Return Shannon entropy in nats per last-axis distribution."""
    log_probabilities = logits.float().log_softmax(-1)
    return -(log_probabilities.exp() * log_probabilities).sum(-1)


def divergence(
    first: torch.Tensor, second: torch.Tensor, *, jensen_shannon: bool = False
) -> torch.Tensor:
    """Return KL(first || second) or symmetric JS in nats from paired logits."""
    validate_inputs(first, second)
    if first.shape != second.shape:
        raise ValueError("expected matching logits")
    p, q = first.float().log_softmax(-1), second.float().log_softmax(-1)
    if not jensen_shannon:
        return (p.exp() * (p - q)).sum(-1)
    mixture = torch.logaddexp(p, q) - 0.6931471805599453
    return ((p - mixture) * p.exp() + (q - mixture) * q.exp()).sum(-1) * 0.5


def distillation(
    student: torch.Tensor, teacher: torch.Tensor, temperature: float
) -> torch.Tensor:
    """Teacher-to-student KL with detached teacher and temperature compensation."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return (
        divergence(
            teacher.detach().float() / temperature, student.float() / temperature
        ).mean()
        * temperature**2
    )


def multi_token_prediction(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Average shifted CE of [B,S,heads,V] for offsets one through heads."""
    if (
        logits.ndim != 4
        or logits.shape[:2] != tokens.shape
        or not 0 < logits.size(2) < logits.size(1)
    ):
        raise ValueError("invalid sequence or prediction horizon")
    losses = [
        cross_entropy(logits[:, :-i, i - 1], tokens[:, i:])
        for i in range(1, logits.size(2) + 1)
    ]
    return torch.stack(losses).mean()


def dpo_loss(
    policy: torch.Tensor, reference: torch.Tensor, beta: float
) -> torch.Tensor:
    """Mean logistic preference loss on [...,2] chosen/rejected log likelihoods."""
    if policy.shape != reference.shape or policy.size(-1) != 2 or beta <= 0:
        raise ValueError("expected preference pairs and positive beta")
    chosen, rejected = (policy.float() - reference.detach().float()).unbind(-1)
    return functional.softplus(beta * (rejected - chosen)).mean()


def group_advantages(rewards: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Normalize rewards within each prompt using population standard deviation."""
    if rewards.ndim != 2 or epsilon <= 0:
        raise ValueError("expected [prompts,group] rewards and positive epsilon")
    centered = rewards.float() - rewards.float().mean(-1, keepdim=True)
    return centered / (centered.square().mean(-1, keepdim=True).sqrt() + epsilon)


def policy_loss(
    logprobs: torch.Tensor,
    old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip: float,
    *,
    reference: torch.Tensor | None = None,
    kl_weight: float = 0.0,
) -> torch.Tensor:
    """Clipped token-mean PPO with optional GRPO reference penalty."""
    if (
        logprobs.shape != old.shape
        or not 0 <= clip < 1
        or kl_weight < 0
        or (reference is None and kl_weight)
    ):
        raise ValueError("invalid policy inputs or clipping settings")
    ratios = (logprobs.float() - old.detach().float()).masked_fill(~mask, 0).exp()
    advantage = advantages.detach().float()
    loss = -torch.minimum(
        ratios * advantage, ratios.clamp(1 - clip, 1 + clip) * advantage
    )
    if reference is not None:
        difference = (reference.detach().float() - logprobs.float()).masked_fill(
            ~mask, 0
        )
        loss = loss + kl_weight * (difference.expm1() - difference)
    return masked_mean(loss, mask)
