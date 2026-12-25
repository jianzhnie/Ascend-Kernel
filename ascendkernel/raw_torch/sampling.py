"""Batched decoding distributions and speculative rejection with explicit draws."""

import math

import torch

from ascendkernel.raw_torch.vector import validate_inputs


def sampling_probabilities(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    topk: int | None = None,
    topp: float = 1.0,
    min_p: float = 0.0,
    history: torch.Tensor | None = None,
    repetition_penalty: float = 1.0,
    bias: torch.Tensor | None = None,
    allowed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Filter [B,V] scores, returning FP32 probabilities or zeros for empty support."""
    validate_inputs(logits)
    if (
        logits.ndim != 2
        or not 0 < temperature < math.inf
        or not 0 < repetition_penalty < math.inf
    ):
        raise ValueError("expected matrix logits and positive finite scaling")
    if (
        not 0 < topp <= 1
        or not 0 <= min_p <= 1
        or (topk is not None and not 1 <= topk <= logits.size(1))
    ):
        raise ValueError("invalid top-k, top-p or min-p")
    scores = logits.float()
    if bias is not None:
        scores = scores + bias.float()
    if history is not None:
        if (
            history.ndim != 2
            or history.shape[0] != scores.shape[0]
            or history.dtype != torch.long
        ):
            raise ValueError("history must be int64 [batch,tokens]")
        seen = torch.zeros_like(scores).scatter(1, history, 1.0) > 0
        adjusted = torch.where(
            scores >= 0, scores / repetition_penalty, scores * repetition_penalty
        )
        scores = torch.where(seen, adjusted, scores)
    if allowed is not None:
        if allowed.shape != logits.shape or allowed.dtype != torch.bool:
            raise ValueError("grammar must be a boolean [batch,vocabulary] tensor")
        scores = scores.masked_fill(~allowed, -torch.inf)
    order = scores.argsort(dim=-1, descending=True, stable=True)
    sorted_scores = scores.gather(1, order) / temperature
    if topk is not None:
        ranks = torch.arange(logits.size(1), device=logits.device)
        sorted_scores = sorted_scores.masked_fill(ranks >= topk, -torch.inf)
    empty = ~torch.isfinite(sorted_scores[:, :1])
    probabilities = (
        sorted_scores.masked_fill(empty, 0).softmax(-1).masked_fill(empty, 0.0)
    )
    previous = torch.nn.functional.pad(probabilities.cumsum(-1)[:, :-1], (1, 0))
    valid = (previous < topp) & (probabilities >= probabilities[:, :1] * min_p)
    remaining = probabilities.masked_fill(~valid, 0)
    normalized = remaining / remaining.sum(-1, keepdim=True).clamp_min(1e-30)
    return torch.zeros_like(normalized).scatter(1, order, normalized)


def categorical(probabilities: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    """Inverse CDF for [...,V] nonnegative masses and [...] draws, -1 if empty."""
    if probabilities.shape[:-1] != uniform.shape:
        raise ValueError("one uniform draw required per distribution")
    cumulative = probabilities.float().cumsum(-1)
    total = cumulative[..., -1]
    threshold = (uniform.float() * total).minimum(
        total * (1.0 - torch.finfo(torch.float32).eps)
    )
    samples = (cumulative <= threshold.unsqueeze(-1)).sum(-1)
    return samples.masked_fill(total <= 0, -1)


def gumbel_max(logits: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    """Return sampled token indices for independent open-interval draws per logit."""
    if logits.shape != uniform.shape:
        raise ValueError("draws must have the same shape as logits")
    return (logits.float() - (-uniform.float().log()).log()).argmax(-1)


def speculative_verify(
    target: torch.Tensor,
    draft: torch.Tensor,
    tokens: torch.Tensor,
    accept_draws: torch.Tensor,
    sample_draws: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return accepted prefix lengths and correction or bonus tokens per batch."""
    if draft.ndim != 3 or target.shape != (
        draft.size(0),
        draft.size(1) + 1,
        draft.size(2),
    ):
        raise ValueError("expected [B,S+1,V] target and [B,S,V] draft probabilities")
    if (
        tokens.shape != draft.shape[:2]
        or tokens.dtype != torch.long
        or accept_draws.shape != tokens.shape
        or sample_draws.shape != tokens.shape[:1]
    ):
        raise ValueError("expected int64 proposals and compatible random draws")
    proposal = draft.float().gather(-1, tokens[..., None]).squeeze(-1)
    desired = target[:, :-1].float().gather(-1, tokens[..., None]).squeeze(-1)
    accept = (proposal > 0) & (accept_draws.float() * proposal < desired)
    prefix = accept.int().cumprod(-1).sum(-1)
    corrections = (target[:, :-1].float() - draft.float()).clamp_min(0)
    distributions = torch.cat((corrections, target[:, -1:].float()), 1)
    rows = torch.arange(tokens.size(0), device=tokens.device)
    return prefix, categorical(distributions[rows, prefix], sample_draws)


def tree_mask(parents: torch.Tensor) -> torch.Tensor:
    """Expand topologically ordered parent IDs (-1 roots) to an ancestry mask."""
    if parents.ndim != 1 or parents.dtype != torch.long or not parents.numel():
        raise ValueError("expected nonempty int64 parents")
    indices = torch.arange(parents.numel(), device=parents.device)
    ancestors = indices
    mask = indices[:, None] == indices
    for _ in range(parents.numel() - 1):
        ancestors = torch.where(ancestors < 0, -1, parents[ancestors.clamp_min(0)])
        mask = mask | (ancestors[:, None] == indices)
    return mask
