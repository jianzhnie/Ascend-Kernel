"""Variable-length attention and sampling for Ascend inference."""

from ascendkernel.triton.attention import flash_attention
from ascendkernel.triton.normalization import require_backend, validate_vector_input

try:
    import torch
except ImportError as import_error:
    torch = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


def varlen_attention(
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    cumulative_query_lengths: "torch.Tensor",
    cumulative_key_lengths: "torch.Tensor",
    scale: float | None = None,
    is_causal: bool = False,
) -> "torch.Tensor":
    """Apply attention over packed [total_tokens, heads, dimension] sequences.

    Cumulative arrays contain batch_size + 1 monotonically increasing offsets.
    Each sequence may have a different query and KV length.
    """
    require_backend()
    validate_vector_input(query)
    validate_vector_input(key)
    validate_vector_input(value)
    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
        raise ValueError("query, key, and value must be packed TND tensors")
    if tuple(key.shape[:2]) != tuple(value.shape[:2]):
        raise ValueError("packed key and value dimensions must match")
    if query.shape[2] % key.shape[1] != 0:
        raise ValueError("query heads must be divisible by KV heads")
    batch_size = cumulative_query_lengths.numel() - 1
    if cumulative_key_lengths.numel() != batch_size + 1:
        raise ValueError("cumulative arrays must have batch_size + 1 entries")
    if batch_size <= 0:
        raise ValueError("at least one sequence is required")
    output = torch.zeros(
        (query.shape[0], query.shape[1], value.shape[-1]),
        dtype=query.dtype,
        device=query.device,
    )
    for batch_index in range(batch_size):
        query_start = int(cumulative_query_lengths[batch_index])
        query_end = int(cumulative_query_lengths[batch_index + 1])
        key_start = int(cumulative_key_lengths[batch_index])
        key_end = int(cumulative_key_lengths[batch_index + 1])
        if query_end == query_start:
            continue
        output[query_start:query_end] = flash_attention(
            query[query_start:query_end].unsqueeze(0),
            key[key_start:key_end].unsqueeze(0),
            value[key_start:key_end].unsqueeze(0),
            scale=scale,
            is_causal=is_causal,
        )[0]
    return output


def varlen_prefill(
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    cumulative_query_lengths: "torch.Tensor",
    cumulative_key_lengths: "torch.Tensor",
    scale: float | None = None,
    is_causal: bool = True,
) -> "torch.Tensor":
    """Run packed varlen prefill."""
    return varlen_attention(
        query,
        key,
        value,
        cumulative_query_lengths,
        cumulative_key_lengths,
        scale,
        is_causal,
    )


def varlen_decode(
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    cumulative_query_lengths: "torch.Tensor",
    cumulative_key_lengths: "torch.Tensor",
    scale: float | None = None,
) -> "torch.Tensor":
    """Run packed varlen decode with right-aligned causal masking."""
    return varlen_attention(
        query,
        key,
        value,
        cumulative_query_lengths,
        cumulative_key_lengths,
        scale,
        is_causal=True,
    )


def temperature_scale(logits: "torch.Tensor", temperature: float) -> "torch.Tensor":
    """Scale logits by a positive temperature."""
    require_backend()
    validate_vector_input(logits)
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return logits / temperature


def apply_repetition_penalty(
    logits: "torch.Tensor", previous_tokens: "torch.Tensor", penalty: float
) -> "torch.Tensor":
    """Apply a multiplicative penalty to previously generated token logits."""
    require_backend()
    validate_vector_input(logits)
    if penalty <= 0:
        raise ValueError("penalty must be positive")
    if previous_tokens.ndim != 2 or previous_tokens.shape[0] != logits.shape[0]:
        raise ValueError("previous_tokens must be [B,T] on the logits batch")
    adjusted = logits.clone()
    token_scores = adjusted.gather(-1, previous_tokens)
    adjusted_scores = torch.where(
        token_scores < 0, token_scores * penalty, token_scores / penalty
    )
    adjusted.scatter_(-1, previous_tokens, adjusted_scores)
    return adjusted


def topk_sample(
    logits: "torch.Tensor", topk: int, generator: "torch.Generator | None" = None
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Sample one token from a TopK distribution and return value and index."""
    require_backend()
    if topk <= 0 or topk > logits.shape[-1]:
        raise ValueError("topk must be in [1, vocabulary_size]")
    values, indices = torch.topk(logits, topk, dim=-1)
    probabilities = torch.softmax(values.float(), dim=-1)
    sampled = torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)
    return indices.gather(-1, sampled.unsqueeze(-1)).squeeze(-1), sampled


def topp_sample(
    logits: "torch.Tensor", topp: float, generator: "torch.Generator | None" = None
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Sample from the smallest set reaching the TopP cumulative probability."""
    require_backend()
    if not 0.0 < topp <= 1.0:
        raise ValueError("topp must be in (0, 1]")
    sorted_logits, sorted_indices = torch.sort(logits, dim=-1, descending=True)
    probabilities = torch.softmax(sorted_logits.float(), dim=-1)
    cumulative = probabilities.cumsum(dim=-1)
    keep = cumulative <= topp
    keep[..., 0] = True
    filtered_logits = sorted_logits.masked_fill(~keep, float("-inf"))
    filtered_probabilities = torch.softmax(filtered_logits, dim=-1)
    sampled = torch.multinomial(filtered_probabilities, 1, generator=generator).squeeze(
        -1
    )
    selected = sorted_indices.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
    return selected, sampled


def argmax_sample(logits: "torch.Tensor") -> "torch.Tensor":
    """Return the highest-logit token per row."""
    require_backend()
    return logits.argmax(dim=-1)


def multinomial_sample(
    probabilities: "torch.Tensor", generator: "torch.Generator | None" = None
) -> "torch.Tensor":
    """Sample one token from per-row probabilities."""
    require_backend()
    validate_vector_input(probabilities)
    if (probabilities < 0).any():
        raise ValueError("probabilities must be non-negative")
    normalizer = probabilities.sum(dim=-1, keepdim=True)
    if (normalizer <= 0).any():
        raise ValueError("each probability row must have positive mass")
    return torch.multinomial(
        probabilities / normalizer, 1, generator=generator
    ).squeeze(-1)


def sample_token(
    logits: "torch.Tensor",
    temperature: float = 1.0,
    topk: int | None = None,
    topp: float | None = None,
    generator: "torch.Generator | None" = None,
) -> "torch.Tensor":
    """Apply temperature, optional TopK/TopP, and return sampled token IDs."""
    require_backend()
    scaled = temperature_scale(logits, temperature)
    if topk is not None:
        return topk_sample(scaled, topk, generator)[0]
    if topp is not None:
        return topp_sample(scaled, topp, generator)[0]
    return multinomial_sample(torch.softmax(scaled.float(), dim=-1), generator)
