"""BSHD attention composed from Cube, vector softmax, RoPE and cache indexing."""

from __future__ import annotations

from ascendkernel.core.ops.matmul import bmm, gemm
from ascendkernel.core.ops.normalization import rms_norm, scaled_masked_softmax, softmax
from ascendkernel.core.ops.vector import combine, scatter
from ascendkernel.core.runtime import Program, torch, validate


def attention(
    program: Program,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    causal: bool = False,
    keep: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """BSHD attention with FP32 BMM, up to 2048 keys and right-aligned masking."""
    validate(query, key, value)
    if (
        query.ndim != 4
        or key.ndim != 4
        or value.ndim != 4
        or key.shape[:3] != value.shape[:3]
        or key.size(0) != query.size(0)
        or key.size(3) != query.size(3)
        or query.size(2) % key.size(2)
    ):
        raise ValueError("expected matched BSHD matrices and grouped heads")
    batch, length, heads, width = query.shape
    keys = key.size(1)
    if keys > 2048 or (causal and length > keys):
        raise ValueError("invalid attention lengths")
    if keep is not None and keep.shape != (batch, length, keys):
        raise ValueError("expected mask [B,Sq,Sk]")
    groups = heads // key.size(2)
    attention_scale = width**-0.5 if scale is None else scale
    q = query.transpose(1, 2).flatten(0, 1).float()
    k = key.transpose(1, 2).repeat_interleave(groups, 1).flatten(0, 1).float()
    v = value.transpose(1, 2).repeat_interleave(groups, 1).flatten(0, 1).float()
    scores = bmm(program, q, k.mT).view(batch, heads, length, keys)
    scores = scores * attention_scale
    if causal:
        triangle = torch.ones(length, keys, dtype=torch.bool, device=query.device).tril(
            keys - length
        )
        keep = triangle.expand(batch, -1, -1) if keep is None else keep & triangle
    if keep is not None:
        weights = scaled_masked_softmax(program, scores, 1.0, keep[:, None])
    else:
        weights = softmax(program, scores)
    output = bmm(program, weights.flatten(0, 1), v)
    return (
        output.view(batch, heads, length, -1)
        .transpose(1, 2)
        .to(query.dtype)
        .contiguous()
    )


def attention_backward(
    program: Program,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gradient: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Recompute attention, then use Cube products and the vector softmax derivative."""
    with torch.enable_grad():
        inputs = tuple(t.detach().requires_grad_() for t in (query, key, value))
        return torch.autograd.grad(attention(program, *inputs), inputs, gradient)


def indexed_attention(
    program: Program,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Gather selected KV rows or one-token pages before attention, ignoring padding."""
    validate(query, key, value)
    if (
        query.ndim != 4
        or key.ndim != 4
        or key.shape != value.shape
        or indices.dtype != torch.long
        or indices.device != query.device
    ):
        raise ValueError("expected BSHD tensors and int64 indices")
    batch, length, heads, width = query.shape
    if lengths is not None:
        if (
            indices.ndim != 2
            or length != 1
            or lengths.shape != (batch,)
            or indices.size(0) != batch
        ):
            raise ValueError("expected single-token decode, page table and lengths")
        pages = indices.clamp(0, key.size(0) - 1)
        valid = (indices >= 0) & (indices < key.size(0))
        valid = valid.repeat_interleave(key.size(1), -1)
        valid = valid & (
            torch.arange(valid.size(-1), device=query.device) < lengths[:, None]
        )
        return attention(
            program,
            query,
            key[pages].flatten(1, 2),
            value[pages].flatten(1, 2),
            keep=valid[:, None],
            scale=scale,
        )
    if (
        key.size(0) != batch
        or indices.ndim != 3
        or indices.shape[:2] != (batch, length)
    ):
        raise ValueError("expected [B,Q,K] sparse indices")
    valid = (indices >= 0) & (indices < key.size(1))
    batches = torch.arange(batch, device=query.device)[:, None, None]
    tokens = indices.clamp(0, key.size(1) - 1)
    output = attention(
        program,
        query.reshape(-1, 1, heads, width),
        key[batches, tokens].flatten(0, 1),
        value[batches, tokens].flatten(0, 1),
        keep=valid.reshape(batch * length, 1, -1),
        scale=scale,
    )
    return output.view_as(query)


def lightning_indexer(
    program: Program, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Select 64 keys after head-weighted ReLU on Cube scores."""
    scores = bmm(program, query.flatten(1, 2).float(), key.float().mT).relu()
    ranking = (scores.view(*query.shape[:-1], -1) * weights.float().unsqueeze(-1)).sum(
        2
    )
    return ranking.argsort(dim=-1, descending=True, stable=True)[..., :64]


def rope(
    program: Program, states: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
) -> torch.Tensor:
    """Apply [S,D] half-split rotations to [B,S,H,D] without changing the input."""
    validate(states, cosine, sine)
    if (
        states.ndim != 4
        or states.size(-1) % 2
        or cosine.shape != (states.size(1), states.size(3))
        or sine.shape != cosine.shape
    ):
        raise ValueError("expected BSHD and matching even-width rotation tables")
    first, second = states.chunk(2, -1)
    rotated = torch.cat((-second, first), -1)
    return combine(
        program, states, cosine[None, :, None, :], rotated, sine[None, :, None, :]
    ).to(states.dtype)


def rotary_cache_update(
    program: Program,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Rotate Q/K, preserving the two input caches at unique flattened slots."""
    if weights is not None:
        query, key = (
            rms_norm(program, query, weights[0]),
            rms_norm(program, key, weights[1]),
        )
    return (
        rope(program, query, cosine, sine),
        scatter(program, key_cache, slots, rope(program, key, cosine, sine)),
        scatter(program, value_cache, slots, value),
    )


def mla_prolog(
    program: Program,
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
    """Single-batch BF16 MLA projection with fresh latent and position pages."""
    validate(states, down_query, up_query, up_key, down_key, query_weight, key_weight)
    if (
        states.ndim != 3
        or states.size(0) != 1
        or states.dtype != torch.bfloat16
        or up_key.ndim != 3
        or up_key.shape[1:] != (128, 512)
        or up_query.size(-1) != 192 * up_key.size(0)
        or down_key.size(-1) != 576
    ):
        raise ValueError("expected BF16 [1,S,D] and compatible MLA projections")
    rows = states[0]
    compressed = rms_norm(program, gemm(program, rows, down_query), query_weight, 1e-5)
    projected = gemm(program, compressed, up_query).view(
        rows.size(0), up_key.size(0), 192
    )
    plain, position = projected.split((128, 64), -1)
    queries = (
        bmm(program, plain.transpose(0, 1).contiguous(), up_key)
        .transpose(0, 1)
        .unsqueeze(0)
        .contiguous()
    )
    latent_rows, key_positions = gemm(program, rows, down_key).split((512, 64), -1)
    latent_rows = rms_norm(program, latent_rows.contiguous(), key_weight, 1e-5)[
        None, :, None, :
    ]

    def rearrange(x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (32, 2)).transpose(-1, -2).flatten(-2).contiguous()

    query_rope = rope(program, rearrange(position[None]), cosine[0], sine[0])
    key_rope = rope(
        program, rearrange(key_positions[None, :, None, :]), cosine[0], sine[0]
    )
    return (
        queries,
        query_rope,
        scatter(program, latent, slots, latent_rows),
        scatter(program, rotary, slots, key_rope),
    )
