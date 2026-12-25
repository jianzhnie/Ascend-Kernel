"""Functional sequence states, conditional memory and residual stream mixing."""

import torch
import torch.nn.functional as functional

from ascendkernel.raw_torch.vector import rms_norm, validate_inputs


def recurrent_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    log_decay: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scan BSHD inputs with optional scalar/channel log gates and delta updates."""
    validate_inputs(query, key, value)
    if (
        query.ndim != 4
        or key.shape != query.shape
        or value.shape[:3] != query.shape[:3]
    ):
        raise ValueError("expected matching BSHD queries, keys and values")
    if log_decay is not None and log_decay.shape not in (
        query.shape,
        (*query.shape[:3], 1),
    ):
        raise ValueError("log decay must have one or D channels")
    if beta is not None and beta.shape != query.shape[:3]:
        raise ValueError("beta must have shape [batch,sequence,heads]")
    shape = (query.size(0), query.size(2), query.size(-1), value.size(-1))
    if initial_state is not None and initial_state.shape != shape:
        raise ValueError("invalid recurrent state shape")
    state = (
        query.new_zeros(shape, dtype=torch.float32)
        if initial_state is None
        else initial_state.float()
    )
    outputs = []
    for i in range(query.size(1)):
        if log_decay is not None:
            state = state * log_decay[:, i].float().exp().unsqueeze(-1)
        keys = key[:, i].float().unsqueeze(-1)
        update = value[:, i].float()
        if beta is not None:
            update = (update - (keys * state).sum(-2)) * beta[:, i].float().unsqueeze(
                -1
            )
        state = state + keys * update.unsqueeze(-2)
        outputs.append((query[:, i].float().unsqueeze(-1) * state).sum(-2))
    return torch.stack(outputs, 1).to(query.dtype), state


def chunk_linear_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Compute unnormalized causal Q K-transpose V with FP32 carry between chunks."""
    validate_inputs(query, key, value)
    if (
        chunk_size <= 0
        or query.ndim != 4
        or query.shape != key.shape
        or value.shape[:3] != query.shape[:3]
    ):
        raise ValueError("invalid chunk size or BSHD tensors")
    chunks = [
        states.transpose(1, 2).float().split(chunk_size, 2)
        for states in (query, key, value)
    ]
    state = query.new_zeros(
        (query.size(0), query.size(2), query.size(3), value.size(3)),
        dtype=torch.float32,
    )
    outputs = []
    for q, k, v in zip(*chunks, strict=True):
        outputs.append(q @ state + (q @ k.transpose(-1, -2)).tril() @ v)
        state = state + k.transpose(-1, -2) @ v
    return torch.cat(outputs, 2).transpose(1, 2).to(query.dtype)


def selective_scan(
    states: torch.Tensor,
    steps: torch.Tensor,
    transition: torch.Tensor,
    input_factor: torch.Tensor,
    output_factor: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Diagonal selective scan with [B,S,D] step sizes, [D,N] A and [B,S,N] B,C."""
    validate_inputs(states, steps, transition, input_factor, output_factor)
    if (
        states.ndim != 3
        or states.shape != steps.shape
        or transition.ndim != 2
        or transition.size(0) != states.size(2)
        or input_factor.shape != (*states.shape[:2], transition.size(1))
        or output_factor.shape != input_factor.shape
    ):
        raise ValueError("incompatible selective scan dimensions")
    shape = (states.size(0), *transition.shape)
    if initial_state is not None and initial_state.shape != shape:
        raise ValueError("invalid initial state")
    memory = (
        states.new_zeros(shape, dtype=torch.float32)
        if initial_state is None
        else initial_state.float()
    )
    outputs = []
    for i in range(states.size(1)):
        dt = steps[:, i].float().unsqueeze(-1)
        decay = (dt * transition.float()).exp()
        memory = (
            memory * decay
            + dt * states[:, i].float().unsqueeze(-1) * input_factor[:, i, None].float()
        )
        outputs.append((memory * output_factor[:, i, None].float()).sum(-1))
    return torch.stack(outputs, 1).to(states.dtype), memory


def causal_convolution(
    states: torch.Tensor, kernel: torch.Tensor, history: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise [B,S,D] correlation with [D,W] taps ordered oldest to newest."""
    validate_inputs(states, kernel)
    if states.ndim != 3 or kernel.ndim != 2 or states.size(-1) != kernel.size(0):
        raise ValueError("expected [batch,length,channels] and [channels,width]")
    width = kernel.size(-1)
    shape = (states.size(0), width - 1, states.size(-1))
    if history is None:
        history = states.new_zeros(shape)
    elif history.shape != shape:
        raise ValueError("history width must be kernel width minus one")
    stream = torch.cat((history, states), 1)
    result = sum(
        stream[:, i : i + states.size(1)].float() * kernel[:, i].float()
        for i in range(width)
    )
    return result.to(states.dtype), stream[:, states.size(1) :].contiguous()


def ngram_hash(
    tokens: torch.Tensor, order: int, buckets: int, base: int = 257
) -> torch.Tensor:
    """Polynomial hash of left-zero-padded token windows in [B,S]."""
    if (
        tokens.ndim != 2
        or tokens.dtype != torch.long
        or order < 1
        or buckets < 1
        or base < 1
    ):
        raise ValueError("invalid hash parameters or token layout")
    padded = functional.pad(tokens, (order - 1, 0))
    hashes = torch.zeros_like(tokens)
    for i in range(order):
        hashes = (hashes * base + padded[:, i : i + tokens.size(1)]).remainder(buckets)
    return hashes


def unique_lookup(table: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Read each distinct embedding once, preserving repeated-index gradients."""
    unique, inverse = indices.flatten().unique(return_inverse=True)
    return (
        table.index_select(0, unique)
        .index_select(0, inverse)
        .reshape(*indices.shape, table.size(-1))
    )


def engram(
    states: torch.Tensor,
    tokens: torch.Tensor,
    table: torch.Tensor,
    projection: torch.Tensor,
    kernel: torch.Tensor,
    order: int = 3,
) -> torch.Tensor:
    """Fuse retrieved memory via an RMS dot gate, causal filter and residual."""
    validate_inputs(states, table, projection, kernel)
    if states.shape[:2] != tokens.shape or projection.shape != (
        table.size(1),
        2 * states.size(-1),
    ):
        raise ValueError("incompatible memory projection or sequence")
    indices = ngram_hash(tokens, order, table.size(0))
    memory = unique_lookup(table, indices).float() @ projection.float()
    key, value = memory.chunk(2, -1)
    similarities = (rms_norm(states.float()) * rms_norm(key)).sum(-1, keepdim=True)
    gated = value * torch.sigmoid(similarities * states.size(-1) ** -0.5)
    filtered, _ = causal_convolution(gated, kernel.float())
    return (states.float() + gated + functional.silu(filtered)).to(states.dtype)


def sinkhorn(logits: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    """Alternate row and column normalization on square FP32 log weights."""
    validate_inputs(logits)
    if iterations < 1 or logits.ndim < 2 or logits.size(-2) != logits.size(-1):
        raise ValueError("expected positive iterations and square mixing matrices")
    matrix = logits.float()
    for _ in range(iterations):
        matrix = matrix - matrix.logsumexp(-1, keepdim=True)
        matrix = matrix - matrix.logsumexp(-2, keepdim=True)
    return matrix.exp()


def mhc_pre(
    streams: torch.Tensor, projection: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate pre-mixed activations, post gates and residual mixer from [...,N,D]."""
    validate_inputs(streams, projection)
    count, width = streams.shape[-2:]
    if projection.shape != (count * width, 2 * count + count**2):
        raise ValueError("expected projection [N*D,2*N+N*N]")
    controls = rms_norm(streams.flatten(-2).float()) @ projection.float()
    pre, post, logits = controls.split((count, count, count**2), -1)
    mixed = (pre.sigmoid().unsqueeze(-1) * streams.float()).sum(-2)
    return (
        mixed.to(streams.dtype),
        2 * post.sigmoid(),
        sinkhorn(logits.unflatten(-1, (count, count))),
    )


def mhc_post(
    streams: torch.Tensor,
    output: torch.Tensor,
    post: torch.Tensor,
    mixing: torch.Tensor,
) -> torch.Tensor:
    """Add gated [...,D] layer output to [...,N,N] mixed residual streams."""
    count = streams.size(-2)
    if (
        post.shape != streams.shape[:-1]
        or mixing.shape != (*post.shape, count)
        or output.shape != (*streams.shape[:-2], streams.size(-1))
    ):
        raise ValueError("incompatible post-mix shapes")
    result = mixing.float() @ streams.float() + post.float().unsqueeze(
        -1
    ) * output.float().unsqueeze(-2)
    return result.to(streams.dtype)
