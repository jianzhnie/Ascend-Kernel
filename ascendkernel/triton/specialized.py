"""Model-specific training operators with autograd support."""

from ascendkernel.triton.normalization import require_backend, validate_vector_input

try:
    import torch
except ImportError as import_error:
    torch = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


def chunk_local_cumsum(
    hidden_states: "torch.Tensor", chunk_size: int = 64
) -> "torch.Tensor":
    """Compute cumulative sums inside fixed-length chunks."""
    require_backend()
    validate_vector_input(hidden_states)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    padded_length = (hidden_states.shape[1] + chunk_size - 1) // chunk_size * chunk_size
    padding = padded_length - hidden_states.shape[1]
    padded = torch.nn.functional.pad(hidden_states, (0, 0, 0, padding))
    chunks = padded.reshape(
        hidden_states.shape[0], padded_length // chunk_size, chunk_size, -1
    )
    return chunks.cumsum(dim=2).reshape(padded.shape)[:, : hidden_states.shape[1]]


def solve_tril(
    coefficients: "torch.Tensor", right_hand_side: "torch.Tensor"
) -> "torch.Tensor":
    """Solve lower-triangular systems with native NPU linear algebra."""
    require_backend()
    if coefficients.shape[-1] != coefficients.shape[-2]:
        raise ValueError("coefficients must be square matrices")
    if coefficients.shape[:-1] != right_hand_side.shape[:-1]:
        raise ValueError("right_hand_side must match coefficient batch dimensions")
    return torch.linalg.solve_triangular(coefficients, right_hand_side, upper=False)


def chunk_gated_delta_rule(
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    decay: "torch.Tensor",
    beta: "torch.Tensor",
    scale: float | None = None,
    initial_state: "torch.Tensor | None" = None,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Evaluate the GDN recurrence directly with FP32 state updates.

    query and key are [B,T,H,K], value/decay/beta are [B,T,HV,(V)].
    The recurrent state is [B,HV,K,V].
    """
    require_backend()
    validate_vector_input(query)
    validate_vector_input(key)
    validate_vector_input(value)
    validate_vector_input(decay)
    validate_vector_input(beta)
    if query.shape != key.shape:
        raise ValueError("query and key must have identical [B,T,H,K] shapes")
    if value.ndim != 4 or query.ndim != 4:
        raise ValueError("query, key, and value must be 4D")
    if value.shape[:2] != query.shape[:2]:
        raise ValueError("value must match query batch and sequence dimensions")
    value_heads = value.shape[2]
    if value_heads % query.shape[2] != 0:
        raise ValueError("value heads must be divisible by query heads")
    if decay.shape[:3] != value.shape[:3] or beta.shape != value.shape[:3]:
        raise ValueError("decay and beta must match [B,T,HV]")
    if decay.ndim not in (3, 4):
        raise ValueError("decay must be [B,T,HV] or [B,T,HV,K]")
    scale = key.shape[-1] ** -0.5 if scale is None else scale
    if initial_state is None:
        state = torch.zeros(
            (query.shape[0], value_heads, key.shape[-1], value.shape[-1]),
            dtype=torch.float32,
            device=query.device,
        )
    else:
        if initial_state.shape != (
            query.shape[0],
            value_heads,
            key.shape[-1],
            value.shape[-1],
        ):
            raise ValueError("initial_state has an incompatible shape")
        state = initial_state.float()
    outputs = []
    query_groups = value_heads // query.shape[2]
    for sequence_index in range(query.shape[1]):
        updated_values = []
        for value_head in range(value_heads):
            query_head = value_head // query_groups
            key_vector = key[:, sequence_index, query_head].float()
            value_vector = value[:, sequence_index, value_head].float()
            decay_values = torch.exp(decay[:, sequence_index, value_head])
            if decay.ndim == 3:
                decay_values = decay_values.view(-1, 1, 1)
            else:
                decay_values = decay_values.unsqueeze(-1)
            head_state = state[:, value_head]
            head_state = head_state * decay_values
            outer_product = key_vector.unsqueeze(-1) * value_vector.unsqueeze(-2)
            head_state = (
                head_state
                + beta[:, sequence_index, value_head].view(-1, 1, 1) * outer_product
            )
            state = torch.cat(
                (
                    state[:, :value_head],
                    head_state.unsqueeze(1),
                    state[:, value_head + 1 :],
                ),
                dim=1,
            )
            query_vector = query[:, sequence_index, query_head].float()
            output = (query_vector.unsqueeze(-2) @ head_state).squeeze(-2) * scale
            updated_values.append(output)
        outputs.append(torch.stack(updated_values, dim=1))
    return torch.stack(outputs, dim=1).to(query.dtype), state


def kda_recurrence(
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    decay: "torch.Tensor",
    beta: "torch.Tensor",
    scale: float | None = None,
    initial_state: "torch.Tensor | None" = None,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Evaluate KDA with per-key-channel decay [B,T,HV,K]."""
    require_backend()
    if decay.ndim != 4 or decay.shape[:2] != query.shape[:2]:
        raise ValueError("decay must be [B,T,HV,K]")
    if decay.shape[2] != value.shape[2] or decay.shape[3] != key.shape[3]:
        raise ValueError("decay heads and channels must match KDA state")
    return chunk_gated_delta_rule(query, key, value, decay, beta, scale, initial_state)


def sinkhorn(
    logits: "torch.Tensor", iterations: int = 20, epsilon: float = 1e-6
) -> "torch.Tensor":
    """Normalize a matrix with alternating row/column log-space iterations."""
    require_backend()
    validate_vector_input(logits)
    if logits.ndim < 2:
        raise ValueError("logits must have at least two dimensions")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    normalized = torch.softmax(logits.float(), dim=-1) + epsilon
    normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp(min=epsilon)
    for _ in range(iterations - 1):
        normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp(
            min=epsilon
        )
        normalized = normalized / normalized.sum(dim=-2, keepdim=True).clamp(
            min=epsilon
        )
    normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp(min=epsilon)
    return normalized.to(logits.dtype)


def mhc_pre_sinkhorn_premix(
    hidden_states: "torch.Tensor",
    phi: "torch.Tensor",
    alpha: "torch.Tensor",
    bias: "torch.Tensor",
    premix: "torch.Tensor",
    hc_mult: int = 4,
    iterations: int = 20,
    hc_epsilon: float = 1e-6,
    norm_epsilon: float = 1e-6,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Compute mHC coefficients and collapse the current stream with premix."""
    require_backend()
    if hc_mult <= 0:
        raise ValueError("hc_mult must be positive")
    flattened = hidden_states.flatten(-2).float()
    inv_rms = torch.rsqrt(flattened.square().mean(-1, keepdim=True) + norm_epsilon)
    mixes = torch.nn.functional.linear(flattened, phi.float()) * inv_rms
    pre_weight, post_weight, combine_weight = mixes.split(
        [hc_mult, hc_mult, hc_mult * hc_mult], dim=-1
    )
    pre_bias, post_bias, combine_bias = bias.float().split(
        [hc_mult, hc_mult, hc_mult * hc_mult], dim=-1
    )
    pre_scale, post_scale, combine_scale = alpha.float().unbind(0)
    pre = torch.sigmoid(pre_weight * pre_scale + pre_bias) + hc_epsilon
    post = 2 * torch.sigmoid(post_weight * post_scale + post_bias)
    combine_logits = combine_weight.view(*combine_weight.shape[:-1], hc_mult, hc_mult)
    combine_logits = combine_logits * combine_scale + combine_bias.view(
        hc_mult, hc_mult
    )
    combine = torch.softmax(combine_logits, dim=-1) + hc_epsilon
    combine = combine / (combine.sum(dim=-2, keepdim=True) + hc_epsilon)
    for _ in range(iterations - 1):
        combine = combine / (combine.sum(dim=-1, keepdim=True) + hc_epsilon)
        combine = combine / (combine.sum(dim=-2, keepdim=True) + hc_epsilon)
    collapsed = (premix.float().unsqueeze(-1) * hidden_states.float()).sum(-2)
    return (
        collapsed.to(hidden_states.dtype),
        post.to(hidden_states.dtype),
        combine.to(hidden_states.dtype),
        pre.to(hidden_states.dtype),
    )


def mhc_post(
    hidden_states: "torch.Tensor",
    residual: "torch.Tensor",
    post: "torch.Tensor",
    combine: "torch.Tensor",
) -> "torch.Tensor":
    """Apply mHC output and residual mixtures with FP32 coefficients."""
    require_backend()
    mixed = (combine.float().unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(-3)
    output = post.float().unsqueeze(-1) * hidden_states.float().unsqueeze(-2) + mixed
    return output.to(hidden_states.dtype)


def engram_gate(
    hidden_states: "torch.Tensor",
    kv: "torch.Tensor",
    weight_xk_fused: "torch.Tensor",
    weight_value: "torch.Tensor | None" = None,
    epsilon: float = 1e-6,
    clamp_value: float = 1e-6,
) -> "torch.Tensor":
    """Apply RMS-normalized signed-root Engram gating."""
    require_backend()
    validate_vector_input(hidden_states)
    validate_vector_input(kv)
    if hidden_states.ndim != 3 or kv.ndim != 3:
        raise ValueError("hidden_states must be [N,H,D] and kv must be [N,H+1,D]")
    streams, hidden_size = hidden_states.shape[1], hidden_states.shape[-1]
    if kv.shape != (hidden_states.shape[0], streams + 1, hidden_size):
        raise ValueError("kv must contain one key per stream and one shared value")
    if weight_xk_fused.shape != hidden_states.shape[1:]:
        raise ValueError("weight_xk_fused must be [H,D]")
    hidden_float = hidden_states.float()
    key_float = kv[:, :streams].float()
    value = kv[:, streams].float()
    reciprocal_x = torch.rsqrt(hidden_float.square().mean(-1, keepdim=True) + epsilon)
    reciprocal_key = torch.rsqrt(key_float.square().mean(-1, keepdim=True) + epsilon)
    raw_dot = (hidden_float * weight_xk_fused.float() * key_float).sum(-1)
    normalized_dot = raw_dot * reciprocal_x.squeeze(-1) * reciprocal_key.squeeze(-1)
    normalized_dot *= hidden_size**-0.5
    signed_root = (
        normalized_dot.sign() * normalized_dot.abs().clamp(min=clamp_value).sqrt()
    )
    gate = torch.sigmoid(signed_root).unsqueeze(-1)
    if weight_value is not None:
        reciprocal_value = torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon)
        value = value * reciprocal_value * weight_value.float()
    return (hidden_float + gate * value.unsqueeze(1)).to(hidden_states.dtype)
