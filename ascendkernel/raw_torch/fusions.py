"""Composable eager references for residual, projection and routing fusions."""

from typing import Literal

import torch
import torch.nn.functional as functional

from ascendkernel.raw_torch.attention import attention, rotary_position_embedding
from ascendkernel.raw_torch.experts import combine_tokens, permute_tokens
from ascendkernel.raw_torch.primitives import add_layer_norm, dropout, exact_gelu
from ascendkernel.raw_torch.quantization import quantize
from ascendkernel.raw_torch.training import moe_topk_route
from ascendkernel.raw_torch.vector import (
    add_rms_norm,
    rms_norm,
    swiglu,
    validate_inputs,
)


def bias_dropout_add(
    states: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor,
    uniform: torch.Tensor,
    probability: float,
) -> torch.Tensor:
    """Bias [...,D] by [D] before applying the explicit dropout mask."""
    validate_inputs(states, bias, residual)
    if bias.shape != states.shape[-1:] or residual.shape != states.shape:
        raise ValueError("incompatible bias or residual")
    return dropout(states + bias, uniform, probability) + residual


def dropout_add_norm(
    states: torch.Tensor,
    uniform: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    probability: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized and summed outputs, choosing RMSNorm without bias."""
    masked = dropout(states, uniform, probability)
    if bias is None:
        return add_rms_norm(masked, residual, weight)
    return add_layer_norm(masked, residual, weight, bias)


def add_rms_norm_quant(
    states: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return INT8 codes, row scales and the rounded residual sum."""
    normalized, total = add_rms_norm(states, residual, weight)
    codes, scales = quantize(normalized)
    return codes, scales, total


def qk_norm(
    query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply independent [2,D] scale rows to Q and K."""
    if weights.shape != (2, query.size(-1)):
        raise ValueError("expected Q and K weights [2,D]")
    return rms_norm(query, weights[0]), rms_norm(key, weights[1])


def qk_rope(
    query: torch.Tensor, key: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate Q and K with shared sequence tables."""
    return rotary_position_embedding(query, cosine, sine), rotary_position_embedding(
        key, cosine, sine
    )


def gemm_epilogue(
    left: torch.Tensor,
    right: torch.Tensor,
    addend: torch.Tensor | None = None,
    *,
    activation: Literal["gelu", "silu", "swiglu"] | None = None,
) -> torch.Tensor:
    """FP32 [M,K] by [K,N] with optional bias or residual and activation."""
    validate_inputs(left, right)
    if left.ndim != 2 or right.ndim != 2 or left.size(-1) != right.size(0):
        raise ValueError("incompatible matrices")
    product = left.float() @ right.float()
    if addend is not None:
        if addend.shape not in (product.shape, product.shape[-1:]):
            raise ValueError("expected a bias vector or matching residual")
        product = product + addend.float()
    if activation is None:
        return product
    if activation == "gelu":
        return exact_gelu(product)
    if activation == "silu":
        return functional.silu(product)
    if activation == "swiglu":
        return swiglu(product)
    raise ValueError("unsupported epilogue activation")


def router(
    states: torch.Tensor, weight: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project [T,D] by [D,E] and select unnormalized expert probabilities."""
    return moe_topk_route(states.float() @ weight.float(), topk)


def grouped_gemm_swiglu(
    states: torch.Tensor, up: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Produce FP32 [T*K,F] activations in stable expert order."""
    packed, order = permute_tokens(states, indices)
    matrices = up.index_select(0, indices.flatten().index_select(0, order))
    return swiglu(torch.bmm(packed.float()[:, None], matrices.float()).squeeze(1))


def grouped_gemm_combine(
    activated: torch.Tensor,
    down: torch.Tensor,
    indices: torch.Tensor,
    order: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Project packed activations and restore [T,D] outputs by weighted sum."""
    matrices = down.index_select(0, indices.flatten().index_select(0, order))
    result = torch.bmm(activated.float()[:, None], matrices.float()).squeeze(1)
    return combine_tokens(result, order, weights)


@torch.enable_grad()
def swiglu_backward(packed: torch.Tensor, upstream: torch.Tensor) -> torch.Tensor:
    states = packed.detach().requires_grad_()
    return torch.autograd.grad(swiglu(states), states, upstream)[0]


@torch.enable_grad()
def attention_backward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, upstream: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    inputs = tuple(t.detach().requires_grad_() for t in (q, k, v))
    return torch.autograd.grad(attention(*inputs), inputs, upstream)
