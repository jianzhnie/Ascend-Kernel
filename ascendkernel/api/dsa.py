"""Differentiable DSA Score-TopK and Sparse MLA composition contracts."""

from typing import Literal

import torch

from ascendkernel.api.deep_select import deep_select_topk, select_topk_indices
from ascendkernel.triton.sparse_attention import lightning_indexer_score, sparse_mla


def lightning_indexer_score_topk(
    query: torch.Tensor,
    pool_keys: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    scale: float | None = None,
    backend: Literal["reference", "cann", "native"] = "native",
    block_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stable TopK indexer scores and indices with fixed-index gradients.

    CANN and Native explicitly compose the score and selection kernels; this is
    not a single-kernel fusion contract.
    """
    if query.ndim != 4 or pool_keys.ndim != 3 or weights.ndim != 3:
        raise ValueError("query must be [B,S,H,D], keys [B,P,D], weights [B,S,H]")
    if query.shape[:2] != weights.shape[:2] or query.shape[2] != weights.shape[2]:
        raise ValueError("weights must match query batch, sequence, and heads")
    if pool_keys.shape[0] != query.shape[0] or pool_keys.shape[-1] != query.shape[-1]:
        raise ValueError("pool_keys must match query batch and head dimension")
    if query.dtype != pool_keys.dtype or query.dtype != weights.dtype:
        raise ValueError("query, pool_keys, and weights must share dtype")
    if not 1 <= topk <= pool_keys.shape[1]:
        raise ValueError("topk must be in [1, pool_length]")
    if backend == "reference":
        if query.device.type != "cpu":
            raise ValueError("Reference Score-TopK requires CPU tensors")
        scale = query.shape[-1] ** -0.5 if scale is None else scale
        head_scores = torch.einsum("bshd,bpd->bhsp", query.double(), pool_keys.double())
        weighted_scores = head_scores.clamp(min=0) * scale
        weighted_scores = weighted_scores * weights.double().permute(0, 2, 1).unsqueeze(
            -1
        )
        scores = weighted_scores.sum(dim=1)
        flat_scores = scores.reshape(-1, scores.shape[-1])
        values = []
        indices = []
        for row_scores in flat_scores:
            row_indices = select_topk_indices(row_scores, topk, None)
            indices.append(row_indices)
            values.append(row_scores.index_select(0, row_indices))
        return (
            torch.stack(values).reshape(*scores.shape[:2], topk),
            torch.stack(indices).reshape(*scores.shape[:2], topk),
        )
    if backend not in ("cann", "native"):
        raise ValueError("backend must be reference, cann, or native")
    scores = lightning_indexer_score(query, pool_keys, weights, scale)
    flat_scores = scores.reshape(-1, scores.shape[-1])
    values, indices = deep_select_topk(
        flat_scores,
        topk,
        sorted=True,
        indices_type=torch.int64,
        backend=backend,
        block_size=block_size,
    )
    return (
        values.reshape(*scores.shape[:2], topk),
        indices.reshape(*scores.shape[:2], topk),
    )


def lightning_indexer_sparse_mla(
    query: torch.Tensor,
    latent_key: torch.Tensor,
    latent_value: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    scale: float | None = None,
    backend: Literal["reference", "cann", "native"] = "native",
    block_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply Score-TopK-Sparse MLA and retain selected scores for indexer loss."""
    selected_scores, indices = lightning_indexer_score_topk(
        query, latent_key.squeeze(2), weights, topk, scale, backend, block_size
    )
    if backend != "reference":
        output = sparse_mla(query, latent_key, latent_value, indices, scale)
        return output, selected_scores, indices
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    output_batches = []
    for batch_index in range(query.shape[0]):
        output_rows = []
        for query_index in range(query.shape[1]):
            selected_indices = indices[batch_index, query_index]
            selected_key = (
                latent_key[batch_index, :, 0].double().index_select(0, selected_indices)
            )
            selected_value = (
                latent_value[batch_index, :, 0]
                .double()
                .index_select(0, selected_indices)
            )
            scores = query[batch_index, query_index].double() @ selected_key.T
            probabilities = torch.softmax(scores * scale, dim=-1)
            output_rows.append(probabilities @ selected_value)
        output_batches.append(torch.stack(output_rows))
    return torch.stack(output_batches), selected_scores, indices
