"""Dense CPU SDPA oracles for sparse, paged and streaming attention."""

from collections.abc import Iterator
from functools import partial

import torch
import torch.nn.functional as functional

from ascendkernel.raw_torch import cache, sampling, sparse
from ascendkernel.raw_torch.attention import attention
from benchmarks.validation.raw_torch import BaselineCase
from benchmarks.validation.raw_torch.examples import Examples
from benchmarks.validation.raw_torch.quantization import row_codes


def sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    repeats = query.size(2) // key.size(2)
    keys = key.double().repeat_interleave(repeats, 2)
    values = value.double().repeat_interleave(repeats, 2)
    return functional.scaled_dot_product_attention(
        query.double().transpose(1, 2),
        keys.transpose(1, 2),
        values.transpose(1, 2),
        attn_mask=mask,
    ).transpose(1, 2)


def sparse_cases(examples: Examples) -> Iterator[BaselineCase]:
    sample, make = examples.sample, examples.case
    length, width = (7, 10) if examples.boundary else (64, 32)
    q = sample(2, length, 2, width)
    k = sample(2, length, 1, width)
    v = sample(2, length, 1, width)
    positions = torch.arange(length)
    delta = positions[:, None] - positions
    for name, prefix in (("sliding_window", 0), ("global_local", 2)):
        mask = (delta >= 0) & ((delta < 4) | (positions < prefix))

        def window(
            a: torch.Tensor,
            b: torch.Tensor,
            c: torch.Tensor,
            global_tokens: int = prefix,
        ) -> torch.Tensor:
            valid = sparse.window_mask(length, 4, global_tokens, a.device)
            return attention(a, b, c, attention_mask=valid.expand(2, -1, -1))

        yield make(name, window, (q, k, v), sdpa(q, k, v, mask))
    blocks = torch.eye((length + 3) // 4, dtype=torch.bool)
    block_indices = positions // 4
    same = block_indices[:, None] == block_indices
    yield make(
        "block_sparse_attention",
        lambda a, b, c, m: attention(
            a, b, c, attention_mask=sparse.block_mask(m, 4, length).expand(2, -1, -1)
        ),
        (q, k, v, blocks),
        sdpa(q, k, v, same),
    )
    parents = torch.tensor([-1, 0, 0, 1, 1, 2, 5])
    tree = torch.zeros(7, 7, dtype=torch.bool)
    for i in range(7):
        j = i
        while j >= 0:
            tree[i, j] = True
            j = int(parents[j])
    yield make(
        "tree_attention",
        lambda a, b, c, p: attention(
            a, b, c, attention_mask=sampling.tree_mask(p).expand(2, -1, -1)
        ),
        (q[:, :7], k[:, :7], v[:, :7], parents),
        sdpa(q[:, :7], k[:, :7], v[:, :7], tree),
    )
    weights = sample(2, length, 2).abs()
    scores = torch.einsum("bqhd,bkd->bqhk", q.double(), k.squeeze(2).double()).relu()
    ranking = (scores * weights.double().unsqueeze(-1)).sum(2)
    indices = ranking.sort(descending=True, stable=True).indices[:, :, :3].contiguous()
    yield make(
        "lightning_indexer",
        partial(sparse.lightning_indexer, topk=3),
        (q, k.squeeze(2), weights),
        (ranking.float(), indices),
    )
    yield make(
        "sparse_kv_gather",
        sparse.sparse_gather,
        (k, indices),
        torch.stack([keys[ids] for keys, ids in zip(k, indices, strict=True)]),
    )
    selected = torch.zeros_like(ranking, dtype=torch.bool).scatter(2, indices, True)
    expected = sdpa(q, k, v, selected[:, None])
    yield make(
        "sparse_attention", sparse.sparse_attention, (q, k, v, indices), expected
    )
    yield make(
        "dsa",
        lambda a, b, c, w: sparse.sparse_attention(
            a, b, c, sparse.lightning_indexer(a, b.squeeze(2), w, 3)[1]
        ),
        (q, k, v, weights),
        expected,
    )
    latent = sample(2, length, 6)
    up = sample(2, 6, width * 2 - 4)
    position = sample(2, length, 4)
    projections = torch.stack(
        [latent.double() @ matrix.double() for matrix in up], 2
    ).to(q.dtype)
    content, values = projections.split((width - 4, width), -1)
    keys = torch.cat((content, position.unsqueeze(2).repeat(1, 1, 2, 1)), -1)
    yield make(
        "mla",
        sparse.latent_attention,
        (q, latent, up, position),
        sdpa(q, keys, values, delta >= 0),
    )
    yield make(
        "sparse_mla",
        sparse.latent_attention,
        (q, latent, up, position, indices),
        sdpa(q, keys, values, selected[:, None]),
    )
    last = q[:, -1:].contiguous()
    gates = sample(2, 1, 2, 3).sigmoid()
    compressed = [
        torch.stack(
            [part.double().mean(1) for part in t.split(3, 1) if part.size(1) == 3], 1
        ).to(q.dtype)
        for t in (k, v)
    ]
    branches = [
        sdpa(last, *compressed),
        expected[:, -1:],
        sdpa(last, k[:, -3:], v[:, -3:]),
    ]
    mixed = sum(
        branch.to(q.dtype).double() * gates[..., i, None].double()
        for i, branch in enumerate(branches)
    )
    yield make(
        "native_sparse_attention",
        partial(sparse.native_sparse_attention, block_size=3),
        (last, k, v, indices[:, -1:], gates),
        mixed,
    )
    yield make(
        "split_kv_decode",
        lambda a, b, c: sparse.merge_attention(a, b.split(5, 1), c.split(5, 1)),
        (last, k, v),
        sdpa(last, k, v),
    )
    reconstructed = []
    for tensor in (k, v):
        codes, scale = row_codes(tensor)
        reconstructed.append(codes.float() * scale)
    yield make(
        "quantized_attention",
        cache.quantized_attention,
        (last, k, v),
        sdpa(last, *reconstructed),
    )


def cache_cases(examples: Examples) -> Iterator[BaselineCase]:
    sample, make = examples.sample, examples.case
    size, width = (3, 10) if examples.boundary else (16, 64)
    table = torch.tensor([[2, 0, 4], [5, 1, 3]])
    keys = sample(6, size, 1, width)
    values = sample(6, size, 1, width)
    positions = torch.arange(3 * size).repeat(2, 1)
    slots = torch.stack(
        [
            torch.cat([torch.arange(page * size, (page + 1) * size) for page in row])
            for row in table
        ]
    )
    yield make(
        "block_table_lookup",
        partial(cache.physical_slots, page_size=size),
        (table, positions),
        slots,
    )
    ordered = keys[table].flatten(1, 2)
    yield make("paged_gather", cache.cache_gather, (keys, slots), ordered)
    lengths = torch.tensor([3 * size - 1, size + 1])
    query = sample(2, 1, 2, width)
    reference = torch.cat(
        [
            sdpa(
                query[i : i + 1],
                ordered[i : i + 1, :n],
                values[table[i]].flatten(0, 1)[None, :n],
            )
            for i, n in enumerate(lengths.tolist())
        ]
    )
    yield make(
        "paged_attention",
        cache.paged_attention,
        (query, keys, values, table, lengths),
        reference,
    )
    source = torch.tensor([0, 1])
    destination = torch.tensor([3, 4])
    yield make(
        "block_copy",
        cache.move_blocks,
        (keys, source, destination),
        keys[[0, 1, 2, 0, 1, 5]],
    )
    yield make(
        "block_swap",
        partial(cache.move_blocks, swap=True),
        (keys, source, destination),
        keys[[3, 4, 2, 0, 1, 5]],
    )
    prefix = positions.clone()
    prefix[1, size + 1] = -1
    yield make(
        "prefix_cache",
        partial(cache.prefix_lengths, page_size=size),
        (prefix, positions),
        torch.tensor([[3 * size, 3 * size], [size, size]]),
    )
    append = slots[:, size - 1 : size + 1].contiguous()
    q = sample(2, 2, 2, width)
    k, v = sample(2, 2, 1, width), sample(2, 2, 1, width)
    updated = keys.clone()
    updated.flatten(0, 1)[append] = k
    yield make("cache_write", cache.cache_write, (keys, append, k), updated)
    yield make(
        "cache_append",
        lambda a, t, p, z: cache.cache_write(a, cache.physical_slots(t, p, size), z),
        (keys, table, positions[:, size - 1 : size + 1], k),
        updated,
    )
    compressed = keys.squeeze(2)
    yield make(
        "mla_cache",
        cache.cache_write,
        (compressed, append, k.squeeze(2)),
        updated.squeeze(2),
    )
    new_values = values.clone()
    new_values.flatten(0, 1)[append] = v
    angles = sample(2, width // 2).float()
    cosine, sine = (f(angles).repeat(1, 2).to(k.dtype) for f in (torch.cos, torch.sin))
    scales = sample(2, width)
    for normalized in (False, True):
        outputs = []
        for tensor, scale in zip((q, k), scales, strict=True):
            z = tensor.double()
            if normalized:
                z = (
                    functional.rms_norm(z, (width,), scale.double(), 1e-6)
                    .to(q.dtype)
                    .double()
                )
            a, b = z.chunk(2, -1)
            rotated = (
                z * cosine.double()[None, :, None, :]
                + torch.cat((-b, a), -1) * sine.double()[None, :, None, :]
            )
            outputs.append(rotated)
        rotated_keys = keys.clone()
        rotated_keys.flatten(0, 1)[append] = outputs[1].to(keys.dtype)
        inputs = (q, k, v, cosine, sine, keys, values, append)
        expected = (outputs[0], rotated_keys, new_values)
        if normalized:
            yield make(
                "qk_norm_rope_cache",
                lambda a, b, c, d, e, f, g, h, w: cache.rotary_cache_update(
                    a, b, c, d, e, f, g, h, (w[0], w[1])
                ),
                (*inputs, scales),
                expected,
            )
        else:
            yield make("rope_cache", cache.rotary_cache_update, inputs, expected)
