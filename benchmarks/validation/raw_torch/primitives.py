"""CPU FP64 references for tensor operations, projections and vector fusions."""

from collections.abc import Iterator
from functools import partial

import torch
import torch.nn.functional as functional

from ascendkernel.raw_torch import fusions, primitives, vector
from benchmarks.validation.raw_torch import BaselineCase
from benchmarks.validation.raw_torch.examples import Examples


def tensor_cases(examples: Examples) -> Iterator[BaselineCase]:
    make, sample = examples.case, examples.sample
    rows, width = (7, 19) if examples.boundary else (128, 256)
    states = sample(rows, width)
    other = sample(rows, width)
    x, y = states.double(), other.double()
    positive = states.abs() + 1
    p = positive.double()
    for name, operation, reference in (
        ("relu", torch.relu, x.clamp_min(0)),
        (
            "squared_relu",
            lambda z: z.float().relu().square().to(z.dtype),
            x.clamp_min(0) ** 2,
        ),
        ("gelu", primitives.exact_gelu, functional.gelu(x)),
        (
            "gelu_tanh",
            lambda z: functional.gelu(z.float(), approximate="tanh").to(z.dtype),
            functional.gelu(x, approximate="tanh"),
        ),
        ("silu", lambda z: functional.silu(z.float()).to(z.dtype), x * x.sigmoid()),
        ("sigmoid", torch.sigmoid, x.sigmoid()),
        ("tanh", torch.tanh, x.tanh()),
        ("exp", torch.exp, x.exp()),
        ("sin", torch.sin, x.sin()),
        ("cos", torch.cos, x.cos()),
        ("pow", lambda z: z**2, x.square()),
        ("clamp", lambda z: z.clamp(-0.25, 0.25), x.clamp(-0.25, 0.25)),
        ("cast", lambda z: z.float(), states.float()),
        ("log_softmax", lambda z: z.float().log_softmax(-1), x.log_softmax(-1).float()),
        ("logsumexp", lambda z: z.float().logsumexp(-1), x.exp().sum(-1).log().float()),
        (
            "online_softmax",
            partial(primitives.online_softmax, chunk_size=16),
            x.softmax(-1),
        ),
        ("mean", lambda z: z.float().mean(-1), x.mean(-1).float()),
        ("norm", lambda z: z.float().norm(dim=-1), x.square().sum(-1).sqrt().float()),
        ("max", lambda z: z.amax(-1), x.max(-1).values),
        ("min", lambda z: z.amin(-1), x.min(-1).values),
        ("argmax", lambda z: z.argmax(-1), x.argmax(-1)),
        ("argmin", lambda z: z.argmin(-1), x.argmin(-1)),
        ("topk", lambda z: z.topk(3, -1).values, x.sort(descending=True).values[:, :3]),
        ("cumsum", lambda z: z.float().cumsum(-1), x.cumsum(-1).float()),
        (
            "scan_exclusive",
            lambda z: functional.pad(z.float().cumsum(-1)[..., :-1], (1, 0)),
            (x.cumsum(-1) - x).float(),
        ),
        ("reshape", lambda z: z.reshape(-1), states.flatten()),
        ("transpose", lambda z: z.T, states.mT),
        ("contiguous", lambda z: z.T.contiguous(), states.mT),
        (
            "split",
            lambda z: z.chunk(2, 1),
            (states[:, : (width + 1) // 2], states[:, (width + 1) // 2 :]),
        ),
    ):
        yield make(name, operation, (states,), reference)
    for name, operation, reference in (
        ("log", torch.log, p.log()),
        ("sqrt", torch.sqrt, p.sqrt()),
        ("rsqrt", torch.rsqrt, p.rsqrt()),
    ):
        yield make(name, operation, (positive,), reference)
    for name, operation, reference in (
        ("add", torch.add, x + y),
        ("sub", torch.sub, x - y),
        ("mul", torch.mul, x * y),
        ("equal", torch.eq, x == y),
        ("greater", torch.gt, x > y),
        ("less", torch.lt, x < y),
        ("concat", lambda a, b: torch.cat((a, b), 1), torch.hstack((x, y))),
    ):
        yield make(name, operation, (states, other), reference)
    yield make("div", torch.div, (states, positive), x / p)
    yield make(
        "where", torch.where, (states > 0, states, other), torch.where(x > 0, x, y)
    )
    yield make(
        "masked_fill", lambda a, m: a.masked_fill(m, 0), (states, states < 0), x.relu()
    )
    integers = torch.int32 if states.dtype == torch.float32 else torch.int16
    yield make("bitcast", lambda z: z.view(integers), (states,), states.view(integers))
    factors = (1 + states.float() / 16).to(states.dtype)
    yield make(
        "prod",
        lambda z: z.float().prod(-1),
        (factors,),
        factors.double().prod(-1).float(),
    )
    yield make(
        "cumprod",
        lambda z: z.float().cumprod(-1),
        (factors,),
        factors.double().cumprod(-1).float(),
    )
    groups = sample(rows, 4, width)
    yield make("permute", lambda z: z.permute(1, 2, 0), (groups,), groups.movedim(0, 2))
    yield make(
        "group_norm",
        lambda z: functional.group_norm(z.float(), 2).to(z.dtype),
        (groups,),
        functional.group_norm(groups.double(), 2),
    )
    order = torch.arange(rows).remainder(3)
    indices = order[:, None].expand(-1, width).contiguous()
    yield make(
        "scatter_add",
        lambda z, i: z.float().new_zeros((3, width)).scatter_add(0, i, z.float()),
        (states, indices),
        torch.stack([x[i::3].sum(0) for i in range(3)]).float(),
    )
    tokens = torch.randint(rows, (rows, 3), generator=examples.generator)
    yield make(
        "embedding_bag",
        lambda z, i: z.float()[i].mean(1).to(z.dtype),
        (states, tokens),
        functional.embedding_bag(tokens, x),
    )
    draws = torch.rand(rows, width, 2, generator=examples.generator).clamp(
        1e-5, 0.99999
    )
    uniform = draws[..., 0].contiguous()
    yield make(
        "uniform", lambda z: 2 * z - 1, (uniform,), (2 * uniform.double() - 1).float()
    )
    yield make(
        "normal",
        primitives.normal_from_uniform,
        (draws,),
        (
            (-2 * uniform.double().log()).sqrt()
            * (draws[..., 1].double() * 2 * torch.pi).cos()
        ).float(),
    )
    yield make("bernoulli", lambda z: z < 0.75, (uniform,), uniform < 0.75)
    kept = uniform >= 0.25
    yield make(
        "dropout",
        partial(primitives.dropout, probability=0.25),
        (states, uniform),
        x * kept / 0.75,
    )
    weight = sample(width)
    bias = sample(width)
    yield make(
        "gemma_rms_norm",
        primitives.gemma_rms_norm,
        (states, weight),
        functional.rms_norm(x, (width,), 1 + weight.double(), 1e-6),
    )
    summed = x + y
    yield make(
        "add_layer_norm",
        primitives.add_layer_norm,
        (states, other, weight, bias),
        (
            functional.layer_norm(summed, (width,), weight.double(), bias.double()),
            summed,
        ),
    )
    rounded = (states + bias).double()
    yield make(
        "bias_dropout_add",
        partial(fusions.bias_dropout_add, probability=0.25),
        (states, bias, other, uniform),
        (rounded * kept / 0.75).to(states.dtype).double() + y,
    )
    residual = (x * kept / 0.75).to(states.dtype).double() + y
    yield make(
        "dropout_add_norm",
        partial(fusions.dropout_add_norm, probability=0.25),
        (states, uniform, other, weight, bias),
        (
            functional.layer_norm(residual, (width,), weight.double(), bias.double()),
            residual,
        ),
    )
    slopes = sample(4)
    positions = torch.arange(rows)
    offsets = positions - positions[-3:, None]
    yield make(
        "alibi",
        partial(primitives.alibi, query_length=3, key_length=rows),
        (slopes,),
        -slopes.double()[:, None, None] * offsets.abs(),
    )
    table = sample(9, 4)
    yield make(
        "relative_position_bias",
        partial(primitives.relative_position_bias, query_length=3, key_length=rows),
        (table,),
        table.T[:, (offsets + 4).clamp(0, 8)],
    )


def fusion_cases(examples: Examples) -> Iterator[BaselineCase]:
    make, sample = examples.case, examples.sample
    rows, width = (7, 18) if examples.boundary else (128, 128)
    states = sample(rows, width)
    x = states.double()
    matrix = sample(width, width)
    other = sample(rows, width)
    bias = sample(width)
    product = x @ matrix.double()
    yield make("small_m_gemm", torch.mm, (states[:1], matrix), product[:1])
    yield make(
        "split_k_gemm",
        partial(primitives.split_k_gemm, parts=5),
        (states, matrix),
        product,
    )
    batch = sample(3, width, rows)
    yield make(
        "strided_bmm",
        lambda a, b: a.transpose(1, 2).bmm(b),
        (batch, matrix.expand(3, -1, -1).contiguous()),
        torch.einsum("bkr,kn->brn", batch.double(), matrix.double()),
    )
    for size in (1, 8):
        count = (width + size - 1) // size
        blocks = torch.rand(count, count, generator=examples.generator) > 0.5
        positions = torch.arange(width) // size
        pattern = blocks[positions[:, None], positions]
        yield make(
            "sparse_gemm" if size == 1 else "block_sparse_gemm",
            partial(primitives.block_sparse_gemm, block_size=size),
            (states, matrix, blocks),
            x @ (matrix.double() * pattern),
        )
    yield make(
        "gemm_bias",
        fusions.gemm_epilogue,
        (states, matrix, bias),
        (product + bias.double()).float(),
    )
    yield make(
        "gemm_gelu",
        partial(fusions.gemm_epilogue, activation="gelu"),
        (states, matrix),
        functional.gelu(product).float(),
    )
    yield make(
        "gemm_silu",
        partial(fusions.gemm_epilogue, activation="silu"),
        (states, matrix),
        functional.silu(product).float(),
    )
    yield make(
        "gemm_residual",
        fusions.gemm_epilogue,
        (states, matrix, other),
        (product + other.double()).float(),
    )
    yield make(
        "norm_gemm",
        lambda a, b: vector.rms_norm(a.float()) @ b.float(),
        (states, matrix),
        (functional.rms_norm(x, (width,), eps=1e-6) @ matrix.double()).float(),
    )
    yield make(
        "cast_transpose", lambda z: z.float().T.contiguous(), (states,), x.T.float()
    )
    projected = sample(width // 2, width)
    third = sample(width // 2, width)
    yield make(
        "qkv_projection",
        primitives.projections,
        (states, matrix, projected, third),
        tuple(x @ w.double().T for w in (matrix, projected, third)),
    )
    yield make(
        "gate_up_projection",
        primitives.projections,
        (states, projected, third),
        tuple(x @ w.double().T for w in (projected, third)),
    )
    value, gate = product.chunk(2, -1)
    yield make(
        "gemm_swiglu",
        partial(fusions.gemm_epilogue, activation="swiglu"),
        (states, matrix),
        (value * functional.silu(gate)).float(),
    )
    packed = sample(rows, 2 * width)
    reference = packed.double().requires_grad_()
    with torch.enable_grad():
        value, gate = reference.chunk(2, -1)
        gradient = torch.autograd.grad(value * functional.silu(gate), reference, x)[0]
    yield make(
        "swiglu_backward",
        fusions.swiglu_backward,
        (packed, states),
        gradient,
        direction="backward",
    )
    q, k, v, upstream = (sample(1, rows, 2, 16) for _ in range(4))
    weights = sample(2, 16)
    yield make(
        "qk_norm",
        fusions.qk_norm,
        (q, k, weights),
        tuple(
            functional.rms_norm(t.double(), (16,), w.double(), 1e-6)
            for t, w in zip((q, k), weights, strict=True)
        ),
    )
    angles = sample(rows, 8).float()
    cosine, sine = (f(angles).repeat(1, 2).to(q.dtype) for f in (torch.cos, torch.sin))
    pairs = []
    for tensor in (q, k):
        a, b = tensor.double().chunk(2, -1)
        rotation = torch.complex(cosine[:, :8].double(), sine[:, :8].double())
        rotated = torch.complex(a, b) * rotation[None, :, None, :]
        pairs.append(torch.cat((rotated.real, rotated.imag), -1))
    yield make(
        "qk_rope",
        fusions.qk_rope,
        (q, k, cosine, sine),
        tuple(pairs),
    )
    with torch.enable_grad():
        inputs = tuple(t.double().requires_grad_() for t in (q, k, v))
        context = functional.scaled_dot_product_attention(
            *(t.transpose(1, 2) for t in inputs)
        ).transpose(1, 2)
        gradients = torch.autograd.grad(context, inputs, upstream.double())
    yield make(
        "attention_backward",
        fusions.attention_backward,
        (q, k, v, upstream),
        gradients,
        direction="backward",
    )
