"""Seeded eager cases with independent CPU FP64 oracles for rounded inputs."""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as functional

from ascendkernel import raw_torch
from benchmarks.validation.comparator import ComparisonMetrics, compare_tensors
from benchmarks.validation.timing import BenchmarkOperation


@dataclass(frozen=True)
class BaselineCase:
    name: str
    inputs: tuple[torch.Tensor, ...]
    operation: BenchmarkOperation
    reference: torch.Tensor | tuple[torch.Tensor, ...]
    output_dtypes: tuple[torch.dtype, ...] = ()
    direction: str = "forward"


def check_outputs(case: BaselineCase) -> list[ComparisonMetrics]:
    """Verify every output before timing, including exact discrete indices."""
    result = case.operation()
    outputs = result if isinstance(result, tuple) else (result,)
    expected = case.reference
    references = expected if isinstance(expected, tuple) else (expected,)
    device = case.inputs[0].device
    if device.type == "npu":
        torch.npu.synchronize(device)
    input_dtype = next(
        (t.dtype for t in case.inputs if t.is_floating_point()), case.inputs[0].dtype
    )
    fp32_outputs = {
        "sum",
        "cross_entropy",
        "linear_cross_entropy",
        "selective_log_softmax",
    }
    result_dtype = torch.float32 if case.name in fp32_outputs else input_dtype
    metrics = []
    expected_dtypes = case.output_dtypes or tuple(
        result_dtype if reference.is_floating_point() else reference.dtype
        for reference in references
    )
    for output, reference, dtype in zip(
        outputs, references, expected_dtypes, strict=True
    ):
        if output.dtype != dtype or output.device != device:
            raise AssertionError(f"{case.name} expected {dtype} on {device}")
        actual = output.detach().cpu()
        comparison = compare_tensors(actual, reference)
        if not reference.is_floating_point() or case.name in {
            "gather",
            "scatter",
            "embedding",
            "transpose_copy",
        }:
            torch.testing.assert_close(
                actual,
                reference.to(dtype),
                rtol=0,
                atol=0,
                msg=lambda message: f"{case.name}: {message}",
            )
        else:
            # Budget one output epsilon for rounding and FP32 reduction error.
            tolerance = max(torch.finfo(dtype).eps, 2e-5)
            if (
                not comparison.finite_mask_matches
                or not comparison.relative_l2 <= tolerance
            ):
                raise AssertionError(
                    f"{case.name} {dtype} exceeds {tolerance}: {comparison}"
                )
        metrics.append(comparison)
    return metrics


def baseline_cases(
    device: torch.device, dtype: torch.dtype, seed: int, *, boundary: bool
) -> Iterator[BaselineCase]:
    """Build fixed small or representative cases without reading device results."""
    generator = torch.Generator().manual_seed(seed)
    rows, width = (17, 67) if boundary else (256, 512)

    def sample(*shape: int) -> tuple[torch.Tensor, torch.Tensor]:
        rounded = torch.randn(shape, generator=generator).to(dtype)
        return rounded.to(device), rounded.double()

    states, states64 = sample(rows, width)
    residual, residual64 = sample(rows, width)
    weight, weight64 = sample(width)
    bias, bias64 = sample(width)
    matrix, matrix64 = sample(width, width)
    yield BaselineCase(
        "gemm",
        (states, matrix),
        partial(raw_torch.gemm, states, matrix),
        states64 @ matrix64,
    )
    yield BaselineCase(
        "gemv",
        (states, weight),
        partial(raw_torch.gemv, states, weight),
        states64 @ weight64,
    )
    yield BaselineCase(
        "linear",
        (states, matrix, bias),
        partial(raw_torch.linear, states, matrix, bias),
        states64 @ matrix64.T + bias64,
    )
    batch, batch64 = sample(3, rows, width)
    experts, experts64 = sample(3, width, width // 2)
    yield BaselineCase(
        "bmm",
        (batch, experts),
        partial(raw_torch.bmm, batch, experts),
        torch.einsum("bmk,bkn->bmn", batch64, experts64),
    )
    counts = torch.tensor([1, 0, rows - 1])
    yield BaselineCase(
        "grouped_gemm",
        (states, experts, counts),
        partial(raw_torch.grouped_gemm, states, experts, counts),
        torch.cat((states64[:1] @ experts64[0], states64[1:] @ experts64[2])),
    )
    yield BaselineCase(
        "rms_norm",
        (states, weight),
        partial(raw_torch.rms_norm, states, weight),
        functional.rms_norm(states64, (width,), weight64, eps=1e-6),
    )
    summed = states64 + residual64
    yield BaselineCase(
        "add_rms_norm",
        (states, residual, weight),
        partial(raw_torch.add_rms_norm, states, residual, weight),
        (functional.rms_norm(summed, (width,), weight64, eps=1e-6), summed),
    )
    yield BaselineCase(
        "l2_norm",
        (states,),
        partial(raw_torch.l2_norm, states),
        states64 / torch.hypot(states64.norm(dim=-1, keepdim=True), torch.tensor(1e-3)),
    )
    yield BaselineCase(
        "layer_norm",
        (states, weight, bias),
        partial(raw_torch.layer_norm, states, weight, bias),
        functional.layer_norm(states64, (width,), weight64, bias64),
    )
    packed, packed64 = sample(rows, 2 * width)
    values, gates = packed64.chunk(2, dim=-1)
    yield BaselineCase(
        "swiglu",
        (packed,),
        partial(raw_torch.swiglu, packed),
        values * functional.silu(gates),
    )
    yield BaselineCase(
        "geglu",
        (packed,),
        partial(raw_torch.geglu, packed),
        values * functional.gelu(gates),
    )
    yield BaselineCase(
        "softmax",
        (states,),
        partial(raw_torch.softmax, states),
        states64.log_softmax(-1).exp(),
    )
    keep = torch.rand(rows, width, generator=generator) > 0.25
    keep[0] = False
    mask = keep.to(device)
    yield BaselineCase(
        "scaled_masked_softmax",
        (states, mask),
        partial(raw_torch.scaled_masked_softmax, states, 0.5, mask),
        (states64 * 0.5).masked_fill(~keep, -torch.inf).softmax(-1).nan_to_num(),
    )
    yield BaselineCase(
        "sum",
        (states,),
        partial(torch.sum, states, dim=-1, dtype=torch.float32),
        states64.sum(-1),
    )
    yield BaselineCase(
        "transpose_copy",
        (states,),
        lambda: states.T.contiguous(),
        states64.T,
    )
    tokens = torch.randint(rows, (rows,), generator=generator)
    indices = tokens.to(device)
    yield BaselineCase(
        "embedding",
        (indices, states),
        partial(raw_torch.embedding, indices, states),
        states64[tokens],
    )
    order = torch.randperm(rows, generator=generator)
    row_indices = order[:, None].expand(-1, width).contiguous().to(device)
    yield BaselineCase(
        "gather",
        (states, row_indices),
        partial(raw_torch.gather, states, 0, row_indices),
        states64[order],
    )
    yield BaselineCase(
        "scatter",
        (states, row_indices, residual),
        partial(raw_torch.scatter, states, 0, row_indices, residual),
        residual64[order.argsort()],
    )
    labels_cpu = torch.randint(width, (rows,), generator=generator)
    labels = labels_cpu.to(device)
    yield BaselineCase(
        "selective_log_softmax",
        (states, labels),
        partial(raw_torch.selective_log_softmax, states, labels),
        -functional.cross_entropy(states64, labels_cpu, reduction="none"),
    )
    yield BaselineCase(
        "cross_entropy",
        (states, labels),
        partial(raw_torch.cross_entropy, states, labels),
        functional.cross_entropy(states64, labels_cpu),
    )
    yield BaselineCase(
        "linear_cross_entropy",
        (states, matrix, labels),
        partial(raw_torch.linear_cross_entropy, states, matrix, labels),
        functional.cross_entropy(functional.linear(states64, matrix64), labels_cpu),
    )
    scores, scores64 = sample(rows, 16)
    probabilities, selected = scores64.softmax(-1).sort(descending=True, stable=True)
    yield BaselineCase(
        "moe_topk_route",
        (scores,),
        partial(raw_torch.moe_topk_route, scores, 2),
        (probabilities[:, :2], selected[:, :2]),
    )

    length, features = (7, 18) if boundary else (128, 64)
    query, query64 = sample(2, length, 4, features)
    key, key64 = sample(2, length, 2, features)
    angles = torch.randn(length, features // 2, generator=generator)
    cosine = angles.cos().repeat(1, 2).to(dtype)
    sine = angles.sin().repeat(1, 2).to(dtype)
    rotations = torch.complex(cosine.double(), sine.double())[:, : features // 2]
    cosine, sine = cosine.to(device), sine.to(device)

    def rotate(states: torch.Tensor) -> torch.Tensor:
        pairs = torch.complex(*states.chunk(2, dim=-1))
        rotated = pairs * rotations[None, :, None, :]
        return torch.cat((rotated.real, rotated.imag), dim=-1)

    yield BaselineCase(
        "rope",
        (query, cosine, sine),
        partial(raw_torch.rotary_position_embedding, query, cosine, sine),
        rotate(query64),
    )
    query_weight, query_weight64 = sample(features)
    key_weight, key_weight64 = sample(features)
    normalized_query = functional.rms_norm(query64, (features,), query_weight64, 1e-6)
    normalized_key = functional.rms_norm(key64, (features,), key_weight64, 1e-6)
    rotation_inputs = (query, key, query_weight, key_weight, cosine, sine)
    yield BaselineCase(
        "qk_norm_rope",
        rotation_inputs,
        partial(raw_torch.qk_norm_rope, *rotation_inputs),
        (
            rotate(normalized_query.to(dtype).double()),
            rotate(normalized_key.to(dtype).double()),
        ),
    )
    for name, query_length, heads in (
        ("mha", length, 4),
        ("gqa", length, 2),
        ("mqa_decode", 1, 1),
    ):
        queries = query[:, -query_length:].contiguous()
        keys, keys64 = sample(2, length, heads, features)
        values, values64 = sample(2, length, heads, features)
        valid = torch.ones(query_length, length, dtype=torch.bool).tril(
            length - query_length
        )
        expected = functional.scaled_dot_product_attention(
            query64[:, -query_length:].transpose(1, 2),
            keys64.transpose(1, 2).repeat_interleave(4 // heads, dim=1),
            values64.transpose(1, 2).repeat_interleave(4 // heads, dim=1),
            attn_mask=valid,
        )
        yield BaselineCase(
            name,
            (queries, keys, values),
            partial(raw_torch.attention, queries, keys, values, is_causal=True),
            expected.transpose(1, 2),
        )
