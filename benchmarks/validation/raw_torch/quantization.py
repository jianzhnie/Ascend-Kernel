"""Reference grids and quantized operations using independent CPU reductions."""

from collections.abc import Iterator
from functools import partial

import torch
import torch.nn.functional as functional

from ascendkernel.raw_torch import fusions, vector
from ascendkernel.raw_torch import quantization as quant
from benchmarks.validation.raw_torch import BaselineCase
from benchmarks.validation.raw_torch.examples import Examples


def row_codes(
    values: torch.Tensor, limit: int = 127
) -> tuple[torch.Tensor, torch.Tensor]:
    maximum = values.double().abs().max(-1, keepdim=True).values
    scale = torch.where(maximum > 0, maximum / limit, 1.0).float()
    ratio = values.double() * limit / torch.where(maximum > 0, maximum, 1.0)
    return ratio.round().to(torch.int8), scale


def rounded_grid(values: torch.Tensor, format_name: str) -> torch.Tensor:
    if format_name == "e2m1":
        levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        midpoints = (levels[:-1] + levels[1:]) / 2
        indices = torch.bucketize(values.abs().contiguous(), midpoints)
        ties = (values.abs() == midpoints[indices.clamp_max(6)]) & (indices % 2 == 1)
        return values.sign() * levels[indices + ties.long()]
    if format_name == "tf32":
        bits = values.contiguous().view(torch.int32)
        return ((bits + 4095 + ((bits >> 13) & 1)) & -8192).view(torch.float32)
    dtype = torch.float8_e4m3fn if format_name == "e4m3" else torch.float8_e5m2
    maximum = torch.finfo(dtype).max
    return values.clamp(-maximum, maximum).to(dtype).float()


def quantization_cases(examples: Examples) -> Iterator[BaselineCase]:
    sample, make = examples.sample, examples.case
    rows, width = (7, 35) if examples.boundary else (64, 128)
    states = sample(rows, width)
    states[0] = 0
    states[1:, 0] = 1
    states = states.clamp(-1, 1)
    codes, scales = row_codes(states)
    yield make(
        "amax",
        lambda x: x.abs().amax(-1),
        (states,),
        states.double().abs().max(-1).values,
    )
    yield make("dynamic_quant", quant.quantize, (states,), (codes, scales))
    scale = torch.tensor(0.00390625)
    yield make(
        "static_quant",
        lambda x, s: quant.quantize(x, scale=s),
        (states, scale),
        ((states.double() * 256).round().clamp(-127, 127).to(torch.int8), scale),
    )
    tensor_codes, tensor_scale = row_codes(states.flatten())
    yield make(
        "per_tensor_quant",
        partial(quant.quantize, axis=None),
        (states,),
        (tensor_codes.reshape_as(states), tensor_scale.reshape(1, 1)),
    )
    columns, column_scale = row_codes(states.T)
    yield make(
        "per_channel_quant",
        partial(quant.quantize, axis=0),
        (states,),
        (columns.T, column_scale.T),
    )
    groups = [row_codes(chunk) for chunk in states.split(16, -1)]
    blocked = torch.cat([pair[0] for pair in groups], 1)
    block_scales = torch.cat([pair[1] for pair in groups], 1)
    yield make(
        "block_quant",
        partial(quant.quantize, block_size=16),
        (states,),
        (blocked, block_scales),
    )
    restored = torch.cat([values.float() * factor for values, factor in groups], 1)
    yield make(
        "block_dequant",
        partial(quant.dequantize, block_size=16),
        (blocked, block_scales),
        restored,
    )
    yield make("dequantize", quant.dequantize, (codes, scales), codes.float() * scales)
    yield make("quant_transpose", quant.quant_transpose, (states,), (codes.T, scales.T))
    low, low_scale = row_codes(states, 7)
    yield make("int4", partial(quant.quantize, bits=4), (states,), (low, low_scale))
    padded = functional.pad(low.int(), (0, width % 2))
    packed = ((padded[:, ::2] & 15) | ((padded[:, 1::2] & 15) << 4)).byte()
    yield make("pack_int4", quant.pack_int4, (low,), packed)
    yield make("unpack_int4", partial(quant.unpack_int4, width=width), (packed,), low)
    activations = examples.sample(rows, width)
    for name, weights, factors, original in (
        ("w4a16", packed, low_scale, low),
        ("w8a16", codes, scales, codes),
    ):
        yield make(
            name,
            quant.weight_only_gemm,
            (activations, weights, factors),
            (activations.double() @ (original.double() * factors.double()).T).float(),
        )
    for name, weights, factors in (("w8a8", codes, scales), ("w4a8", low, low_scale)):
        reference = (
            (codes.int() @ weights.int().T).double()
            * scales.double()
            * factors.double().T
        )
        yield make(
            name,
            quant.scaled_gemm,
            (codes, weights, scales, factors),
            reference.float(),
        )
    left = torch.stack((codes, low))
    right = torch.stack((low, codes))
    left_scale = torch.stack((scales, low_scale))
    right_scale = torch.stack((low_scale, scales))
    yield make(
        "quantized_grouped_gemm",
        quant.scaled_gemm,
        (left, right, left_scale, right_scale),
        torch.einsum(
            "gik,gjk->gij", left.double() * left_scale, right.double() * right_scale
        ).float(),
    )
    for name in ("e2m1", "e4m3", "e5m2", "tf32"):
        yield make(
            name,
            partial(quant.float_grid, format_name=name),
            (states,),
            rounded_grid(states.float(), name),
        )
    for name in ("mxfp8", "mxfp4", "nvfp4"):
        size = 16 if name == "nvfp4" else 32
        fmt = "e4m3" if name == "mxfp8" else "e2m1"
        chunks = states.float().split(size, -1)
        maximums = torch.stack([part.abs().amax(1) for part in chunks], 1).double()
        required = maximums / (448 if name == "mxfp8" else 6)
        multiplier = torch.tensor(1.0)
        if name == "nvfp4":
            multiplier = required.max() / 448
            factors = rounded_grid(required / multiplier, "e4m3")
        else:
            fractions, exponents = torch.frexp(required)
            factors = 2.0 ** (exponents - (fractions == 0.5).int()).float()
        factors[required == 0] = 1.0
        levels = torch.cat(
            [
                rounded_grid(
                    (
                        part.double() / (multiplier * factors[:, i, None].double())
                    ).float(),
                    fmt,
                )
                for i, part in enumerate(chunks)
            ],
            1,
        )
        yield make(
            name,
            partial(quant.microscale, format_name=name),
            (states,),
            (levels, factors, multiplier.float()),
        )
    residual = sample(rows, width)
    weight = sample(width)
    reference = functional.rms_norm(states.float(), (width,), weight.float(), 1e-6).to(
        states.dtype
    )
    yield make(
        "rms_norm_quant",
        lambda x, w: quant.quantize(vector.rms_norm(x, w)),
        (states, weight),
        row_codes(reference),
    )
    summed = states.float() + residual.float()
    normalized = functional.rms_norm(summed, (width,), weight.float(), 1e-6).to(
        states.dtype
    )

    yield make(
        "add_rms_norm_quant",
        fusions.add_rms_norm_quant,
        (states, residual, weight),
        (*row_codes(normalized), summed.to(states.dtype)),
    )
    yield make(
        "swiglu_quant",
        lambda a, b: quant.quantize(vector.swiglu(torch.cat((a, b), 1))),
        (states, residual),
        row_codes(
            (states.float() * functional.silu(residual.float())).to(states.dtype)
        ),
    )
    matrix = sample(width, rows)
    yield make(
        "gemm_quant",
        lambda a, b: quant.quantize(a.float() @ b.float()),
        (states, matrix),
        row_codes(states.float() @ matrix.float()),
    )
