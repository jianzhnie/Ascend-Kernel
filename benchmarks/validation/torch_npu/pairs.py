"""Pair explicit Ascend dispatch with the very same eager inputs and CPU oracle."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import partial
from itertools import chain

import torch

from ascendkernel import torch_npu as native
from benchmarks.validation.comparator import ComparisonMetrics, compare_tensors
from benchmarks.validation.raw_torch import BaselineCase, baseline_cases, check_outputs
from benchmarks.validation.raw_torch.examples import Examples, TensorOperation
from benchmarks.validation.raw_torch.extended import extended_cases
from benchmarks.validation.timing import BenchmarkOperation
from benchmarks.validation.torch_npu.special import special_cases


@dataclass(frozen=True)
class Pair:
    raw: BaselineCase
    api: str
    native: TensorOperation

    def run_native(self) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return self.native(*self.raw.inputs)


def check_pair(
    pair: Pair,
    *,
    triton: BenchmarkOperation | None = None,
    tilelang: BenchmarkOperation | None = None,
    ascendc: BenchmarkOperation | None = None,
) -> dict[str, list[ComparisonMetrics]]:
    """Check every backend independently, then compare the same device outputs."""
    case = pair.raw
    before = tuple(t.detach().clone() for t in case.inputs)
    results = {}
    metrics = {}
    operations = {"raw": case.operation, "native": pair.run_native}
    if triton is not None:
        operations["triton"] = triton
    if tilelang is not None:
        operations["tilelang"] = tilelang
    if ascendc is not None:
        operations["ascendc"] = ascendc
    for label, operation in operations.items():
        result = operation()
        metrics[label] = check_outputs(
            replace(case, operation=lambda result=result: result)
        )
        for tensor, original in zip(case.inputs, before, strict=True):
            if not torch.equal(tensor, original):
                raise AssertionError(f"{label} {case.name} mutated its inputs")
        outputs = result if isinstance(result, tuple) else (result,)
        for baseline, references in results.items():
            name = "vs_raw" if label == "native" else f"{label}_vs_{baseline}"
            metrics[name] = [
                compare_tensors(actual, expected)
                for actual, expected in zip(outputs, references, strict=True)
            ]
        results[label] = outputs
    return metrics


def local_pairs(examples: Examples) -> Iterator[Pair]:
    operators: dict[str, tuple[str, TensorOperation]] = {
        "gemm": ("npu_linear", native.gemm),
        "gemv": ("npu_linear", lambda a, b: native.gemm(a, b[:, None]).squeeze(-1)),
        "linear": ("npu_linear", native.linear),
        "bmm": ("npu_bmmV2", native.bmm),
        "small_m_gemm": ("npu_linear", native.gemm),
        "strided_bmm": ("npu_bmmV2", lambda a, b: native.bmm(a.transpose(1, 2), b)),
        "qkv_projection": ("npu_linear", native.projections),
        "gate_up_projection": ("npu_linear", native.projections),
        "gemm_residual": (
            "npu_linear+add",
            lambda a, b, c: native.gemm(a.float(), b.float()) + c.float(),
        ),
        "cast_transpose": ("npu_transpose", lambda a: native.transpose_copy(a.float())),
        "linear_logprob": (
            "npu_linear+npu_cross_entropy_loss",
            lambda a, b, c: -native.token_loss(native.linear(a.float(), b.float()), c),
        ),
        "rope_cache": (
            "npu_rotary_mul+npu_scatter_nd_update",
            native.rotary_cache_update,
        ),
        "qk_norm_rope_cache": (
            "npu_rms_norm+npu_rotary_mul+npu_scatter_nd_update",
            native.rotary_cache_update,
        ),
        "topk_permute": (
            "npu_moe_gating_top_k_softmax+npu_moe_init_routing",
            lambda a, b: native.init_routing(a, native.moe_topk_route(b, 2)[1]),
        ),
        "expert_load": (
            "npu_moe_compute_expert_tokens",
            partial(native.expert_load, experts=8),
        ),
        "gemm_bias": (
            "npu_linear",
            lambda a, b, c: native.linear(a.float(), b.float().T, c.float()),
        ),
        "gemm_silu": (
            "npu_linear+npu_silu",
            lambda a, b: native.silu(native.gemm(a.float(), b.float())),
        ),
        "gemm_swiglu": (
            "npu_linear+npu_swiglu",
            lambda a, b: native.swiglu(native.gemm(a.float(), b.float())),
        ),
        "norm_gemm": (
            "npu_rms_norm+npu_linear",
            lambda a, b: native.gemm(
                native.rms_norm(a.float(), a.new_ones(a.size(-1), dtype=torch.float32)),
                b.float(),
            ),
        ),
        "rms_norm": ("npu_rms_norm", native.rms_norm),
        "gemma_rms_norm": ("npu_gemma_rms_norm", native.gemma_rms_norm),
        "add_rms_norm": ("npu_add_rms_norm", native.add_rms_norm),
        "layer_norm": ("npu_layer_norm_eval", native.layer_norm),
        "add_layer_norm": ("npu_add_layer_norm", native.add_layer_norm),
        "swiglu": ("npu_swiglu", native.swiglu),
        "swiglu_backward": ("npu_swiglu_backward", native.swiglu_backward),
        "geglu": ("npu_geglu", native.geglu),
        "gelu_tanh": ("npu_gelu", native.gelu_tanh),
        "silu": ("npu_silu", native.silu),
        "transpose_copy": ("npu_transpose", native.transpose_copy),
        "scatter": ("npu_scatter_nd_update", native.scatter),
        "cache_write": ("npu_scatter_nd_update", native.cache_write),
        "mla_cache": ("npu_scatter_nd_update", native.cache_write),
        "selective_log_softmax": (
            "npu_cross_entropy_loss",
            lambda a, b: -native.token_loss(a, b),
        ),
        "cross_entropy": ("npu_cross_entropy_loss", native.cross_entropy),
        "linear_cross_entropy": (
            "npu_linear+npu_cross_entropy_loss",
            native.linear_cross_entropy,
        ),
        "moe_topk_route": (
            "npu_moe_gating_top_k_softmax",
            partial(native.moe_topk_route, topk=2),
        ),
        "topk_normalize": (
            "npu_moe_gating_top_k_softmax",
            partial(native.moe_topk_route, topk=2, normalize=True),
        ),
        "router": (
            "npu_linear+npu_moe_gating_top_k_softmax",
            lambda a, b: native.moe_topk_route(native.gemm(a.float(), b.float()), 2),
        ),
        "rope": ("npu_rotary_mul", native.rotary_position_embedding),
        "qk_rope": ("npu_rotary_mul", native.qk_rope),
        "qk_norm": (
            "npu_rms_norm",
            lambda q, k, w: (native.rms_norm(q, w[0]), native.rms_norm(k, w[1])),
        ),
        "qk_norm_rope": ("npu_rms_norm+npu_rotary_mul", native.qk_norm_rope),
        "adamw": (
            "npu_apply_adam_w",
            partial(native.adamw, step=3, learning_rate=0.01, decay=0.02),
        ),
        "topk_topp": ("npu_top_k_top_p", partial(native.topk_topp, topk=8, topp=0.8)),
        "grouped_topk": (
            "npu_moe_gating_top_k",
            partial(native.grouped_topk, topk=2, groups=4, selected_groups=2),
        ),
        "permute_tokens": ("npu_moe_init_routing", native.init_routing),
        "unpermute_reduce": ("npu_moe_finalize_routing", native.finalize_routing),
        "w8a8": (
            "npu_quant_matmul",
            partial(native.quant_matmul, output_dtype=examples.dtype),
        ),
    }
    half = examples.dtype != torch.float32
    if examples.device.type == "npu" and not torch.npu.get_device_name(
        examples.device.index
    ).startswith("Ascend910_93"):
        operators["sinkhorn"] = ("npu_mhc_sinkhorn", native.sinkhorn)
    if not examples.boundary:
        operators["scaled_masked_softmax"] = (
            "npu_scaled_masked_softmax",
            lambda a, b: native.scaled_masked_softmax(a, 0.5, b),
        )
    if half:
        operators.update(
            {
                "moe_ffn": (
                    "npu_moe_token_permute+npu_moe_compute_expert_tokens+"
                    "npu_grouped_matmul+npu_swiglu+npu_moe_token_unpermute",
                    native.expert_ffn,
                ),
                "paged_decode": (
                    "npu_fused_infer_attention_score",
                    native.paged_attention,
                ),
                "rms_norm_quant": (
                    "npu_add_rms_norm_dynamic_quant",
                    lambda x, w: native.add_rms_norm_quant(x, torch.zeros_like(x), w)[
                        :2
                    ],
                ),
                "permute_quant": (
                    "npu_moe_token_permute+npu_dynamic_quant",
                    lambda x, i: native.dynamic_quant(native.permute_tokens(x, i)[0]),
                ),
                "quant_transpose": (
                    "npu_dynamic_quant+transpose",
                    native.quant_transpose,
                ),
                "grouped_gemm": ("npu_grouped_matmul", native.grouped_gemm),
                "dynamic_quant": ("npu_dynamic_quant", native.dynamic_quant),
                "w8a16": ("npu_weight_quant_batchmatmul", native.weight_only_gemm),
                "w4a16": ("npu_weight_quant_batchmatmul", native.weight_int4_gemm),
                "add_rms_norm_quant": (
                    "npu_add_rms_norm_dynamic_quant",
                    native.add_rms_norm_quant,
                ),
                "swiglu_quant": ("npu_swiglu_quant", native.swiglu_quant),
                "mha": (
                    "npu_fusion_attention",
                    partial(native.flash_attention, is_causal=True),
                ),
                "gqa": (
                    "npu_fusion_attention",
                    partial(native.flash_attention, is_causal=True),
                ),
                "mqa_decode": (
                    "npu_incre_flash_attention",
                    partial(native.flash_attention, mode="incremental"),
                ),
                "attention_backward": (
                    "npu_fusion_attention_grad",
                    native.attention_backward,
                ),
                "lightning_indexer": (
                    "npu_lightning_indexer",
                    partial(native.lightning_indexer, topk=64),
                ),
                "sparse_attention": (
                    "npu_sparse_flash_attention",
                    native.sparse_attention,
                ),
                "mla_prolog": ("npu_mla_prolog", native.mla_prolog),
            }
        )
    core = baseline_cases(
        examples.device, examples.dtype, examples.seed, boundary=examples.boundary
    )
    extended = chain.from_iterable(
        extended_cases(examples, family)
        for family in ("tensor", "fusion", "expert", "cache", "optimizer", "objective")
    )
    for case in chain(core, extended, special_cases(examples)):
        if case.name not in operators:
            continue
        yield Pair(case, *operators[case.name])
        if half and case.name == "gqa":
            yield Pair(
                replace(case, name="prompt"),
                "npu_prompt_flash_attention",
                partial(native.flash_attention, mode="prompt", is_causal=True),
            )
            yield Pair(
                replace(case, name="inference"),
                "npu_fused_infer_attention_score",
                partial(native.flash_attention, mode="inference", is_causal=True),
            )
        if half and case.name == "permute_tokens":
            yield Pair(
                replace(case, name="moe_permute"),
                "npu_moe_token_permute",
                native.permute_tokens,
            )
        if half and case.name == "unpermute_reduce":
            yield Pair(
                replace(case, name="moe_unpermute"),
                "npu_moe_token_unpermute",
                native.unpermute_tokens,
            )
