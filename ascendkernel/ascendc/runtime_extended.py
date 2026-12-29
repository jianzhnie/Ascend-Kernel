"""Dispatch standalone Ascend C device kernels by operation family."""

from __future__ import annotations

from ascendkernel.ascendc.runtime_extended_attention import attention_program
from ascendkernel.ascendc.runtime_extended_inference import inference_program
from ascendkernel.ascendc.runtime_extended_math import math_program
from ascendkernel.ascendc.runtime_extended_moe import moe_program
from ascendkernel.ascendc.runtime_extended_recurrence import recurrence_program

EXTENDED_PROGRAM_NAMES = frozenset(
    (
        "causal_conv",
        "scale_rows",
        "argmax_rows",
        "topk_rows",
        "repetition_penalty",
        "grammar_mask",
        "chunk_local_cumsum",
        "speculative_verify",
        "build_tree_mask",
        "lora_scatter",
        "apply_lora",
        "moe_unpermute",
        "moe_permute_padding",
        "solve_lower_triangular",
        "quantize_rows",
        "fused_add_rms_norm",
        "gated_rms_norm",
        "gated_delta_rule",
        "chunk_delta_state",
        "rwkv_time_mix",
        "causal_conv_update",
        "attention",
        "rope",
        "paged_cache_read",
        "paged_cache_write",
    )
)

INFERENCE_PROGRAM_NAMES = frozenset(
    (
        "causal_conv",
        "scale_rows",
        "argmax_rows",
        "topk_rows",
        "repetition_penalty",
        "grammar_mask",
        "chunk_local_cumsum",
        "speculative_verify",
        "build_tree_mask",
        "lora_scatter",
        "apply_lora",
    )
)
MOE_PROGRAM_NAMES = frozenset(
    (
        "moe_unpermute",
        "moe_permute_padding",
    )
)
MATH_PROGRAM_NAMES = frozenset(
    (
        "solve_lower_triangular",
        "quantize_rows",
        "fused_add_rms_norm",
        "gated_rms_norm",
    )
)
RECURRENCE_PROGRAM_NAMES = frozenset(
    (
        "gated_delta_rule",
        "chunk_delta_state",
        "rwkv_time_mix",
        "causal_conv_update",
    )
)
ATTENTION_PROGRAM_NAMES = frozenset(
    (
        "attention",
        "rope",
        "paged_cache_read",
        "paged_cache_write",
    )
)


def extended_program(name, parameters, lib):
    if name in INFERENCE_PROGRAM_NAMES:
        return inference_program(name, parameters, lib)
    if name in MOE_PROGRAM_NAMES:
        return moe_program(name, parameters, lib)
    if name in MATH_PROGRAM_NAMES:
        return math_program(name, parameters, lib)
    if name in RECURRENCE_PROGRAM_NAMES:
        return recurrence_program(name, parameters, lib)
    if name in ATTENTION_PROGRAM_NAMES:
        return attention_program(name, parameters, lib)
    raise KeyError(f"unknown extended Ascend C program {name}")
