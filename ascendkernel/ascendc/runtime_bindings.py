"""ctypes signatures for the compiled Ascend C entry points."""

from __future__ import annotations

import ctypes


def configure_library(lib):
    pointer, integer = ctypes.c_void_p, ctypes.c_uint32
    lib.launch_cube.argtypes = [pointer, integer] + [pointer] * 3 + [integer] * 6
    lib.launch_vector.argtypes = (
        [pointer, integer] + [pointer] * 7 + [integer] * 4 + [ctypes.c_float] * 3
    )
    lib.launch_packed.argtypes = (
        [pointer, integer] + [pointer] * 3 + [integer] * 4 + [ctypes.c_float]
    )
    lib.launch_packed.restype = ctypes.c_int
    lib.launch_causal_conv.argtypes = [pointer, integer] + [pointer] * 5 + [integer] * 5
    lib.launch_causal_conv_update.argtypes = (
        [pointer, integer] + [pointer] * 6 + [integer] * 4
    )
    lib.launch_rope.argtypes = [pointer, integer] + [pointer] * 4 + [integer] * 6
    lib.launch_attention.argtypes = (
        [pointer, integer] + [pointer] * 5 + [integer] * 7 + [ctypes.c_float, integer]
    )
    lib.launch_paged_cache_read.argtypes = (
        [pointer, integer] + [pointer] * 7 + [integer] * 6
    )
    lib.launch_paged_cache_write.argtypes = (
        [pointer, integer] + [pointer] * 6 + [integer] * 6
    )
    lib.launch_gated_delta_rule.argtypes = (
        [pointer, integer] + [pointer] * 8 + [integer] * 9 + [ctypes.c_float]
    )
    lib.launch_chunk_delta_state.argtypes = (
        [pointer, integer] + [pointer] * 7 + [integer] * 6
    )
    lib.launch_rwkv_time_mix.argtypes = (
        [pointer, integer] + [pointer] * 8 + [integer] * 4 + [ctypes.c_float]
    )
    lib.launch_scale_rows.argtypes = (
        [pointer, integer] + [pointer] * 2 + [integer] * 2 + [ctypes.c_float]
    )
    lib.launch_argmax_rows.argtypes = [pointer, integer] + [pointer] * 2 + [integer] * 2
    lib.launch_topk_rows.argtypes = [pointer, integer] + [pointer] * 3 + [integer] * 3
    lib.launch_repetition_penalty.argtypes = (
        [pointer, integer] + [pointer] * 3 + [integer] * 3 + [ctypes.c_float]
    )
    lib.launch_grammar_mask.argtypes = (
        [pointer, integer] + [pointer] * 3 + [integer] * 4
    )
    lib.launch_chunk_local_cumsum.argtypes = (
        [pointer, integer] + [pointer] * 2 + [integer] * 4
    )
    lib.launch_speculative_verify.argtypes = (
        [pointer, integer] + [pointer] * 4 + [integer] * 2
    )
    lib.launch_build_tree_mask.argtypes = [pointer, integer] + [pointer] * 2 + [integer]
    lib.launch_lora_scatter.argtypes = (
        [pointer, integer] + [pointer] * 3 + [integer] * 3
    )
    lib.launch_apply_lora.argtypes = (
        [pointer, integer] + [pointer] * 5 + [integer] * 4 + [ctypes.c_float]
    )
    lib.launch_moe_unpermute.argtypes = (
        [pointer, integer] + [pointer] * 4 + [integer] * 5
    )
    lib.launch_moe_permute_padding.argtypes = (
        [pointer, integer] + [pointer] * 3 + [integer] * 4
    )
    lib.launch_solve_lower_triangular.argtypes = (
        [pointer, integer] + [pointer] * 3 + [integer] * 3
    )
    lib.launch_quantize_rows.argtypes = (
        [pointer, integer] + [pointer] * 3 + [integer] * 3
    )
    lib.launch_fused_add_rms_norm.argtypes = (
        [pointer, integer] + [pointer] * 5 + [integer] * 2 + [ctypes.c_float]
    )
    lib.launch_gated_rms_norm.argtypes = (
        [pointer, integer] + [pointer] * 4 + [integer] * 2 + [ctypes.c_float]
    )
    lib.launch_causal_conv.restype = ctypes.c_int
    lib.launch_causal_conv_update.restype = ctypes.c_int
    lib.launch_rope.restype = ctypes.c_int
    lib.launch_attention.restype = ctypes.c_int
    lib.launch_paged_cache_read.restype = ctypes.c_int
    lib.launch_paged_cache_write.restype = ctypes.c_int
    lib.launch_gated_delta_rule.restype = ctypes.c_int
    lib.launch_chunk_delta_state.restype = ctypes.c_int
    lib.launch_rwkv_time_mix.restype = ctypes.c_int
    lib.launch_scale_rows.restype = ctypes.c_int
    lib.launch_argmax_rows.restype = ctypes.c_int
    lib.launch_topk_rows.restype = ctypes.c_int
    lib.launch_repetition_penalty.restype = ctypes.c_int
    lib.launch_grammar_mask.restype = ctypes.c_int
    lib.launch_chunk_local_cumsum.restype = ctypes.c_int
    lib.launch_speculative_verify.restype = ctypes.c_int
    lib.launch_build_tree_mask.restype = ctypes.c_int
    lib.launch_lora_scatter.restype = ctypes.c_int
    lib.launch_apply_lora.restype = ctypes.c_int
    lib.launch_moe_unpermute.restype = ctypes.c_int
    lib.launch_moe_permute_padding.restype = ctypes.c_int
    lib.launch_solve_lower_triangular.restype = ctypes.c_int
    lib.launch_quantize_rows.restype = ctypes.c_int
    lib.launch_fused_add_rms_norm.restype = ctypes.c_int
    lib.launch_gated_rms_norm.restype = ctypes.c_int
    lib.launch_cube.restype = lib.launch_vector.restype = ctypes.c_int
