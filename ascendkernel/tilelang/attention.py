"""Ascend-accelerated attention operators."""

from ascendkernel.core.ops import attention as kernels
from ascendkernel.core.runtime import bind
from ascendkernel.tilelang.runtime import program

attention = bind(kernels.attention, program)
attention_backward = bind(kernels.attention_backward, program)
indexed_attention = bind(kernels.indexed_attention, program)
lightning_indexer = bind(kernels.lightning_indexer, program)
rope = bind(kernels.rope, program)
rotary_cache_update = bind(kernels.rotary_cache_update, program)
mla_prolog = bind(kernels.mla_prolog, program)
