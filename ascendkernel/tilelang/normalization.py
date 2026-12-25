"""Ascend-accelerated normalization operators."""

from ascendkernel.core.ops import normalization
from ascendkernel.core.runtime import bind
from ascendkernel.tilelang.runtime import program

rows = bind(normalization.rows, program)
rms_norm = bind(normalization.rms_norm, program)
layer_norm = bind(normalization.layer_norm, program)
softmax = bind(normalization.softmax, program)
scaled_masked_softmax = bind(normalization.scaled_masked_softmax, program)
add_rms_norm = bind(normalization.add_rms_norm, program)
token_logprob = bind(normalization.token_logprob, program)
