"""Ascend-accelerated vector operators."""

from ascendkernel.core.ops import vector
from ascendkernel.core.runtime import bind
from ascendkernel.tilelang.runtime import program

combine = bind(vector.combine, program)
point = bind(vector.point, program)
swiglu_backward = bind(vector.swiglu_backward, program)
activation = bind(vector.activation, program)
transpose_copy = bind(vector.transpose_copy, program)
index_rows = bind(vector.index_rows, program)
scatter = bind(vector.scatter, program)
adamw = bind(vector.adamw, program)
padded = vector.padded
