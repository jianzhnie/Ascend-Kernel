"""Ascend-accelerated matmul operators."""

from ascendkernel.llm import matmul
from ascendkernel.llm.runtime import bind
from ascendkernel.tilelang.runtime import program

product = bind(matmul.product, program)
bmm = bind(matmul.bmm, program)
gemm = bind(matmul.gemm, program)
grouped_gemm = bind(matmul.grouped_gemm, program)
linear = bind(matmul.linear, program)
projections = bind(matmul.projections, program)
