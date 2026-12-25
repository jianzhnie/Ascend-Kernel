"""Ascend-accelerated quantization operators."""

from ascendkernel.core.ops import quantization
from ascendkernel.core.runtime import bind
from ascendkernel.tilelang.runtime import program

dynamic_quant = bind(quantization.dynamic_quant, program)
quant_matmul = bind(quantization.quant_matmul, program)
weight_only_gemm = bind(quantization.weight_only_gemm, program)
check_codes = quantization.check_codes
