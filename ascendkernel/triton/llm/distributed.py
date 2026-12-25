"""Bind Triton products and gating to the shared HCCL exchanges."""

from functools import partial

from ascendkernel.core.distributed import compositions
from ascendkernel.triton.activation import swiglu
from ascendkernel.triton.matmul import gemm

collective_gemm = partial(compositions.collective_gemm, gemm=gemm)
expert_parallel = partial(compositions.expert_parallel, gemm=gemm, swiglu=swiglu)
