"""Bind Triton products and gating to the shared HCCL exchanges."""

from functools import partial

from ascendkernel.distributed import llm
from ascendkernel.triton.activation import swiglu
from ascendkernel.triton.matmul import gemm

collective_gemm = partial(llm.collective_gemm, gemm=gemm)
expert_parallel = partial(llm.expert_parallel, gemm=gemm, swiglu=swiglu)
