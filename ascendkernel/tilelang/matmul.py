"""Ascend-accelerated matmul operators."""

from __future__ import annotations

from ascendkernel.core.host import projection_host
from ascendkernel.core.ops import matmul
from ascendkernel.core.runtime import bind, torch
from ascendkernel.tilelang.runtime import program, projection_plans, recording

product = bind(matmul.product, program)
bmm = bind(matmul.bmm, program)
grouped_gemm = bind(matmul.grouped_gemm, program)
linear = bind(matmul.linear, program)
projections = bind(matmul.projections, program)


def gemm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return a fresh [M,N] product of [M,K] and [K,N] with FP32 accumulation."""
    if projection_plans and recording.get() is None:
        host = projection_host(left, right, initialized=True)
        if host is not None:
            result = host.tilelang(left, right, projection_plans)
            if result is not None:
                return result
    return matmul.gemm(program, left, right)
