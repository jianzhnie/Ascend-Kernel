"""Versioned numerical limits for GEMM, mixture-of-experts and mHC checks."""

from dataclasses import replace

from benchmarks.validation.comparator import NumericalTolerance

BF16_GEMM_V1 = NumericalTolerance(
    version=1,
    relative_l2_max=0.005,
    cosine_min=0.9999,
    max_absolute_error_max=0.05,
    p99_absolute_error_max=0.03125,
    rtol=0.05,
    atol=0.05,
    epsilon=1e-12,
)
BF16_GEMM_V2 = replace(BF16_GEMM_V1, version=2, max_absolute_error_max=0.0625)
BF16_LARGE_K_V1 = replace(
    BF16_GEMM_V1, max_absolute_error_max=0.5, p99_absolute_error_max=0.25
)
BF16_MOE_V1 = replace(
    BF16_GEMM_V1, relative_l2_max=0.02, cosine_min=0.999, max_absolute_error_max=0.0625
)
FP32_MHC_V1 = NumericalTolerance(
    version=1,
    relative_l2_max=1e-5,
    cosine_min=0.99999,
    max_absolute_error_max=1e-4,
    p99_absolute_error_max=1e-5,
    rtol=1e-4,
    atol=1e-5,
    epsilon=1e-12,
)
