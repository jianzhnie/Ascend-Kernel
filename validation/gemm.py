"""Versioned numerical limits for large-reduction BF16 GEMM validation."""

from validation.comparator import NumericalTolerance

BF16_LARGE_K_V1 = NumericalTolerance(
    version=1,
    relative_l2_max=0.005,
    cosine_min=0.9999,
    max_absolute_error_max=0.5,
    p99_absolute_error_max=0.25,
    rtol=0.05,
    atol=0.05,
    epsilon=1e-12,
)
