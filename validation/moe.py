"""Versioned numerical limits for BF16 MoE training validation."""

from validation.comparator import NumericalTolerance

BF16_MOE_V1 = NumericalTolerance(
    version=1,
    relative_l2_max=0.02,
    cosine_min=0.999,
    max_absolute_error_max=0.0625,
    p99_absolute_error_max=0.03125,
    rtol=0.05,
    atol=0.05,
    epsilon=1e-12,
)
