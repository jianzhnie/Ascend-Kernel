"""Triton LLM compositions with eager-compatible tensor layouts."""

from ascendkernel.triton.llm.compositions import (
    adamw,
    attention_backward,
    linear,
    projections,
    qk_norm_rope,
    swiglu_backward,
)

__all__ = [
    "adamw",
    "attention_backward",
    "linear",
    "projections",
    "qk_norm_rope",
    "swiglu_backward",
]
