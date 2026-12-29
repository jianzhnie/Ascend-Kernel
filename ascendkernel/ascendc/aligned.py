"""Public Ascend C registry aligned with the Triton operator surface."""

from __future__ import annotations

from types import FunctionType

from ascendkernel import triton as triton_backend
from ascendkernel.ascendc.device_kernels import ASCENDC_DEVICE_OPERATORS
from ascendkernel.operator_catalog import COMMON_OPERATOR_NAMES
from ascendkernel.triton import llm as triton_llm

TRITON_OPERATOR_NAMES: tuple[str, ...] = tuple(
    dict.fromkeys(
        name
        for name in (*triton_backend.__all__, *triton_llm.__all__)
        if name not in COMMON_OPERATOR_NAMES
    )
)
TRITON_OPERATORS: dict[str, FunctionType | type] = {}
for operator_name in TRITON_OPERATOR_NAMES:
    if operator_name in triton_backend.__dict__:
        TRITON_OPERATORS[operator_name] = triton_backend.__dict__[operator_name]
    else:
        TRITON_OPERATORS[operator_name] = triton_llm.__dict__[operator_name]
__all__ = [
    "ASCENDC_DEVICE_OPERATORS",
    "TRITON_OPERATOR_NAMES",
    "TRITON_OPERATORS",
]
