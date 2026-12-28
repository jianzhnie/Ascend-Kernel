"""Check the operator names shared by all device backends."""

from ascendkernel import ascendc, tilelang, triton
from ascendkernel.operator_catalog import COMMON_OPERATOR_COUNT, COMMON_OPERATOR_NAMES


def test_common_operator_catalog_is_aligned() -> None:
    backends = (tilelang, ascendc, triton)
    for backend in backends:
        assert backend.COMMON_OPERATOR_COUNT == COMMON_OPERATOR_COUNT
        assert backend.COMMON_OPERATOR_NAMES == COMMON_OPERATOR_NAMES
        assert tuple(backend.COMMON_OPERATORS) == COMMON_OPERATOR_NAMES
        assert len(backend.COMMON_OPERATORS) == COMMON_OPERATOR_COUNT
        assert all(
            hasattr(backend, operator_name) for operator_name in COMMON_OPERATOR_NAMES
        )
        assert all(
            getattr(backend, operator_name) is backend.COMMON_OPERATORS[operator_name]
            for operator_name in COMMON_OPERATOR_NAMES
        )
