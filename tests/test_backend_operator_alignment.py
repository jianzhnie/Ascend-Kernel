"""Check the operator names shared by all device backends."""

from ascendkernel import ascendc, tilelang, triton
from ascendkernel.operator_catalog import COMMON_OPERATOR_COUNT, COMMON_OPERATOR_NAMES
from ascendkernel.triton import llm as triton_llm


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


def test_ascendc_exposes_the_complete_triton_surface() -> None:
    """Every Triton-only public entry point has an Ascend C counterpart."""
    triton_names = set((*triton.__all__, *triton_llm.__all__))
    ascendc_names = set(ascendc.__all__)
    assert triton_names <= ascendc_names
    for operator_name in triton_names:
        assert hasattr(ascendc, operator_name)


def test_ascendc_keeps_explicit_c_bindings_for_overlapping_names() -> None:
    """Surface alignment must not replace an existing Ascend C binding."""
    explicit_bindings = (
        "indexed_attention",
        "quant_matmul",
        "route_two",
        "weight_only_gemm",
    )
    for operator_name in explicit_bindings:
        assert (
            getattr(ascendc, operator_name)
            is not ascendc.TRITON_OPERATORS[operator_name]
        )


def test_ascendc_device_operator_registry_is_public() -> None:
    """The extended entry points must resolve to Ascend C compositions."""
    host_only_entries = {"PrefixCacheEntry", "PrefixKVCache"}
    assert set(ascendc.TRITON_OPERATOR_NAMES) - host_only_entries <= set(
        ascendc.ASCENDC_DEVICE_OPERATORS
    )
    for operator_name, implementation in ascendc.ASCENDC_DEVICE_OPERATORS.items():
        assert getattr(ascendc, operator_name) is implementation
