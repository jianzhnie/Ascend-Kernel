"""Distributed communication for Ascend NPUs."""

from ascendkernel.distributed.communication import (
    all_gather,
    all_reduce,
    all_reduce_gemm_overlap,
    all_to_all,
    destroy_process_group,
    initialize_process_group,
    rank_environment,
    reduce_scatter,
)

__all__ = [
    "all_gather",
    "all_reduce",
    "all_reduce_gemm_overlap",
    "all_to_all",
    "destroy_process_group",
    "initialize_process_group",
    "rank_environment",
    "reduce_scatter",
]
