"""Assignment conservation checks and deterministic dense GEMM trace replay."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from ascendkernel.core.dispatch.gemm import GemmBackend
from benchmarks.validation.inputs import make_gemm_inputs


@dataclass(frozen=True, kw_only=True)
class AssignmentID:
    source_rank: int
    token_id: int
    expert_id: int
    topk_slot: int


def validate_assignments(assignments: list[AssignmentID]) -> None:
    if len(set(assignments)) != len(assignments):
        raise ValueError("duplicate communication assignment ID")


def replay_dense_gemm_trace(
    trace_path: Path, backend: GemmBackend
) -> list[torch.Tensor]:
    raw_trace: object = json.loads(trace_path.read_text())
    if not isinstance(raw_trace, list):
        raise ValueError("trace must contain a list of GEMM records")
    outputs = []
    for record in raw_trace:
        if not isinstance(record, dict):
            raise ValueError("each trace record must be an object")
        try:
            row_count = record["row_count"]
            output_columns = record["output_columns"]
            reduction_size = record["reduction_size"]
            seed = record["seed"]
        except KeyError as error:
            raise ValueError(f"missing trace field {error.args[0]}") from error
        if not all(
            isinstance(value, int)
            for value in (row_count, output_columns, reduction_size, seed)
        ):
            raise ValueError("trace dimensions and seed must be integers")
        input_tensor, weight = make_gemm_inputs(
            row_count,
            output_columns,
            reduction_size,
            torch.bfloat16,
            torch.device("cpu"),
            seed,
        )
        outputs.append(backend.forward(input_tensor, weight))
    return outputs
