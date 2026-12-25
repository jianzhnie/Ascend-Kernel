"""Validation platform tests, including deliberate numerical corruption."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from ascendkernel.core.contracts.common import is_finite
from ascendkernel.core.dispatch.gemm import select_gemm_backend
from benchmarks.validation.comparator import assert_numerically_close, load_tolerance
from benchmarks.validation.evidence import EvidenceReport, write_evidence
from benchmarks.validation.gradcheck import check_dense_gemm_gradients
from benchmarks.validation.inputs import make_gemm_inputs
from benchmarks.validation.performance import compare_latency
from benchmarks.validation.release import check_task_evidence
from benchmarks.validation.timing import measure_latency
from benchmarks.validation.tolerances import BF16_GEMM_V1, BF16_GEMM_V2
from benchmarks.validation.trace import (
    AssignmentID,
    replay_dense_gemm_trace,
    validate_assignments,
)


def test_versioned_gemm_limits(tmp_path: Path) -> None:
    assert BF16_GEMM_V1.max_absolute_error_max == 0.05
    assert BF16_GEMM_V2 == replace(
        BF16_GEMM_V1, version=2, max_absolute_error_max=0.0625
    )
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(asdict(BF16_GEMM_V2)))
    assert load_tolerance(path) == BF16_GEMM_V2


def test_reference_passes_independent_fp64_gradcheck() -> None:
    check_dense_gemm_gradients()


def test_comparator_rejects_shifted_output() -> None:
    reference = torch.ones((8, 8), dtype=torch.float64)
    with pytest.raises(AssertionError, match="relative L2"):
        assert_numerically_close(reference + 1, reference, BF16_GEMM_V1)


def test_comparator_rejects_incorrect_input_gradient() -> None:
    output_gradient = torch.randn((3, 2), dtype=torch.float64)
    weight = torch.randn((2, 4), dtype=torch.float64)
    reference = output_gradient @ weight
    incorrect = output_gradient @ weight + 0.1
    with pytest.raises(AssertionError):
        assert_numerically_close(incorrect, reference, BF16_GEMM_V1)


def test_comparator_handles_zero_norm_reference() -> None:
    zeros = torch.zeros((2, 3), dtype=torch.float64)
    metrics = assert_numerically_close(zeros, zeros, BF16_GEMM_V1)
    assert metrics.relative_l2 == 0
    assert metrics.cosine == 1


def test_input_generator_is_reproducible() -> None:
    first = make_gemm_inputs(3, 2, 4, torch.bfloat16, torch.device("cpu"), 42)
    second = make_gemm_inputs(3, 2, 4, torch.bfloat16, torch.device("cpu"), 42)
    torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
    torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)


def test_benchmark_returns_finite_latency_distribution() -> None:
    input_tensor, weight = make_gemm_inputs(
        3, 2, 4, torch.bfloat16, torch.device("cpu"), 42
    )
    backend = select_gemm_backend("reference", "cpu")
    statistics = measure_latency(
        lambda: backend.forward(input_tensor, weight),
        "cpu",
        warmup_iterations=1,
        measured_iterations=3,
    )
    assert statistics.p50_microseconds > 0
    assert statistics.p99_microseconds >= statistics.p50_microseconds


def test_duplicate_assignment_is_rejected() -> None:
    assignment = AssignmentID(source_rank=0, token_id=1, expert_id=2, topk_slot=0)
    with pytest.raises(ValueError, match="duplicate"):
        validate_assignments([assignment, assignment])


def test_trace_replay_matches_reference(tmp_path: Path) -> None:
    trace_path = tmp_path / "gemm.json"
    trace_path.write_text(
        json.dumps(
            [{"row_count": 3, "output_columns": 2, "reduction_size": 4, "seed": 42}]
        )
    )
    outputs = replay_dense_gemm_trace(
        trace_path, select_gemm_backend("reference", "cpu")
    )
    assert outputs[0].shape == (3, 2)


def test_evidence_generator_preserves_unexecuted_state(tmp_path: Path) -> None:
    output_path = tmp_path / "evidence.json"
    report = EvidenceReport(
        task_id="T02",
        operator=None,
        status="BLOCKED",
        command="not executed",
        backend_requested="cann",
        backend_actual=None,
        passed=0,
        failed=0,
        skipped=1,
        required_skipped=1,
        executed=False,
        artifacts=[],
        blockers=["device unavailable"],
    )
    write_evidence(report, output_path)
    payload = json.loads(output_path.read_text())
    assert payload["status"] == "BLOCKED"
    assert payload["tests"]["required_skipped"] == 1
    assert payload["execution"]["backend_actual"] is None


def test_evidence_generator_accepts_real_results_and_rejects_false_verified(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "evidence.json"
    report = EvidenceReport(
        task_id="T30",
        operator="deep_select_topk",
        status="VERIFIED",
        command="pytest tests/api/test_deep_select.py -q",
        backend_requested="native",
        backend_actual="native",
        passed=9,
        failed=0,
        skipped=0,
        required_skipped=0,
        executed=True,
        artifacts=["tests/api/test_deep_select.py"],
        blockers=[],
    )
    write_evidence(report, output_path)
    payload = json.loads(output_path.read_text())
    assert payload["status"] == "VERIFIED"
    assert payload["tests"]["passed"] == 9
    assert payload["execution"]["backend_actual"] == "native"
    for field_name, invalid_value in (
        ("executed", False),
        ("failed", 1),
        ("required_skipped", 1),
        ("backend_actual", None),
    ):
        with pytest.raises(ValueError):
            write_evidence(replace(report, **{field_name: invalid_value}), output_path)


def test_release_gate_rejects_required_skips(tmp_path: Path) -> None:
    payload = {
        "status": "VERIFIED",
        "tests": {"executed": True, "failed": 0, "required_skipped": 0},
        "artifacts": [],
    }
    for task_id in (
        "T00",
        "T01",
        "T02",
        "T10",
        "T11",
        "T12",
        "T20",
        "T30",
        "T31",
        "T32",
    ):
        task_directory = tmp_path / "reports" / task_id
        task_directory.mkdir(parents=True)
        (task_directory / "evidence.json").write_text(json.dumps(payload))
    assert check_task_evidence(tmp_path) == []
    payload["tests"]["required_skipped"] = 1
    (tmp_path / "reports" / "T00" / "evidence.json").write_text(json.dumps(payload))
    assert check_task_evidence(tmp_path) == ["T00: required tests were skipped"]


def test_latency_comparison_applies_explicit_regression_budget() -> None:
    improvement = compare_latency(679.2475, 591.2435)
    assert improvement.accepted
    assert improvement.speedup > 1
    assert compare_latency(100, 105).accepted
    regression = compare_latency(100, 105.01)
    assert not regression.accepted
    assert regression.regression_percent > 5


@pytest.mark.parametrize(
    ("baseline", "candidate", "budget"),
    [(0, 1, 5), (1, 0, 5), (1, float("nan"), 5), (1, 1, -1)],
)
def test_latency_comparison_rejects_invalid_inputs(
    baseline: float, candidate: float, budget: float
) -> None:
    with pytest.raises(ValueError):
        compare_latency(baseline, candidate, budget)


def test_finite_cache_tracks_tensor_version(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original_isfinite = torch.isfinite

    def tracked_isfinite(input_tensor: torch.Tensor) -> torch.Tensor:
        calls.append(input_tensor._version)
        return original_isfinite(input_tensor)

    monkeypatch.setattr(torch, "isfinite", tracked_isfinite)
    input_tensor = torch.ones((2, 3))
    assert is_finite(input_tensor)
    assert is_finite(input_tensor)
    assert len(calls) == 1
    input_tensor.add_(1)
    assert is_finite(input_tensor)
    assert len(calls) == 2
    input_tensor[0, 0] = float("nan")
    assert not is_finite(input_tensor)
    assert len(calls) == 3
