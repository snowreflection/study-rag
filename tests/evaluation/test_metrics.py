import pytest
from pydantic import ValidationError

from app.evaluation.metrics import (
    EvaluationMetricError,
    RetrievalEvaluationRun,
    recall_at_k,
    reciprocal_rank,
    summarize_retrieval_runs,
)


def _run(
    case_id: str,
    expected: list[str],
    retrieved: list[str],
    duration_ms: float,
) -> RetrievalEvaluationRun:
    return RetrievalEvaluationRun(
        case_id=case_id,
        expected_chunk_ids=expected,
        retrieved_chunk_ids=retrieved,
        duration_ms=duration_ms,
    )


@pytest.mark.parametrize(
    "expected, retrieved, k, expected_score",
    [
        (["A", "B"], ["A", "C", "D"], 3, 0.5),
        (["A", "B"], ["B", "A", "D"], 3, 1.0),
        (["A", "B", "C"], ["A", "D"], 2, 1 / 3),
        (["A"], [], 3, 0.0),
    ],
)
def test_recall_at_k_is_hand_calculable(
    expected: list[str],
    retrieved: list[str],
    k: int,
    expected_score: float,
) -> None:
    assert recall_at_k(expected, retrieved, k=k) == pytest.approx(expected_score)


@pytest.mark.parametrize(
    "retrieved, expected_score",
    [
        (["A", "B"], 1.0),
        (["X", "A", "B"], 0.5),
        (["X", "Y", "B", "A"], 1 / 3),
        (["X", "Y"], 0.0),
    ],
)
def test_reciprocal_rank_uses_first_relevant_result(
    retrieved: list[str],
    expected_score: float,
) -> None:
    assert reciprocal_rank(["A", "B"], retrieved) == pytest.approx(expected_score)


def test_summary_skips_unanswerable_metrics_but_keeps_its_latency() -> None:
    runs = [
        _run("partial", ["A", "B"], ["X", "A"], 10.0),
        _run("complete", ["A"], ["A"], 20.0),
        _run("refusal", [], [], 30.0),
    ]

    summary = summarize_retrieval_runs(runs, k=2)

    assert summary.total_cases == 3
    assert summary.scored_cases == 2
    assert summary.recall_at_k == pytest.approx(0.75)
    assert summary.mrr == pytest.approx(0.75)
    assert summary.average_latency_ms == pytest.approx(20.0)
    assert summary.max_latency_ms == pytest.approx(30.0)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_recall_at_k_rejects_invalid_k(k: object) -> None:
    with pytest.raises(EvaluationMetricError, match="positive integer"):
        recall_at_k(["A"], ["A"], k=k)  # type: ignore[arg-type]


def test_summary_rejects_empty_runs() -> None:
    with pytest.raises(EvaluationMetricError, match="runs must not be empty"):
        summarize_retrieval_runs([], k=1)


def test_summary_rejects_runs_without_answerable_case() -> None:
    with pytest.raises(EvaluationMetricError, match="expected chunks"):
        summarize_retrieval_runs([_run("refusal", [], [], 1.0)], k=1)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("expected_chunk_ids", ["A", "A"], "expected chunk ids must be unique"),
        ("retrieved_chunk_ids", ["A", "A"], "retrieved chunk ids must be unique"),
    ],
)
def test_retrieval_evaluation_run_rejects_duplicate_chunk_ids(
    field: str,
    value: list[str],
    message: str,
) -> None:
    data = {
        "case_id": "duplicate",
        "expected_chunk_ids": ["A"],
        "retrieved_chunk_ids": ["A"],
        "duration_ms": 1.0,
    }
    data[field] = value

    with pytest.raises(ValidationError, match=message):
        RetrievalEvaluationRun.model_validate(data)
