from collections.abc import Sequence
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class EvaluationMetricError(ValueError):
    """Raised when retrieval metrics cannot be computed from the given runs."""


class RetrievalEvaluationRun(BaseModel):
    """One retrieval result list and its fixed expected evidence."""

    model_config = ConfigDict(extra="forbid")

    case_id: NonEmptyStr
    expected_chunk_ids: list[NonEmptyStr] = Field(default_factory=list)
    retrieved_chunk_ids: list[NonEmptyStr] = Field(default_factory=list)
    duration_ms: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_unique_chunk_ids(self) -> "RetrievalEvaluationRun":
        if len(self.expected_chunk_ids) != len(set(self.expected_chunk_ids)):
            raise ValueError("expected chunk ids must be unique")
        if len(self.retrieved_chunk_ids) != len(set(self.retrieved_chunk_ids)):
            raise ValueError("retrieved chunk ids must be unique")
        return self


class RetrievalMetricSummary(BaseModel):
    """Macro retrieval quality and latency summary for one configuration."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int = Field(ge=1)
    scored_cases: int = Field(ge=1)
    k: int = Field(ge=1)
    recall_at_k: float = Field(ge=0, le=1, allow_inf_nan=False)
    mrr: float = Field(ge=0, le=1, allow_inf_nan=False)
    average_latency_ms: float = Field(ge=0, allow_inf_nan=False)
    max_latency_ms: float = Field(ge=0, allow_inf_nan=False)


def recall_at_k(
    expected_chunk_ids: Sequence[str],
    retrieved_chunk_ids: Sequence[str],
    *,
    k: int,
) -> float:
    """Return the share of expected chunks found in the first k results."""

    _validate_k(k)
    expected = _validated_ids(expected_chunk_ids, name="expected", allow_empty=False)
    retrieved = _validated_ids(retrieved_chunk_ids, name="retrieved", allow_empty=True)
    return len(set(expected) & set(retrieved[:k])) / len(expected)


def reciprocal_rank(
    expected_chunk_ids: Sequence[str],
    retrieved_chunk_ids: Sequence[str],
) -> float:
    """Return the reciprocal rank of the first expected chunk, or zero."""

    expected = set(
        _validated_ids(expected_chunk_ids, name="expected", allow_empty=False)
    )
    retrieved = _validated_ids(retrieved_chunk_ids, name="retrieved", allow_empty=True)
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in expected:
            return 1.0 / rank
    return 0.0


def summarize_retrieval_runs(
    runs: Sequence[RetrievalEvaluationRun],
    *,
    k: int,
) -> RetrievalMetricSummary:
    """Average answerable-case retrieval metrics and all-case latency."""

    _validate_k(k)
    if not runs:
        raise EvaluationMetricError("runs must not be empty")

    answerable_runs = [run for run in runs if run.expected_chunk_ids]
    if not answerable_runs:
        raise EvaluationMetricError("at least one run must have expected chunks")

    recall_scores = [
        recall_at_k(
            run.expected_chunk_ids,
            run.retrieved_chunk_ids,
            k=k,
        )
        for run in answerable_runs
    ]
    reciprocal_ranks = [
        reciprocal_rank(run.expected_chunk_ids, run.retrieved_chunk_ids)
        for run in answerable_runs
    ]
    durations = [run.duration_ms for run in runs]

    return RetrievalMetricSummary(
        total_cases=len(runs),
        scored_cases=len(answerable_runs),
        k=k,
        recall_at_k=sum(recall_scores) / len(recall_scores),
        mrr=sum(reciprocal_ranks) / len(reciprocal_ranks),
        average_latency_ms=sum(durations) / len(durations),
        max_latency_ms=max(durations),
    )


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise EvaluationMetricError("k must be a positive integer")


def _validated_ids(
    chunk_ids: Sequence[str],
    *,
    name: str,
    allow_empty: bool,
) -> list[str]:
    normalized = [chunk_id.strip() for chunk_id in chunk_ids]
    if not allow_empty and not normalized:
        raise EvaluationMetricError(f"{name} chunk ids must not be empty")
    if any(not chunk_id for chunk_id in normalized):
        raise EvaluationMetricError(f"{name} chunk ids must not contain blank values")
    if len(normalized) != len(set(normalized)):
        raise EvaluationMetricError(f"{name} chunk ids must be unique")
    return normalized
