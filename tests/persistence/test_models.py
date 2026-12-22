from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.persistence.models import (
    ChunkRecord,
    DocumentRecord,
    EvaluationRecord,
    QueryHitRecord,
    QueryRecord,
)


NOW = datetime(2026, 9, 1, tzinfo=UTC)


def test_document_record_normalizes_text_fields() -> None:
    record = DocumentRecord(
        document_id=" doc-001 ",
        source=" notes.txt ",
        content_hash=" hash-001 ",
        title=None,
        created_at=NOW,
    )

    assert record.document_id == "doc-001"
    assert record.source == "notes.txt"
    assert record.content_hash == "hash-001"


def test_document_record_rejects_blank_source() -> None:
    with pytest.raises(ValidationError):
        DocumentRecord(
            document_id="doc-001",
            source="   ",
            content_hash="hash-001",
            created_at=NOW,
        )


def test_chunk_record_accepts_position_zero() -> None:
    record = ChunkRecord(
        chunk_id="chunk-001",
        document_id="doc-001",
        position=0,
        content="first chunk",
    )

    assert record.position == 0


def test_chunk_record_rejects_negative_position() -> None:
    with pytest.raises(ValidationError):
        ChunkRecord(
            chunk_id="chunk-001",
            document_id="doc-001",
            position=-1,
            content="first chunk",
        )


def test_query_record_accepts_refusal_and_zero_duration() -> None:
    record = QueryRecord(
        query_id="query-001",
        question="What is missing?",
        answer_text="The available material cannot answer this question.",
        refused=True,
        duration_ms=0,
        created_at=NOW,
    )

    assert record.refused is True


def test_failed_query_requires_only_error_fields() -> None:
    record = QueryRecord(
        query_id="query-001",
        question="question",
        status="failed",
        duration_ms=1.5,
        error_type="LLMError",
        error_message="LLM provider failed",
        created_at=NOW,
    )

    assert record.answer_text is None
    assert record.refused is None


def test_successful_query_rejects_error_fields() -> None:
    with pytest.raises(ValidationError):
        QueryRecord(
            query_id="query-001",
            question="question",
            answer_text="answer",
            refused=False,
            duration_ms=1.5,
            error_type="LLMError",
            error_message="LLM provider failed",
            created_at=NOW,
        )


def test_query_hit_requires_one_based_rank_and_finite_score() -> None:
    hit = QueryHitRecord(
        query_id="query-001",
        chunk_id="chunk-001",
        score=-0.2,
        rank=1,
    )

    assert hit.score == -0.2

    with pytest.raises(ValidationError):
        QueryHitRecord(
            query_id="query-001",
            chunk_id="chunk-001",
            score=float("nan"),
            rank=0,
        )


@pytest.mark.parametrize("duration_ms", [-0.1, float("inf"), float("nan")])
def test_query_record_rejects_invalid_duration(duration_ms: float) -> None:
    with pytest.raises(ValidationError):
        QueryRecord(
            query_id="query-001",
            question="question",
            answer_text="answer",
            refused=False,
            duration_ms=duration_ms,
            created_at=NOW,
        )


@pytest.mark.parametrize(
    ("recall_at_k", "reciprocal_rank"),
    [(-0.1, 0.5), (1.1, 0.5), (0.5, -0.1), (0.5, 1.1)],
)
def test_evaluation_record_rejects_metrics_outside_unit_interval(
    recall_at_k: float,
    reciprocal_rank: float,
) -> None:
    with pytest.raises(ValidationError):
        EvaluationRecord(
            evaluation_id="evaluation-001",
            query_id="query-001",
            case_id="case-001",
            recall_at_k=recall_at_k,
            reciprocal_rank=reciprocal_rank,
            created_at=NOW,
        )


def test_persistence_records_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        DocumentRecord(
            document_id="doc-001",
            source="notes.txt",
            content_hash="hash-001",
            created_at=NOW,
            unknown="value",
        )
