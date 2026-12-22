import math

import pytest
from pydantic import ValidationError

from app.generation.models import Answer, Citation
from app.ingestion.models import Chunk
from app.retrieval.models import RetrievalResult


def _retrieval_result() -> RetrievalResult:
    chunk = Chunk(
        chunk_id="chunk-001",
        document_id="document-001",
        content="事务可以回滚。",
        source="database.md",
        position=0,
    )
    return RetrievalResult(chunk=chunk, score=0.91, rank=1)


def test_answer_carries_evidence_citations_status_and_duration() -> None:
    result = _retrieval_result()
    citation = Citation(
        sentence="事务可以回滚。",
        chunk_ids=[result.chunk.chunk_id],
    )

    answer = Answer(
        text="事务可以回滚。[来源1]",
        retrieval_results=[result],
        citations=[citation],
        refused=False,
        duration_ms=12.5,
    )

    assert answer.retrieval_results == [result]
    assert answer.citations == [citation]
    assert answer.refused is False
    assert answer.duration_ms == 12.5


def test_refused_answer_can_keep_candidates_without_citations() -> None:
    result = _retrieval_result()

    answer = Answer(
        text="根据现有资料无法回答",
        retrieval_results=[result],
        citations=[],
        refused=True,
        duration_ms=8.0,
    )

    assert answer.retrieval_results == [result]
    assert answer.citations == []
    assert answer.refused is True


def test_answer_rejects_blank_text() -> None:
    with pytest.raises(ValidationError):
        Answer(
            text="   ",
            retrieval_results=[],
            citations=[],
            refused=True,
            duration_ms=0,
        )


def test_citation_rejects_blank_sentence() -> None:
    with pytest.raises(ValidationError):
        Citation(
            sentence="   ",
            chunk_ids=["chunk-001"],
        )


def test_citation_rejects_empty_chunk_ids() -> None:
    with pytest.raises(ValidationError):
        Citation(sentence="事务可以回滚。", chunk_ids=[])


def test_citation_rejects_blank_chunk_id() -> None:
    with pytest.raises(ValidationError):
        Citation(sentence="事务可以回滚。", chunk_ids=["   "])


def test_citation_rejects_duplicate_chunk_ids() -> None:
    with pytest.raises(ValidationError, match="must not contain duplicates"):
        Citation(
            sentence="事务可以回滚。",
            chunk_ids=["chunk-001", "chunk-001"],
        )


def test_answer_rejects_citation_to_unknown_chunk() -> None:
    with pytest.raises(ValidationError, match="unknown chunk ids: chunk-999"):
        Answer(
            text="事务可以回滚。[来源1]",
            retrieval_results=[_retrieval_result()],
            citations=[
                Citation(
                    sentence="事务可以回滚。",
                    chunk_ids=["chunk-999"],
                )
            ],
            refused=False,
            duration_ms=1.0,
        )


@pytest.mark.parametrize("duration_ms", [-0.1, math.nan, math.inf])
def test_answer_rejects_invalid_duration(duration_ms: float) -> None:
    with pytest.raises(ValidationError):
        Answer(
            text="根据现有资料无法回答",
            retrieval_results=[],
            citations=[],
            refused=True,
            duration_ms=duration_ms,
        )


def test_answer_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Answer(
            text="根据现有资料无法回答",
            retrieval_results=[],
            citations=[],
            refused=True,
            duration_ms=1.0,
            source="duplicated-source.md",
        )
