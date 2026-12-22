import math

import pytest
from pydantic import ValidationError

from app.ingestion.models import Chunk
from app.retrieval.models import RetrievalResult


def _chunk() -> Chunk:
    return Chunk(
        chunk_id="chunk-001",
        document_id="document-001",
        content="事务可以回滚。",
        source="database.md",
        position=0,
    )


def test_retrieval_result_carries_chunk_score_and_rank() -> None:
    result = RetrievalResult(chunk=_chunk(), score=-0.2, rank=1)

    assert result.chunk.source == "database.md"
    assert result.score == -0.2
    assert result.rank == 1


def test_retrieval_result_rejects_rank_zero() -> None:
    with pytest.raises(ValidationError):
        RetrievalResult(chunk=_chunk(), score=0.5, rank=0)


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf])
def test_retrieval_result_rejects_non_finite_score(score: float) -> None:
    with pytest.raises(ValidationError):
        RetrievalResult(chunk=_chunk(), score=score, rank=1)


def test_retrieval_result_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        RetrievalResult(
            chunk=_chunk(),
            score=0.5,
            rank=1,
            source="duplicated-source.md",
        )
