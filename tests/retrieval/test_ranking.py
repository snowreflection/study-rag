import pytest

from app.ingestion.models import Chunk
from app.retrieval.models import RetrievalResult
from app.retrieval.ranking import (
    RankingScaleError,
    reciprocal_rank_score,
    reciprocal_rank_scores,
)


def _result(index: int, *, score: float, rank: int) -> RetrievalResult:
    return RetrievalResult(
        chunk=Chunk(
            chunk_id=f"chunk-{index}",
            document_id="document-test",
            content=f"正文{index}",
            source="notes.md",
            position=index,
        ),
        score=score,
        rank=rank,
    )


@pytest.mark.parametrize(
    ("rank", "expected"),
    [(1, 1.0), (2, 0.5), (3, pytest.approx(1 / 3))],
)
def test_reciprocal_rank_score_uses_one_based_rank(
    rank: int,
    expected: float,
) -> None:
    assert reciprocal_rank_score(rank) == expected


@pytest.mark.parametrize("rank", [0, -1, True, 1.5])
def test_reciprocal_rank_score_rejects_invalid_rank(rank: object) -> None:
    with pytest.raises(RankingScaleError, match="rank"):
        reciprocal_rank_score(rank)  # type: ignore[arg-type]


def test_reciprocal_rank_scores_ignore_incomparable_raw_scores() -> None:
    vector_results = [
        _result(0, score=0.82, rank=1),
        _result(1, score=0.70, rank=2),
    ]
    bm25_results = [
        _result(0, score=20.0, rank=1),
        _result(1, score=5.0, rank=2),
    ]

    assert reciprocal_rank_scores(vector_results) == {
        "chunk-0": 1.0,
        "chunk-1": 0.5,
    }
    assert reciprocal_rank_scores(bm25_results) == reciprocal_rank_scores(
        vector_results
    )


def test_reciprocal_rank_scores_accept_empty_results() -> None:
    assert reciprocal_rank_scores([]) == {}


def test_reciprocal_rank_scores_reject_duplicate_chunk_ids() -> None:
    first = _result(0, score=0.9, rank=1)
    duplicate = first.model_copy(update={"score": 0.8, "rank": 2})

    with pytest.raises(RankingScaleError, match="duplicate chunk_id"):
        reciprocal_rank_scores([first, duplicate])


@pytest.mark.parametrize("ranks", [(1, 3), (2, 1), (1, 1)])
def test_reciprocal_rank_scores_require_ordered_contiguous_ranks(
    ranks: tuple[int, int],
) -> None:
    with pytest.raises(RankingScaleError, match="ordered and contiguous"):
        reciprocal_rank_scores(
            [
                _result(0, score=0.9, rank=ranks[0]),
                _result(1, score=8.0, rank=ranks[1]),
            ]
        )
