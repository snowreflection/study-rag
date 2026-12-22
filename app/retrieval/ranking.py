from collections.abc import Sequence

from app.retrieval.models import RetrievalResult


class RankingScaleError(ValueError):
    """Report invalid ranked data before score fusion."""


def reciprocal_rank_score(rank: int) -> float:
    """Convert a one-based rank to a score in the interval (0, 1]."""
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise RankingScaleError("rank must be an integer of at least 1")
    return 1.0 / rank


def reciprocal_rank_scores(
    results: Sequence[RetrievalResult],
) -> dict[str, float]:
    """Map chunk IDs to comparable scores without using raw retrieval scores."""
    scaled_scores: dict[str, float] = {}

    for expected_rank, result in enumerate(results, start=1):
        chunk_id = result.chunk.chunk_id
        if chunk_id in scaled_scores:
            raise RankingScaleError(f"duplicate chunk_id in ranking: {chunk_id}")
        if result.rank != expected_rank:
            raise RankingScaleError(
                "ranks must be ordered and contiguous from 1"
            )

        scaled_scores[chunk_id] = reciprocal_rank_score(result.rank)

    return scaled_scores
