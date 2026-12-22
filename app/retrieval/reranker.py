from collections.abc import Sequence
from typing import Protocol

from app.retrieval.models import RetrievalResult


class RerankerError(Exception):
    """Report invalid reranker input, output, or provider failures."""


class Reranker(Protocol):
    """Reorder and rescore an existing retrieval candidate set."""

    def rerank(
        self,
        question: str,
        results: Sequence[RetrievalResult],
    ) -> list[RetrievalResult]:
        ...


def apply_reranker(
    question: str,
    results: Sequence[RetrievalResult],
    *,
    reranker: Reranker | None,
    enabled: bool,
    top_k: int,
) -> list[RetrievalResult]:
    """Optionally rerank candidates while preserving their exact identity set."""
    if not isinstance(enabled, bool):
        raise RerankerError("enabled must be a boolean")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise RerankerError("top_k must be a positive integer")

    original_results = list(results)
    if not enabled or not original_results:
        return original_results[:top_k]
    if reranker is None:
        raise RerankerError("an enabled reranker requires a provider")
    if not question or not question.strip():
        raise RerankerError("question cannot be empty")

    try:
        reranked_results = list(reranker.rerank(question, original_results))
    except RerankerError:
        raise
    except Exception as error:
        raise RerankerError("reranker provider failed") from error

    _validate_candidate_set(original_results, reranked_results)
    return [
        result.model_copy(update={"rank": rank})
        for rank, result in enumerate(reranked_results[:top_k], start=1)
    ]


def _validate_candidate_set(
    original_results: Sequence[RetrievalResult],
    reranked_results: Sequence[RetrievalResult],
) -> None:
    input_ids = [result.chunk.chunk_id for result in original_results]
    output_ids = [result.chunk.chunk_id for result in reranked_results]

    if len(input_ids) != len(set(input_ids)):
        raise RerankerError("input contains duplicate chunks")
    if len(output_ids) != len(set(output_ids)):
        raise RerankerError("reranker returned duplicate chunks")
    if set(output_ids) != set(input_ids):
        raise RerankerError("reranker changed the candidate set")

    chunks_by_id = {
        result.chunk.chunk_id: result.chunk for result in original_results
    }
    for result in reranked_results:
        if result.chunk != chunks_by_id[result.chunk.chunk_id]:
            raise RerankerError("reranker changed candidate chunk data")
