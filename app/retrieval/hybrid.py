from collections.abc import Sequence
from math import isclose, isfinite

from app.retrieval.bm25_index import BM25ChunkIndex
from app.retrieval.embeddings import EmbeddingVector
from app.retrieval.faiss_index import FaissChunkIndex
from app.retrieval.models import RetrievalResult
from app.retrieval.ranking import reciprocal_rank_scores


class HybridRetrievalError(ValueError):
    """Report invalid hybrid retrieval configuration or candidate data."""


def _validate_weights(vector_weight: float, bm25_weight: float) -> None:
    weights = (vector_weight, bm25_weight)
    if any(
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not isfinite(weight)
        or not 0 <= weight <= 1
        for weight in weights
    ):
        raise HybridRetrievalError("weights must be finite numbers between 0 and 1")
    if not isclose(vector_weight + bm25_weight, 1.0):
        raise HybridRetrievalError("vector_weight and bm25_weight must sum to 1")


def fuse_retrieval_results(
    vector_results: Sequence[RetrievalResult],
    bm25_results: Sequence[RetrievalResult],
    *,
    vector_weight: float,
    bm25_weight: float,
    top_k: int,
) -> list[RetrievalResult]:
    """Fuse two rankings with weighted reciprocal-rank scores."""
    _validate_weights(vector_weight, bm25_weight)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise HybridRetrievalError("top_k must be a positive integer")

    vector_scores = reciprocal_rank_scores(vector_results)
    bm25_scores = reciprocal_rank_scores(bm25_results)
    chunks_by_id = {}

    for result in (*vector_results, *bm25_results):
        chunk_id = result.chunk.chunk_id
        existing = chunks_by_id.setdefault(chunk_id, result.chunk)
        if existing != result.chunk:
            raise HybridRetrievalError(
                f"conflicting chunk data for chunk_id: {chunk_id}"
            )

    fused_candidates = [
        (
            vector_weight * vector_scores.get(chunk_id, 0.0)
            + bm25_weight * bm25_scores.get(chunk_id, 0.0),
            chunk_id,
            chunk,
        )
        for chunk_id, chunk in chunks_by_id.items()
    ]
    fused_candidates.sort(key=lambda item: (-item[0], item[1]))

    return [
        RetrievalResult(chunk=chunk, score=score, rank=rank)
        for rank, (score, _, chunk) in enumerate(
            fused_candidates[:top_k],
            start=1,
        )
    ]


class HybridChunkIndex:
    """Search vector and BM25 indexes, then fuse their ranked candidates."""

    def __init__(
        self,
        vector_index: FaissChunkIndex,
        bm25_index: BM25ChunkIndex,
        *,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
    ) -> None:
        _validate_weights(vector_weight, bm25_weight)
        self._vector_index = vector_index
        self._bm25_index = bm25_index
        self._vector_weight = vector_weight
        self._bm25_weight = bm25_weight

    def search(
        self,
        query: str,
        query_vector: EmbeddingVector,
        *,
        top_k: int,
        candidate_k: int | None = None,
    ) -> list[RetrievalResult]:
        candidate_count = top_k if candidate_k is None else candidate_k
        if (
            isinstance(candidate_count, bool)
            or not isinstance(candidate_count, int)
            or candidate_count <= 0
        ):
            raise HybridRetrievalError("candidate_k must be a positive integer")

        vector_results = (
            self._vector_index.search_results(
                query_vector,
                top_k=candidate_count,
            )
            if self._vector_weight > 0
            else []
        )
        bm25_results = (
            self._bm25_index.search(query, top_k=candidate_count)
            if self._bm25_weight > 0
            else []
        )
        return fuse_retrieval_results(
            vector_results,
            bm25_results,
            vector_weight=self._vector_weight,
            bm25_weight=self._bm25_weight,
            top_k=top_k,
        )
