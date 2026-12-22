from collections.abc import Sequence

from app.retrieval.models import RetrievalResult
from app.retrieval.reranker import RerankerError


class FakeReranker:
    """Apply deterministic chunk scores for offline reranker tests."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.call_history: list[tuple[str, list[str]]] = []

    def rerank(
        self,
        question: str,
        results: Sequence[RetrievalResult],
    ) -> list[RetrievalResult]:
        chunk_ids = [result.chunk.chunk_id for result in results]
        missing_ids = [chunk_id for chunk_id in chunk_ids if chunk_id not in self.scores]
        if missing_ids:
            raise RerankerError(
                f"missing fake reranker scores for: {', '.join(missing_ids)}"
            )

        self.call_history.append((question, chunk_ids))
        rescored = [
            result.model_copy(update={"score": self.scores[result.chunk.chunk_id]})
            for result in results
        ]
        rescored.sort(key=lambda result: (-result.score, result.chunk.chunk_id))
        return [
            result.model_copy(update={"rank": rank})
            for rank, result in enumerate(rescored, start=1)
        ]
