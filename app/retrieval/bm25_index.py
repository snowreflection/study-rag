import re
from collections import Counter
from collections.abc import Sequence
from math import isfinite, log

from app.ingestion.models import Chunk
from app.retrieval.models import RetrievalResult


_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


class BM25IndexError(ValueError):
    """Report invalid data passed to the BM25 chunk index."""


def tokenize(text: str) -> list[str]:
    """Split code-like identifiers and Chinese text without extra packages."""
    return _TOKEN_PATTERN.findall(text.lower())


class BM25ChunkIndex:
    """Rank chunks with BM25 keyword relevance."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        if not chunks:
            raise BM25IndexError("at least one chunk is required")
        if not isfinite(k1) or k1 <= 0:
            raise BM25IndexError("k1 must be a finite number greater than 0")
        if not isfinite(b) or not 0 <= b <= 1:
            raise BM25IndexError("b must be a finite number between 0 and 1")

        token_counts = [Counter(tokenize(chunk.content)) for chunk in chunks]
        document_lengths = [sum(counts.values()) for counts in token_counts]
        total_tokens = sum(document_lengths)
        if total_tokens == 0:
            raise BM25IndexError("chunks must contain at least one searchable token")

        document_frequencies: Counter[str] = Counter()
        for counts in token_counts:
            document_frequencies.update(counts.keys())

        self._chunks = tuple(chunks)
        self._token_counts = tuple(token_counts)
        self._document_lengths = tuple(document_lengths)
        self._document_frequencies = document_frequencies
        self._average_length = total_tokens / len(chunks)
        self._k1 = k1
        self._b = b

    @property
    def count(self) -> int:
        return len(self._chunks)

    def search(self, query: str, *, top_k: int) -> list[RetrievalResult]:
        if top_k <= 0:
            raise BM25IndexError("top_k must be greater than 0")

        query_tokens = set(tokenize(query))
        if not query_tokens:
            raise BM25IndexError("query must contain at least one searchable token")

        scored_positions: list[tuple[float, int]] = []
        for position, counts in enumerate(self._token_counts):
            score = self._score_document(
                query_tokens,
                counts,
                self._document_lengths[position],
            )
            if score > 0:
                scored_positions.append((score, position))

        scored_positions.sort(key=lambda item: (-item[0], item[1]))
        return [
            RetrievalResult(
                chunk=self._chunks[position],
                score=score,
                rank=rank,
            )
            for rank, (score, position) in enumerate(
                scored_positions[:top_k],
                start=1,
            )
        ]

    def _score_document(
        self,
        query_tokens: set[str],
        counts: Counter[str],
        document_length: int,
    ) -> float:
        score = 0.0
        document_count = self.count
        length_ratio = document_length / self._average_length

        for token in query_tokens:
            term_frequency = counts[token]
            if term_frequency == 0:
                continue

            document_frequency = self._document_frequencies[token]
            inverse_document_frequency = log(
                1
                + (document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            saturation = (
                term_frequency * (self._k1 + 1)
                / (
                    term_frequency
                    + self._k1
                    * (1 - self._b + self._b * length_ratio)
                )
            )
            score += inverse_document_frequency * saturation

        return score
