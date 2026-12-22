from collections.abc import Sequence
from math import sqrt

from app.retrieval.embeddings import EmbeddingVector


class SimilarityError(ValueError):
    """Report invalid vectors or Top-K settings."""


def cosine_similarity(
    first: Sequence[float],
    second: Sequence[float],
) -> float:
    """Calculate cosine similarity without relying on a vector library."""
    if len(first) != len(second):
        raise SimilarityError("vector dimension mismatch")
    if not first:
        raise SimilarityError("vectors must not be empty")

    dot_product = sum(
        first_value * second_value
        for first_value, second_value in zip(first, second)
    )
    first_norm = sqrt(sum(value * value for value in first))
    second_norm = sqrt(sum(value * value for value in second))

    if first_norm == 0 or second_norm == 0:
        raise SimilarityError("zero vector has no cosine similarity")

    return dot_product / (first_norm * second_norm)


def top_k_positions(
    query_vector: EmbeddingVector,
    vectors: Sequence[EmbeddingVector],
    *,
    top_k: int,
) -> list[int]:
    """Rank candidate vector positions by cosine similarity."""
    if top_k <= 0:
        raise SimilarityError("top_k must be greater than 0")

    scored_positions = [
        (position, cosine_similarity(query_vector, vector))
        for position, vector in enumerate(vectors)
    ]
    scored_positions.sort(key=lambda item: (-item[1], item[0]))

    result_count = min(top_k, len(scored_positions))
    return [
        position
        for position, _ in scored_positions[:result_count]
    ]
