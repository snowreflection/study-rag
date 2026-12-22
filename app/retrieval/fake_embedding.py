from collections.abc import Sequence

from app.retrieval.embeddings import EmbeddingVector


class FakeEmbedding:
    """Create deterministic vectors for offline tests."""

    def __init__(self, dimension: int = 3) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be greater than 0")

        self.dimension = dimension

    def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        vectors: list[EmbeddingVector] = []

        for text in texts:
            vector = [0.0] * self.dimension

            for index, character in enumerate(text):
                bucket = index % self.dimension
                vector[bucket] += float(ord(character))

            vectors.append(vector)

        return vectors
