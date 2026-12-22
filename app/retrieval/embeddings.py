from collections.abc import Sequence
from typing import Protocol


EmbeddingVector = list[float]


class EmbeddingProvider(Protocol):
    """Convert each input text into one numeric vector."""

    def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        ...
