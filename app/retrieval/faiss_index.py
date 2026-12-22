from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np

from app.ingestion.models import Chunk
from app.retrieval.embeddings import EmbeddingVector
from app.retrieval.models import RetrievalResult


class FaissIndexError(ValueError):
    """Report invalid data passed to the FAISS chunk index."""


class FaissChunkIndex:
    """Keep FAISS vector positions aligned with their source chunks."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[EmbeddingVector],
    ) -> None:
        if len(chunks) != len(vectors):
            raise FaissIndexError("chunk and vector count mismatch")
        if not chunks:
            raise FaissIndexError("at least one chunk and vector are required")

        try:
            vector_array = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise FaissIndexError("vectors must form a numeric matrix") from error

        if vector_array.ndim != 2 or vector_array.shape[1] == 0:
            raise FaissIndexError("vectors must form a non-empty 2D matrix")
        if not np.isfinite(vector_array).all():
            raise FaissIndexError("vectors must contain only finite numbers")

        self._chunks = tuple(chunks)
        self._index = faiss.IndexFlatIP(vector_array.shape[1])
        self._index.add(vector_array)

    @property
    def count(self) -> int:
        return self._index.ntotal

    @property
    def dimension(self) -> int:
        return self._index.d

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self._chunks

    def write(self, path: str | Path) -> None:
        """Write the native FAISS index without duplicating Chunk metadata."""

        try:
            faiss.write_index(self._index, str(path))
        except RuntimeError as error:
            raise FaissIndexError(f"failed to write FAISS index: {path}") from error

    @classmethod
    def read(
        cls,
        path: str | Path,
        chunks: Sequence[Chunk],
    ) -> "FaissChunkIndex":
        """Restore a native FAISS index and its position-aligned Chunks."""

        try:
            loaded_index = faiss.read_index(str(path))
        except RuntimeError as error:
            raise FaissIndexError(f"failed to read FAISS index: {path}") from error

        if loaded_index.ntotal != len(chunks):
            raise FaissIndexError("persisted index and chunk count mismatch")
        if loaded_index.d <= 0:
            raise FaissIndexError("persisted index dimension must be greater than 0")
        if loaded_index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise FaissIndexError("persisted index must use inner product")

        restored = cls.__new__(cls)
        restored._chunks = tuple(chunks)
        restored._index = loaded_index
        return restored

    def search(
        self,
        query_vector: EmbeddingVector,
        *,
        top_k: int,
    ) -> list[Chunk]:
        return [
            result.chunk
            for result in self.search_results(query_vector, top_k=top_k)
        ]

    def search_results(
        self,
        query_vector: EmbeddingVector,
        *,
        top_k: int,
    ) -> list[RetrievalResult]:
        """Return ranked chunks together with their FAISS similarity scores."""
        if top_k <= 0:
            raise FaissIndexError("top_k must be greater than 0")

        try:
            query_array = np.asarray([query_vector], dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise FaissIndexError("query vector must be numeric") from error

        if query_array.shape != (1, self.dimension):
            raise FaissIndexError(
                f"query dimension mismatch: expected {self.dimension}"
            )
        if not np.isfinite(query_array).all():
            raise FaissIndexError("query vector must contain only finite numbers")

        result_count = min(top_k, self.count)
        scores, positions = self._index.search(query_array, result_count)
        return [
            RetrievalResult(
                chunk=self._chunks[position],
                score=float(score),
                rank=rank,
            )
            for rank, (score, position) in enumerate(
                zip(scores[0], positions[0], strict=True),
                start=1,
            )
        ]
