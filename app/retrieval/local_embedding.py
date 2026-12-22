from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from app.retrieval.embeddings import EmbeddingVector


MODEL_NAME = "BAAI/bge-small-zh-v1.5"
OUTPUT_DIMENSION = 512
DEFAULT_MODEL_CACHE = Path(__file__).resolve().parents[2] / ".cache" / "huggingface"


class EmbeddingModelError(RuntimeError):
    """The local embedding model could not load or encode text."""


class _EncodedVectors(Protocol):
    def tolist(self) -> list[list[float]]:
        ...


class _SentenceEncoder(Protocol):
    def encode(
        self,
        texts: list[str],
        *,
        normalize_embeddings: bool,
    ) -> _EncodedVectors:
        ...


def _load_model(cache_folder: Path, device: str) -> _SentenceEncoder:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        MODEL_NAME,
        cache_folder=str(cache_folder),
        device=device,
    )


class LocalChineseEmbedding:
    """Create normalized Chinese embeddings with a local BGE model."""

    model_name = MODEL_NAME
    output_dimension = OUTPUT_DIMENSION

    def __init__(
        self,
        *,
        cache_folder: str | Path = DEFAULT_MODEL_CACHE,
        device: str = "cpu",
    ) -> None:
        try:
            self._model = _load_model(Path(cache_folder), device)
        except Exception as error:
            raise EmbeddingModelError(
                f"failed to load local embedding model: {MODEL_NAME}"
            ) from error

    def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        text_batch = list(texts)
        if not text_batch:
            return []

        try:
            encoded = self._model.encode(
                text_batch,
                normalize_embeddings=True,
            )
            vectors = encoded.tolist()
        except Exception as error:
            raise EmbeddingModelError("failed to encode texts") from error

        if len(vectors) != len(text_batch):
            raise EmbeddingModelError(
                "embedding count mismatch: "
                f"expected {len(text_batch)}, got {len(vectors)}"
            )

        for vector in vectors:
            if len(vector) != OUTPUT_DIMENSION:
                raise EmbeddingModelError(
                    "embedding dimension mismatch: "
                    f"expected {OUTPUT_DIMENSION}, got {len(vector)}"
                )

        return vectors
