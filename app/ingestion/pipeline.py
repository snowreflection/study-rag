from functools import partial
from pathlib import Path

from app.core.external_calls import ExternalCallPolicy, call_sync_with_retry
from app.ingestion.chunking import split_document
from app.ingestion.loaders import load_document
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.faiss_index import FaissChunkIndex


def index_document(
    path: str | Path,
    embedding_provider: EmbeddingProvider,
    *,
    chunk_size: int,
    overlap: int,
) -> FaissChunkIndex:
    """Load one document, split it, embed its chunks, and build an index."""
    document = load_document(path)
    chunks = split_document(
        document,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    texts = [chunk.content for chunk in chunks]
    vectors = embedding_provider.embed(texts)
    return FaissChunkIndex(chunks, vectors)


async def index_document_async(
    path: str | Path,
    embedding_provider: EmbeddingProvider,
    *,
    chunk_size: int,
    overlap: int,
    call_policy: ExternalCallPolicy,
) -> FaissChunkIndex:
    """Index a document without blocking the event loop on embedding."""
    document = load_document(path)
    chunks = split_document(
        document,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    texts = [chunk.content for chunk in chunks]
    vectors = await call_sync_with_retry(
        partial(embedding_provider.embed, texts),
        operation_name="embedding",
        policy=call_policy,
    )
    return FaissChunkIndex(chunks, vectors)
