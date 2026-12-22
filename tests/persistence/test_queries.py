import sqlite3

import pytest

from app.generation.fake_llm import FakeLLM
from app.generation.llm import LLMError
from app.generation.models import Answer
from app.ingestion.models import Chunk, Document
from app.persistence.database import initialize_database
from app.persistence.documents import save_document
from app.persistence.queries import (
    QueryPersistenceError,
    answer_and_record_query,
    load_query,
    save_query_failure,
    save_query_success,
)
from app.retrieval.fake_embedding import FakeEmbedding
from app.retrieval.faiss_index import FaissChunkIndex
from app.retrieval.models import RetrievalResult


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="chunk-001",
            document_id="doc-001",
            content="StudyRAG支持TXT。",
            source="notes.txt",
            position=0,
        ),
        Chunk(
            chunk_id="chunk-002",
            document_id="doc-001",
            content="StudyRAG支持Markdown。",
            source="notes.txt",
            position=1,
        ),
    ]


def _prepare_connection() -> tuple[sqlite3.Connection, list[Chunk]]:
    connection = initialize_database(":memory:")
    chunks = _chunks()
    save_document(
        connection,
        Document(
            document_id="doc-001",
            content="StudyRAG支持TXT。StudyRAG支持Markdown。",
            source="notes.txt",
        ),
        chunks,
    )
    return connection, chunks


def _results(chunks: list[Chunk]) -> list[RetrievalResult]:
    return [
        RetrievalResult(chunk=chunks[0], score=0.9, rank=1),
        RetrievalResult(chunk=chunks[1], score=0.7, rank=2),
    ]


def test_successful_query_and_all_hits_are_restored_in_rank_order() -> None:
    connection, chunks = _prepare_connection()
    answer = Answer(
        text="支持TXT。[来源1]",
        retrieval_results=list(reversed(_results(chunks))),
        citations=[],
        refused=False,
        duration_ms=12.5,
    )

    save_query_success(
        connection,
        query_id="query-001",
        question="支持什么格式？",
        answer=answer,
    )
    restored = load_query(connection, "query-001")
    connection.close()

    assert restored is not None
    assert restored.query.status == "succeeded"
    assert restored.query.answer_text == "支持TXT。[来源1]"
    assert [hit.rank for hit in restored.hits] == [1, 2]
    assert [hit.chunk_id for hit in restored.hits] == [
        "chunk-001",
        "chunk-002",
    ]


def test_failed_query_before_retrieval_has_no_hits() -> None:
    connection, _ = _prepare_connection()

    save_query_failure(
        connection,
        query_id="query-001",
        question="问题",
        retrieval_results=[],
        duration_ms=2.0,
        error_type="EmbeddingModelError",
        safe_error_message="query execution failed",
    )
    restored = load_query(connection, "query-001")
    connection.close()

    assert restored is not None
    assert restored.query.status == "failed"
    assert restored.hits == ()


def test_llm_failure_keeps_observed_hits_and_hides_raw_secret() -> None:
    class FailingLLM:
        def generate(self, prompt: str) -> str:
            raise LLMError("authorization=secret-api-key")

    connection, chunks = _prepare_connection()
    index = FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]])

    with pytest.raises(LLMError, match="secret-api-key"):
        answer_and_record_query(
            connection,
            "query-001",
            "支持什么格式？",
            index,
            FakeEmbedding(dimension=2),
            FailingLLM(),
            top_k=2,
            min_score=-1.0,
        )

    restored = load_query(connection, "query-001")
    connection.close()

    assert restored is not None
    assert restored.query.error_type == "LLMError"
    assert restored.query.error_message == "LLM provider failed"
    assert "secret-api-key" not in restored.query.error_message
    assert len(restored.hits) == 2


def test_embedding_failure_is_recorded_without_hits() -> None:
    class FailingEmbedding:
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("provider secret")

    connection, chunks = _prepare_connection()
    index = FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]])

    with pytest.raises(RuntimeError, match="provider secret"):
        answer_and_record_query(
            connection,
            "query-001",
            "问题",
            index,
            FailingEmbedding(),
            FakeLLM("unused"),
            top_k=2,
        )

    restored = load_query(connection, "query-001")
    connection.close()

    assert restored is not None
    assert restored.query.error_message == "query execution failed"
    assert restored.hits == ()


def test_hit_failure_rolls_back_query_and_previous_hits() -> None:
    connection, chunks = _prepare_connection()
    missing_chunk = chunks[1].model_copy(update={"chunk_id": "missing"})
    results = [
        RetrievalResult(chunk=chunks[0], score=0.9, rank=1),
        RetrievalResult(chunk=missing_chunk, score=0.8, rank=2),
    ]

    with pytest.raises(QueryPersistenceError, match="failed to persist"):
        save_query_failure(
            connection,
            query_id="query-001",
            question="问题",
            retrieval_results=results,
            duration_ms=3.0,
            error_type="LLMError",
            safe_error_message="LLM provider failed",
        )

    query_count = connection.execute(
        "SELECT COUNT(*) FROM query_records"
    ).fetchone()[0]
    hit_count = connection.execute("SELECT COUNT(*) FROM query_hits").fetchone()[0]
    connection.close()

    assert query_count == 0
    assert hit_count == 0


@pytest.mark.parametrize("second_rank", [1, 3])
def test_invalid_hit_ranks_are_rejected_before_writing(second_rank: int) -> None:
    connection, chunks = _prepare_connection()
    results = [
        RetrievalResult(chunk=chunks[0], score=0.9, rank=1),
        RetrievalResult(chunk=chunks[1], score=0.8, rank=second_rank),
    ]

    with pytest.raises(QueryPersistenceError, match="unique and continuous"):
        save_query_failure(
            connection,
            query_id="query-001",
            question="问题",
            retrieval_results=results,
            duration_ms=3.0,
            error_type="LLMError",
            safe_error_message="LLM provider failed",
        )

    assert load_query(connection, "query-001") is None
    connection.close()


def test_missing_query_returns_none() -> None:
    connection = initialize_database(":memory:")

    assert load_query(connection, "missing") is None

    connection.close()
