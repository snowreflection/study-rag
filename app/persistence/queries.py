import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter

from app.generation.llm import LLMError, LLMProvider
from app.generation.models import Answer
from app.generation.pipeline import QueryPipelineError, answer_question
from app.persistence.models import QueryHitRecord, QueryRecord
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.faiss_index import FaissChunkIndex, FaissIndexError
from app.retrieval.models import RetrievalResult


class QueryPersistenceError(RuntimeError):
    """Raised when a query trace cannot be persisted or restored safely."""


@dataclass(frozen=True)
class PersistedQuery:
    query: QueryRecord
    hits: tuple[QueryHitRecord, ...]


def answer_and_record_query(
    connection: sqlite3.Connection,
    query_id: str,
    question: str,
    index: FaissChunkIndex,
    embedding_provider: EmbeddingProvider,
    llm_provider: LLMProvider,
    *,
    top_k: int,
    min_score: float = 0.5,
) -> Answer:
    """Execute one query and persist either its answer or safe failure trace."""

    started_at = perf_counter()
    observed_results: tuple[RetrievalResult, ...] = ()

    def remember_results(results: tuple[RetrievalResult, ...]) -> None:
        nonlocal observed_results
        observed_results = results

    try:
        answer = answer_question(
            question,
            index,
            embedding_provider,
            llm_provider,
            top_k=top_k,
            min_score=min_score,
            on_retrieval=remember_results,
        )
    except Exception as error:
        save_query_failure(
            connection,
            query_id=query_id,
            question=question,
            retrieval_results=observed_results,
            duration_ms=(perf_counter() - started_at) * 1000,
            error_type=type(error).__name__,
            safe_error_message=_safe_error_message(error),
        )
        raise

    save_query_success(
        connection,
        query_id=query_id,
        question=question,
        answer=answer,
    )
    return answer


def save_query_success(
    connection: sqlite3.Connection,
    *,
    query_id: str,
    question: str,
    answer: Answer,
) -> PersistedQuery:
    record = QueryRecord(
        query_id=query_id,
        question=question,
        status="succeeded",
        answer_text=answer.text,
        refused=answer.refused,
        duration_ms=answer.duration_ms,
        created_at=datetime.now(UTC),
    )
    return _save_query(connection, record, answer.retrieval_results)


def save_query_failure(
    connection: sqlite3.Connection,
    *,
    query_id: str,
    question: str,
    retrieval_results: Sequence[RetrievalResult],
    duration_ms: float,
    error_type: str,
    safe_error_message: str,
) -> PersistedQuery:
    record = QueryRecord(
        query_id=query_id,
        question=question,
        status="failed",
        duration_ms=duration_ms,
        error_type=error_type,
        error_message=safe_error_message,
        created_at=datetime.now(UTC),
    )
    return _save_query(connection, record, retrieval_results)


def load_query(
    connection: sqlite3.Connection,
    query_id: str,
) -> PersistedQuery | None:
    row = connection.execute(
        """
        SELECT
            query_id,
            question,
            status,
            answer_text,
            refused,
            duration_ms,
            error_type,
            error_message,
            created_at
        FROM query_records
        WHERE query_id = ?
        """,
        (query_id,),
    ).fetchone()
    if row is None:
        return None

    hit_rows = connection.execute(
        """
        SELECT query_id, chunk_id, score, rank
        FROM query_hits
        WHERE query_id = ?
        ORDER BY rank ASC
        """,
        (query_id,),
    ).fetchall()
    record = QueryRecord(
        query_id=row["query_id"],
        question=row["question"],
        status=row["status"],
        answer_text=row["answer_text"],
        refused=None if row["refused"] is None else bool(row["refused"]),
        duration_ms=row["duration_ms"],
        error_type=row["error_type"],
        error_message=row["error_message"],
        created_at=row["created_at"],
    )
    hits = tuple(
        QueryHitRecord(
            query_id=hit["query_id"],
            chunk_id=hit["chunk_id"],
            score=hit["score"],
            rank=hit["rank"],
        )
        for hit in hit_rows
    )
    return PersistedQuery(query=record, hits=hits)


def _save_query(
    connection: sqlite3.Connection,
    record: QueryRecord,
    retrieval_results: Sequence[RetrievalResult],
) -> PersistedQuery:
    hits = tuple(
        QueryHitRecord(
            query_id=record.query_id,
            chunk_id=result.chunk.chunk_id,
            score=result.score,
            rank=result.rank,
        )
        for result in retrieval_results
    )
    ranks = sorted(hit.rank for hit in hits)
    if ranks != list(range(1, len(hits) + 1)):
        raise QueryPersistenceError(
            "query hit ranks must be unique and continuous from 1"
        )
    chunk_ids = [hit.chunk_id for hit in hits]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise QueryPersistenceError("query hits must not repeat a chunk_id")
    if connection.in_transaction:
        raise QueryPersistenceError(
            "query persistence requires a connection without an active transaction"
        )

    try:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            INSERT INTO query_records (
                query_id,
                question,
                status,
                answer_text,
                refused,
                duration_ms,
                error_type,
                error_message,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.query_id,
                record.question,
                record.status,
                record.answer_text,
                record.refused,
                record.duration_ms,
                record.error_type,
                record.error_message,
                record.created_at.isoformat(),
            ),
        )
        connection.executemany(
            """
            INSERT INTO query_hits (query_id, rank, chunk_id, score)
            VALUES (?, ?, ?, ?)
            """,
            (
                (hit.query_id, hit.rank, hit.chunk_id, hit.score)
                for hit in hits
            ),
        )
        connection.commit()
    except sqlite3.Error as error:
        connection.rollback()
        raise QueryPersistenceError(
            f"failed to persist query: {record.query_id}"
        ) from error

    return PersistedQuery(query=record, hits=hits)


def _safe_error_message(error: Exception) -> str:
    if isinstance(error, LLMError):
        return "LLM provider failed"
    if isinstance(error, FaissIndexError):
        return "vector retrieval failed"
    if isinstance(error, QueryPipelineError):
        return "query pipeline validation failed"
    return "query execution failed"
