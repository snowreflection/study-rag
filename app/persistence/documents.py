import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256

from app.ingestion.models import Chunk, Document
from app.persistence.models import ChunkRecord, DocumentRecord


class DocumentPersistenceError(RuntimeError):
    """Raised when document records cannot be saved or restored safely."""


@dataclass(frozen=True)
class PersistedDocument:
    document: DocumentRecord
    chunks: tuple[ChunkRecord, ...]


def save_document(
    connection: sqlite3.Connection,
    document: Document,
    chunks: Sequence[Chunk],
    *,
    before_commit: Callable[[sqlite3.Connection], None] | None = None,
) -> PersistedDocument:
    """Persist a new document and chunks, including optional related writes.

    before_commit runs only for new documents, inside the same transaction;
    it must not commit or roll back the connection itself.
    """

    chunk_records = _build_chunk_records(document, chunks)
    document_record = DocumentRecord(
        document_id=document.document_id,
        source=document.source,
        content_hash=sha256(document.content.encode("utf-8")).hexdigest(),
        title=document.title,
        created_at=datetime.now(UTC),
    )

    if connection.in_transaction:
        raise DocumentPersistenceError(
            "save_document requires a connection without an active transaction"
        )

    try:
        connection.execute("BEGIN IMMEDIATE")
        existing = load_persisted_document(connection, document.document_id)
        if existing is not None:
            if not _matches_existing_document(
                existing,
                document_record,
                chunk_records,
            ):
                raise DocumentPersistenceError(
                    f"document conflicts with persisted data: {document.document_id}"
                )
            connection.commit()
            return existing

        connection.execute(
            """
            INSERT INTO documents (
                document_id,
                source,
                content_hash,
                title,
                created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                document_record.document_id,
                document_record.source,
                document_record.content_hash,
                document_record.title,
                document_record.created_at.isoformat(),
            ),
        )
        connection.executemany(
            """
            INSERT INTO chunks (
                chunk_id,
                document_id,
                position,
                content
            ) VALUES (?, ?, ?, ?)
            """,
            (
                (
                    chunk.chunk_id,
                    chunk.document_id,
                    chunk.position,
                    chunk.content,
                )
                for chunk in chunk_records
            ),
        )
        if before_commit is not None:
            before_commit(connection)
        connection.commit()
    except DocumentPersistenceError:
        connection.rollback()
        raise
    except sqlite3.Error as exc:
        connection.rollback()
        raise DocumentPersistenceError(
            f"failed to persist document: {document.document_id}"
        ) from exc
    except Exception:
        connection.rollback()
        raise

    return PersistedDocument(
        document=document_record,
        chunks=chunk_records,
    )


def _matches_existing_document(
    existing: PersistedDocument,
    document: DocumentRecord,
    chunks: tuple[ChunkRecord, ...],
) -> bool:
    same_document = (
        existing.document.document_id == document.document_id
        and existing.document.source == document.source
        and existing.document.content_hash == document.content_hash
        and existing.document.title == document.title
    )
    if not same_document:
        return False

    ordered_chunks = tuple(sorted(chunks, key=lambda chunk: chunk.position))
    return existing.chunks == ordered_chunks


def load_persisted_document(
    connection: sqlite3.Connection,
    document_id: str,
) -> PersistedDocument | None:
    """Load document metadata and chunks in stable document order."""

    document_row = connection.execute(
        """
        SELECT document_id, source, content_hash, title, created_at
        FROM documents
        WHERE document_id = ?
        """,
        (document_id,),
    ).fetchone()
    if document_row is None:
        return None

    chunk_rows = connection.execute(
        """
        SELECT chunk_id, document_id, position, content
        FROM chunks
        WHERE document_id = ?
        ORDER BY position ASC
        """,
        (document_id,),
    ).fetchall()
    if not chunk_rows:
        raise DocumentPersistenceError(
            f"persisted document has no chunks: {document_id}"
        )

    document_record = DocumentRecord(
        document_id=document_row["document_id"],
        source=document_row["source"],
        content_hash=document_row["content_hash"],
        title=document_row["title"],
        created_at=document_row["created_at"],
    )
    chunk_records = tuple(
        ChunkRecord(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            position=row["position"],
            content=row["content"],
        )
        for row in chunk_rows
    )
    return PersistedDocument(
        document=document_record,
        chunks=chunk_records,
    )


def _build_chunk_records(
    document: Document,
    chunks: Sequence[Chunk],
) -> tuple[ChunkRecord, ...]:
    if not chunks:
        raise DocumentPersistenceError("chunks must not be empty")

    records: list[ChunkRecord] = []
    for chunk in chunks:
        if chunk.document_id != document.document_id:
            raise DocumentPersistenceError(
                f"chunk belongs to another document: {chunk.chunk_id}"
            )
        if chunk.source != document.source:
            raise DocumentPersistenceError(
                f"chunk source does not match document: {chunk.chunk_id}"
            )
        records.append(
            ChunkRecord(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                position=chunk.position,
                content=chunk.content,
            )
        )
    return tuple(records)
