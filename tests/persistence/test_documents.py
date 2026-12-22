from hashlib import sha256

import pytest

from app.ingestion.models import Chunk, Document
from app.persistence.database import initialize_database
from app.persistence.documents import (
    DocumentPersistenceError,
    load_persisted_document,
    save_document,
)


def _document() -> Document:
    return Document(
        document_id="doc-001",
        content="ABCDEFGH",
        source="notes.txt",
        title="Notes",
    )


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="chunk-001",
            document_id="doc-001",
            content="ABCD",
            source="notes.txt",
            position=0,
        ),
        Chunk(
            chunk_id="chunk-002",
            document_id="doc-001",
            content="EFGH",
            source="notes.txt",
            position=1,
        ),
    ]


def test_save_and_load_document_metadata_and_chunks() -> None:
    connection = initialize_database(":memory:")

    saved = save_document(connection, _document(), list(reversed(_chunks())))
    loaded = load_persisted_document(connection, "doc-001")
    connection.close()

    assert saved.document.source == "notes.txt"
    assert saved.document.title == "Notes"
    assert saved.document.content_hash == sha256(b"ABCDEFGH").hexdigest()
    assert loaded is not None
    assert loaded.document == saved.document
    assert [chunk.position for chunk in loaded.chunks] == [0, 1]
    assert [chunk.content for chunk in loaded.chunks] == ["ABCD", "EFGH"]


def test_document_survives_connection_restart(tmp_path) -> None:
    database_path = tmp_path / "study-rag.db"
    connection = initialize_database(database_path)
    save_document(connection, _document(), _chunks())
    connection.close()

    reopened_connection = initialize_database(database_path)
    loaded = load_persisted_document(reopened_connection, "doc-001")
    reopened_connection.close()

    assert loaded is not None
    assert loaded.document.source == "notes.txt"
    assert [chunk.chunk_id for chunk in loaded.chunks] == [
        "chunk-001",
        "chunk-002",
    ]


def test_repeated_document_save_is_idempotent() -> None:
    connection = initialize_database(":memory:")

    first = save_document(connection, _document(), _chunks())
    repeated = save_document(connection, _document(), list(reversed(_chunks())))
    document_count = connection.execute(
        "SELECT COUNT(*) FROM documents"
    ).fetchone()[0]
    chunk_count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    connection.close()

    assert repeated == first
    assert document_count == 1
    assert chunk_count == 2


def test_repeated_document_save_rejects_conflicting_chunks() -> None:
    connection = initialize_database(":memory:")
    save_document(connection, _document(), _chunks())
    changed_chunks = [
        _chunks()[0].model_copy(update={"content": "changed"}),
        _chunks()[1],
    ]

    with pytest.raises(DocumentPersistenceError, match="conflicts"):
        save_document(connection, _document(), changed_chunks)

    loaded = load_persisted_document(connection, "doc-001")
    connection.close()

    assert loaded is not None
    assert [chunk.content for chunk in loaded.chunks] == ["ABCD", "EFGH"]


def test_empty_chunks_are_rejected_before_writing() -> None:
    connection = initialize_database(":memory:")

    with pytest.raises(DocumentPersistenceError, match="must not be empty"):
        save_document(connection, _document(), [])

    document_count = connection.execute(
        "SELECT COUNT(*) FROM documents"
    ).fetchone()[0]
    connection.close()

    assert document_count == 0


def test_chunk_from_another_document_is_rejected_before_writing() -> None:
    bad_chunk = _chunks()[0].model_copy(update={"document_id": "doc-002"})
    connection = initialize_database(":memory:")

    with pytest.raises(DocumentPersistenceError, match="another document"):
        save_document(connection, _document(), [bad_chunk])

    document_count = connection.execute(
        "SELECT COUNT(*) FROM documents"
    ).fetchone()[0]
    connection.close()

    assert document_count == 0


def test_chunk_with_mismatched_source_is_rejected_before_writing() -> None:
    bad_chunk = _chunks()[0].model_copy(update={"source": "other.txt"})
    connection = initialize_database(":memory:")

    with pytest.raises(DocumentPersistenceError, match="source"):
        save_document(connection, _document(), [bad_chunk])

    connection.close()


def test_chunk_failure_rolls_back_document_and_previous_chunks() -> None:
    chunks = _chunks()
    duplicate_id_chunk = chunks[1].model_copy(update={"chunk_id": "chunk-001"})
    connection = initialize_database(":memory:")

    with pytest.raises(DocumentPersistenceError, match="failed to persist"):
        save_document(connection, _document(), [chunks[0], duplicate_id_chunk])

    document_count = connection.execute(
        "SELECT COUNT(*) FROM documents"
    ).fetchone()[0]
    chunk_count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    connection.close()

    assert document_count == 0
    assert chunk_count == 0


def test_missing_document_returns_none() -> None:
    connection = initialize_database(":memory:")

    loaded = load_persisted_document(connection, "missing-document")
    connection.close()

    assert loaded is None


def test_persisted_document_without_chunks_is_reported_as_corrupt() -> None:
    connection = initialize_database(":memory:")
    connection.execute(
        """
        INSERT INTO documents (
            document_id, source, content_hash, title, created_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (
            "doc-001",
            "notes.txt",
            "hash-001",
            None,
            "2026-09-02T00:00:00+00:00",
        ),
    )
    connection.commit()

    with pytest.raises(DocumentPersistenceError, match="has no chunks"):
        load_persisted_document(connection, "doc-001")

    connection.close()
