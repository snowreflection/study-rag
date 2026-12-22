from pathlib import Path

import pytest

from app.ingestion.models import Chunk, Document
from app.persistence.database import initialize_database
from app.persistence.documents import save_document
from app.persistence.indexes import (
    FaissPersistenceError,
    load_faiss_index,
    save_faiss_index,
)
from app.retrieval.faiss_index import FaissChunkIndex


def _document() -> Document:
    return Document(
        document_id="doc-001",
        content="猫喜欢吃鱼。事务可以回滚。",
        source="notes.txt",
        title="Notes",
    )


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="chunk-001",
            document_id="doc-001",
            content="猫喜欢吃鱼。",
            source="notes.txt",
            position=0,
        ),
        Chunk(
            chunk_id="chunk-002",
            document_id="doc-001",
            content="事务可以回滚。",
            source="notes.txt",
            position=1,
        ),
    ]


def _save_chunks(connection) -> list[Chunk]:
    chunks = _chunks()
    save_document(connection, _document(), chunks)
    return chunks


def test_faiss_search_results_survive_connection_restart(tmp_path) -> None:
    database_path = tmp_path / "study-rag.db"
    index_path = tmp_path / "chunks.faiss"
    query = [0.0, 1.0]

    connection = initialize_database(database_path)
    chunks = _save_chunks(connection)
    original = FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]])
    expected = original.search_results(query, top_k=2)
    save_faiss_index(connection, "main", original, index_path)
    connection.close()

    reopened = initialize_database(database_path)
    restored = load_faiss_index(reopened, "main")
    reopened.close()

    assert restored is not None
    actual = restored.index.search_results(query, top_k=2)
    assert [result.chunk.chunk_id for result in actual] == [
        result.chunk.chunk_id for result in expected
    ]
    assert [result.score for result in actual] == pytest.approx(
        [result.score for result in expected]
    )
    assert restored.dimension == 2
    assert restored.vector_count == 2


def test_faiss_metadata_keeps_position_to_chunk_mapping(tmp_path) -> None:
    connection = initialize_database(":memory:")
    chunks = _save_chunks(connection)
    index = FaissChunkIndex(list(reversed(chunks)), [[1.0, 0.0], [0.0, 1.0]])

    save_faiss_index(connection, "main", index, tmp_path / "chunks.faiss")
    rows = connection.execute(
        """
        SELECT position, chunk_id
        FROM faiss_index_entries
        WHERE index_id = ?
        ORDER BY position
        """,
        ("main",),
    ).fetchall()
    connection.close()

    assert [(row["position"], row["chunk_id"]) for row in rows] == [
        (0, "chunk-002"),
        (1, "chunk-001"),
    ]


def test_missing_faiss_metadata_returns_none() -> None:
    connection = initialize_database(":memory:")

    restored = load_faiss_index(connection, "missing")
    connection.close()

    assert restored is None


def test_missing_faiss_file_is_rejected(tmp_path) -> None:
    connection = initialize_database(":memory:")
    chunks = _save_chunks(connection)
    index_path = tmp_path / "chunks.faiss"
    save_faiss_index(
        connection,
        "main",
        FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]]),
        index_path,
    )
    index_path.unlink()

    with pytest.raises(FaissPersistenceError, match="file is missing"):
        load_faiss_index(connection, "main")

    connection.close()


def test_changed_faiss_file_is_rejected_by_hash(tmp_path) -> None:
    connection = initialize_database(":memory:")
    chunks = _save_chunks(connection)
    index_path = tmp_path / "chunks.faiss"
    save_faiss_index(
        connection,
        "main",
        FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]]),
        index_path,
    )
    index_path.write_bytes(index_path.read_bytes() + b"changed")

    with pytest.raises(FaissPersistenceError, match="hash mismatch"):
        load_faiss_index(connection, "main")

    connection.close()


def test_incomplete_chunk_mapping_is_rejected(tmp_path) -> None:
    connection = initialize_database(":memory:")
    chunks = _save_chunks(connection)
    save_faiss_index(
        connection,
        "main",
        FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]]),
        tmp_path / "chunks.faiss",
    )
    connection.execute(
        """
        DELETE FROM faiss_index_entries
        WHERE index_id = ? AND position = ?
        """,
        ("main", 1),
    )
    connection.commit()

    with pytest.raises(FaissPersistenceError, match="mapping"):
        load_faiss_index(connection, "main")

    connection.close()


def test_dimension_metadata_mismatch_is_rejected(tmp_path) -> None:
    connection = initialize_database(":memory:")
    chunks = _save_chunks(connection)
    save_faiss_index(
        connection,
        "main",
        FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]]),
        tmp_path / "chunks.faiss",
    )
    connection.execute(
        "UPDATE faiss_indexes SET dimension = ? WHERE index_id = ?",
        (3, "main"),
    )
    connection.commit()

    with pytest.raises(FaissPersistenceError, match="dimension mismatch"):
        load_faiss_index(connection, "main")

    connection.close()


def test_metadata_failure_removes_new_index_file(tmp_path) -> None:
    connection = initialize_database(":memory:")
    chunks = _save_chunks(connection)
    first_path = tmp_path / "first.faiss"
    duplicate_path = tmp_path / "duplicate.faiss"
    index = FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]])
    save_faiss_index(connection, "main", index, first_path)

    with pytest.raises(FaissPersistenceError, match="failed to persist"):
        save_faiss_index(connection, "main", index, duplicate_path)

    metadata_count = connection.execute(
        "SELECT COUNT(*) FROM faiss_indexes"
    ).fetchone()[0]
    connection.close()

    assert metadata_count == 1
    assert first_path.is_file()
    assert not duplicate_path.exists()


def test_existing_index_file_is_not_overwritten(tmp_path) -> None:
    index_path = tmp_path / "chunks.faiss"
    index_path.write_bytes(b"keep me")
    connection = initialize_database(":memory:")
    chunks = _save_chunks(connection)

    with pytest.raises(FaissPersistenceError, match="already exists"):
        save_faiss_index(
            connection,
            "main",
            FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]]),
            index_path,
        )

    connection.close()
    assert index_path.read_bytes() == b"keep me"


def test_empty_index_id_is_rejected_before_writing(tmp_path) -> None:
    connection = initialize_database(":memory:")
    chunks = _save_chunks(connection)
    index_path = tmp_path / "chunks.faiss"

    with pytest.raises(FaissPersistenceError, match="index_id"):
        save_faiss_index(
            connection,
            "   ",
            FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]]),
            index_path,
        )

    connection.close()
    assert not index_path.exists()
