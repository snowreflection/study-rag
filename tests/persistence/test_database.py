import sqlite3

import pytest

from app.persistence.database import (
    MIGRATIONS,
    DatabaseMigrationError,
    Migration,
    apply_migrations,
    initialize_database,
)


def test_initialize_database_creates_latest_schema(tmp_path) -> None:
    database_path = tmp_path / "study-rag.db"

    with initialize_database(database_path) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        indexes = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }

    assert version == MIGRATIONS[-1].version
    assert {
        "documents",
        "chunks",
        "query_records",
        "evaluation_records",
        "faiss_indexes",
        "faiss_index_entries",
        "query_hits",
    } <= tables
    assert {
        "idx_chunks_document_id",
        "idx_query_records_created_at",
        "idx_evaluation_records_case_id",
        "idx_faiss_index_entries_chunk_id",
        "idx_query_hits_chunk_id",
    } <= indexes


def test_initialize_database_is_idempotent_and_preserves_data(tmp_path) -> None:
    database_path = tmp_path / "study-rag.db"
    with initialize_database(database_path) as connection:
        connection.execute(
            """
            INSERT INTO documents (
                document_id, source, content_hash, title, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            ("doc-001", "notes.txt", "hash-001", None, "2026-09-01T00:00:00Z"),
        )

    with initialize_database(database_path) as connection:
        count = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    assert count == 1


def test_apply_migrations_upgrades_v1_without_losing_data() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    apply_migrations(connection, MIGRATIONS[:1])
    connection.execute(
        """
        INSERT INTO documents (
            document_id, source, content_hash, title, created_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        ("doc-001", "notes.txt", "hash-001", None, "2026-09-01T00:00:00Z"),
    )
    connection.commit()

    apply_migrations(connection)

    version = connection.execute("PRAGMA user_version").fetchone()[0]
    count = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    index_exists = connection.execute(
        """
        SELECT 1 FROM sqlite_master
        WHERE type = 'index' AND name = 'idx_chunks_document_id'
        """
    ).fetchone()
    connection.close()

    assert version == 4
    assert count == 1
    assert index_exists is not None


def test_query_trace_migration_preserves_existing_success_and_evaluation() -> None:
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    apply_migrations(connection, MIGRATIONS[:3])
    connection.execute(
        """
        INSERT INTO query_records (
            query_id, question, answer_text, refused, duration_ms, created_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("query-001", "question", "answer", 0, 12.5, "2026-09-03T00:00:00Z"),
    )
    connection.execute(
        """
        INSERT INTO evaluation_records (
            evaluation_id,
            query_id,
            case_id,
            recall_at_k,
            reciprocal_rank,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            "evaluation-001",
            "query-001",
            "case-001",
            1.0,
            1.0,
            "2026-09-03T00:00:00Z",
        ),
    )
    connection.commit()

    apply_migrations(connection)

    query = connection.execute(
        """
        SELECT status, answer_text, refused, error_type, error_message
        FROM query_records
        WHERE query_id = ?
        """,
        ("query-001",),
    ).fetchone()
    evaluation_count = connection.execute(
        "SELECT COUNT(*) FROM evaluation_records WHERE query_id = ?",
        ("query-001",),
    ).fetchone()[0]
    connection.close()

    assert query["status"] == "succeeded"
    assert query["answer_text"] == "answer"
    assert query["refused"] == 0
    assert query["error_type"] is None
    assert query["error_message"] is None
    assert evaluation_count == 1


def test_failed_migration_rolls_back_schema_and_version() -> None:
    connection = initialize_database(":memory:")
    failing_migration = Migration(
        version=5,
        statements=(
            "CREATE TABLE incomplete_upgrade (id TEXT PRIMARY KEY)",
            "THIS IS NOT VALID SQL",
        ),
    )

    with pytest.raises(DatabaseMigrationError, match="migration 5"):
        apply_migrations(connection, MIGRATIONS + (failing_migration,))

    version = connection.execute("PRAGMA user_version").fetchone()[0]
    table_exists = connection.execute(
        """
        SELECT 1 FROM sqlite_master
        WHERE type = 'table' AND name = 'incomplete_upgrade'
        """
    ).fetchone()
    connection.close()

    assert version == 4
    assert table_exists is None


def test_foreign_key_rejects_chunk_without_document() -> None:
    connection = initialize_database(":memory:")

    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            """
            INSERT INTO chunks (chunk_id, document_id, position, content)
            VALUES (?, ?, ?, ?)
            """,
            ("chunk-001", "missing-document", 0, "content"),
        )

    connection.close()


def test_deleting_document_cascades_to_chunks() -> None:
    connection = initialize_database(":memory:")
    connection.execute(
        """
        INSERT INTO documents (
            document_id, source, content_hash, title, created_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        ("doc-001", "notes.txt", "hash-001", None, "2026-09-01T00:00:00Z"),
    )
    connection.execute(
        """
        INSERT INTO chunks (chunk_id, document_id, position, content)
        VALUES (?, ?, ?, ?)
        """,
        ("chunk-001", "doc-001", 0, "content"),
    )

    connection.execute(
        "DELETE FROM documents WHERE document_id = ?",
        ("doc-001",),
    )

    count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    connection.close()

    assert count == 0


def test_newer_database_version_is_rejected() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA user_version = 99")

    with pytest.raises(DatabaseMigrationError, match="newer"):
        apply_migrations(connection)

    connection.close()


@pytest.mark.parametrize(
    "migrations",
    [
        (Migration(version=2, statements=("SELECT 1",)),),
        (
            Migration(version=1, statements=("SELECT 1",)),
            Migration(version=3, statements=("SELECT 1",)),
        ),
    ],
)
def test_migration_versions_must_be_continuous(
    migrations: tuple[Migration, ...],
) -> None:
    connection = sqlite3.connect(":memory:")

    with pytest.raises(DatabaseMigrationError, match="continuous"):
        apply_migrations(connection, migrations)

    connection.close()
