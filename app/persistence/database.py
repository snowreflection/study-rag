import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Final


class DatabaseMigrationError(RuntimeError):
    """Raised when the database schema cannot be migrated safely."""


@dataclass(frozen=True)
class Migration:
    version: int
    statements: tuple[str, ...]


MIGRATIONS: Final[tuple[Migration, ...]] = (
    Migration(
        version=1,
        statements=(
            """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                title TEXT,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                position INTEGER NOT NULL CHECK (position >= 0),
                content TEXT NOT NULL,
                FOREIGN KEY (document_id)
                    REFERENCES documents(document_id)
                    ON DELETE CASCADE,
                UNIQUE (document_id, position)
            )
            """,
            """
            CREATE TABLE query_records (
                query_id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                answer_text TEXT NOT NULL,
                refused INTEGER NOT NULL CHECK (refused IN (0, 1)),
                duration_ms REAL NOT NULL CHECK (duration_ms >= 0),
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE evaluation_records (
                evaluation_id TEXT PRIMARY KEY,
                query_id TEXT NOT NULL UNIQUE,
                case_id TEXT NOT NULL,
                recall_at_k REAL NOT NULL
                    CHECK (recall_at_k BETWEEN 0 AND 1),
                reciprocal_rank REAL NOT NULL
                    CHECK (reciprocal_rank BETWEEN 0 AND 1),
                created_at TEXT NOT NULL,
                FOREIGN KEY (query_id)
                    REFERENCES query_records(query_id)
                    ON DELETE CASCADE
            )
            """,
        ),
    ),
    Migration(
        version=2,
        statements=(
            """
            CREATE INDEX idx_chunks_document_id
            ON chunks(document_id)
            """,
            """
            CREATE INDEX idx_query_records_created_at
            ON query_records(created_at)
            """,
            """
            CREATE INDEX idx_evaluation_records_case_id
            ON evaluation_records(case_id)
            """,
        ),
    ),
    Migration(
        version=3,
        statements=(
            """
            CREATE TABLE faiss_indexes (
                index_id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL UNIQUE,
                file_hash TEXT NOT NULL,
                dimension INTEGER NOT NULL CHECK (dimension > 0),
                vector_count INTEGER NOT NULL CHECK (vector_count > 0),
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE faiss_index_entries (
                index_id TEXT NOT NULL,
                position INTEGER NOT NULL CHECK (position >= 0),
                chunk_id TEXT NOT NULL,
                PRIMARY KEY (index_id, position),
                UNIQUE (index_id, chunk_id),
                FOREIGN KEY (index_id)
                    REFERENCES faiss_indexes(index_id)
                    ON DELETE CASCADE,
                FOREIGN KEY (chunk_id)
                    REFERENCES chunks(chunk_id)
                    ON DELETE CASCADE
            )
            """,
            """
            CREATE INDEX idx_faiss_index_entries_chunk_id
            ON faiss_index_entries(chunk_id)
            """,
        ),
    ),
    Migration(
        version=4,
        statements=(
            "ALTER TABLE evaluation_records RENAME TO evaluation_records_v3",
            "ALTER TABLE query_records RENAME TO query_records_v3",
            """
            CREATE TABLE query_records (
                query_id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('succeeded', 'failed')),
                answer_text TEXT,
                refused INTEGER CHECK (refused IN (0, 1)),
                duration_ms REAL NOT NULL CHECK (duration_ms >= 0),
                error_type TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                CHECK (
                    (
                        status = 'succeeded'
                        AND answer_text IS NOT NULL
                        AND length(trim(answer_text)) > 0
                        AND refused IS NOT NULL
                        AND error_type IS NULL
                        AND error_message IS NULL
                    )
                    OR
                    (
                        status = 'failed'
                        AND answer_text IS NULL
                        AND refused IS NULL
                        AND error_type IS NOT NULL
                        AND length(trim(error_type)) > 0
                        AND error_message IS NOT NULL
                        AND length(trim(error_message)) > 0
                    )
                )
            )
            """,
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
            )
            SELECT
                query_id,
                question,
                'succeeded',
                answer_text,
                refused,
                duration_ms,
                NULL,
                NULL,
                created_at
            FROM query_records_v3
            """,
            """
            CREATE TABLE evaluation_records (
                evaluation_id TEXT PRIMARY KEY,
                query_id TEXT NOT NULL UNIQUE,
                case_id TEXT NOT NULL,
                recall_at_k REAL NOT NULL
                    CHECK (recall_at_k BETWEEN 0 AND 1),
                reciprocal_rank REAL NOT NULL
                    CHECK (reciprocal_rank BETWEEN 0 AND 1),
                created_at TEXT NOT NULL,
                FOREIGN KEY (query_id)
                    REFERENCES query_records(query_id)
                    ON DELETE CASCADE
            )
            """,
            """
            INSERT INTO evaluation_records (
                evaluation_id,
                query_id,
                case_id,
                recall_at_k,
                reciprocal_rank,
                created_at
            )
            SELECT
                evaluation_id,
                query_id,
                case_id,
                recall_at_k,
                reciprocal_rank,
                created_at
            FROM evaluation_records_v3
            """,
            "DROP TABLE evaluation_records_v3",
            "DROP TABLE query_records_v3",
            """
            CREATE TABLE query_hits (
                query_id TEXT NOT NULL,
                rank INTEGER NOT NULL CHECK (rank >= 1),
                chunk_id TEXT NOT NULL,
                score REAL NOT NULL,
                PRIMARY KEY (query_id, rank),
                UNIQUE (query_id, chunk_id),
                FOREIGN KEY (query_id)
                    REFERENCES query_records(query_id)
                    ON DELETE CASCADE,
                FOREIGN KEY (chunk_id)
                    REFERENCES chunks(chunk_id)
                    ON DELETE RESTRICT
            )
            """,
            """
            CREATE INDEX idx_query_records_created_at
            ON query_records(created_at)
            """,
            """
            CREATE INDEX idx_evaluation_records_case_id
            ON evaluation_records(case_id)
            """,
            """
            CREATE INDEX idx_query_hits_chunk_id
            ON query_hits(chunk_id)
            """,
        ),
    ),
)


def initialize_database(path: str | Path) -> sqlite3.Connection:
    """Open a database, enable foreign keys, and apply pending migrations."""

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        foreign_keys_enabled = connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0]
        if foreign_keys_enabled != 1:
            raise DatabaseMigrationError("SQLite foreign keys could not be enabled")
        apply_migrations(connection)
    except Exception:
        connection.close()
        raise
    return connection


def apply_migrations(
    connection: sqlite3.Connection,
    migrations: tuple[Migration, ...] = MIGRATIONS,
) -> None:
    """Apply every migration newer than the database's current version."""

    _validate_migrations(migrations)
    current_version = _current_version(connection)
    latest_version = migrations[-1].version if migrations else 0
    if current_version > latest_version:
        raise DatabaseMigrationError(
            "database version is newer than this application supports: "
            f"{current_version} > {latest_version}"
        )

    for migration in migrations:
        if migration.version <= current_version:
            continue
        _apply_one_migration(connection, migration)
        current_version = migration.version


def _apply_one_migration(
    connection: sqlite3.Connection,
    migration: Migration,
) -> None:
    try:
        connection.execute("BEGIN IMMEDIATE")
        for statement in migration.statements:
            connection.execute(statement)
        connection.execute(f"PRAGMA user_version = {migration.version}")
        connection.commit()
    except sqlite3.Error as exc:
        connection.rollback()
        raise DatabaseMigrationError(
            f"failed to apply database migration {migration.version}"
        ) from exc


def _current_version(connection: sqlite3.Connection) -> int:
    return int(connection.execute("PRAGMA user_version").fetchone()[0])


def _validate_migrations(migrations: tuple[Migration, ...]) -> None:
    versions = [migration.version for migration in migrations]
    expected = list(range(1, len(migrations) + 1))
    if versions != expected:
        raise DatabaseMigrationError(
            "migration versions must be continuous and start at 1"
        )
