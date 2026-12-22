import os
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from app.ingestion.models import Chunk
from app.retrieval.faiss_index import FaissChunkIndex, FaissIndexError


class FaissPersistenceError(RuntimeError):
    """Raised when a FAISS index cannot be persisted or restored safely."""


@dataclass(frozen=True)
class PersistedFaissIndex:
    index_id: str
    file_path: Path
    file_hash: str
    dimension: int
    vector_count: int
    created_at: datetime
    index: FaissChunkIndex


def save_faiss_index(
    connection: sqlite3.Connection,
    index_id: str,
    index: FaissChunkIndex,
    file_path: str | Path,
) -> PersistedFaissIndex:
    """Save one FAISS file and its ordered Chunk mapping."""

    normalized_index_id = index_id.strip()
    if not normalized_index_id:
        raise FaissPersistenceError("index_id must not be empty")
    if connection.in_transaction:
        raise FaissPersistenceError(
            "save_faiss_index requires a connection without an active transaction"
        )

    target = Path(file_path).resolve()
    if target.exists():
        raise FaissPersistenceError(f"FAISS index file already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{normalized_index_id}.tmp")
    if temporary.exists():
        raise FaissPersistenceError(f"temporary FAISS file already exists: {temporary}")

    created_at = datetime.now(UTC)
    try:
        index.write(temporary)
        file_hash = _file_hash(temporary)
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            INSERT INTO faiss_indexes (
                index_id,
                file_path,
                file_hash,
                dimension,
                vector_count,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                normalized_index_id,
                str(target),
                file_hash,
                index.dimension,
                index.count,
                created_at.isoformat(),
            ),
        )
        connection.executemany(
            """
            INSERT INTO faiss_index_entries (index_id, position, chunk_id)
            VALUES (?, ?, ?)
            """,
            (
                (normalized_index_id, position, chunk.chunk_id)
                for position, chunk in enumerate(index.chunks)
            ),
        )
        os.replace(temporary, target)
        connection.commit()
    except (OSError, sqlite3.Error, FaissIndexError) as error:
        connection.rollback()
        temporary.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        raise FaissPersistenceError(
            f"failed to persist FAISS index: {normalized_index_id}"
        ) from error

    return PersistedFaissIndex(
        index_id=normalized_index_id,
        file_path=target,
        file_hash=file_hash,
        dimension=index.dimension,
        vector_count=index.count,
        created_at=created_at,
        index=index,
    )


def load_faiss_index(
    connection: sqlite3.Connection,
    index_id: str,
) -> PersistedFaissIndex | None:
    """Reload a FAISS file after checking all persisted metadata."""

    metadata = connection.execute(
        """
        SELECT index_id, file_path, file_hash, dimension, vector_count, created_at
        FROM faiss_indexes
        WHERE index_id = ?
        """,
        (index_id,),
    ).fetchone()
    if metadata is None:
        return None

    entry_rows = connection.execute(
        """
        SELECT
            entries.position,
            chunks.chunk_id,
            chunks.document_id,
            chunks.position AS chunk_position,
            chunks.content,
            documents.source
        FROM faiss_index_entries AS entries
        JOIN chunks ON chunks.chunk_id = entries.chunk_id
        JOIN documents ON documents.document_id = chunks.document_id
        WHERE entries.index_id = ?
        ORDER BY entries.position ASC
        """,
        (index_id,),
    ).fetchall()

    vector_count = int(metadata["vector_count"])
    positions = [int(row["position"]) for row in entry_rows]
    if positions != list(range(vector_count)):
        raise FaissPersistenceError(
            f"FAISS Chunk mapping is incomplete or unordered: {index_id}"
        )

    file_path = Path(metadata["file_path"])
    if not file_path.is_file():
        raise FaissPersistenceError(f"FAISS index file is missing: {file_path}")
    file_hash = _file_hash(file_path)
    if file_hash != metadata["file_hash"]:
        raise FaissPersistenceError(f"FAISS index file hash mismatch: {index_id}")

    chunks = [
        Chunk(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            content=row["content"],
            source=row["source"],
            position=row["chunk_position"],
        )
        for row in entry_rows
    ]
    try:
        index = FaissChunkIndex.read(file_path, chunks)
    except FaissIndexError as error:
        raise FaissPersistenceError(
            f"failed to restore FAISS index: {index_id}"
        ) from error

    dimension = int(metadata["dimension"])
    if index.count != vector_count:
        raise FaissPersistenceError(f"FAISS vector count mismatch: {index_id}")
    if index.dimension != dimension:
        raise FaissPersistenceError(f"FAISS dimension mismatch: {index_id}")

    return PersistedFaissIndex(
        index_id=metadata["index_id"],
        file_path=file_path,
        file_hash=file_hash,
        dimension=dimension,
        vector_count=vector_count,
        created_at=datetime.fromisoformat(metadata["created_at"]),
        index=index,
    )


def _file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(64 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
