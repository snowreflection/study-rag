from collections.abc import Sequence
from pathlib import Path

import pytest

from app.ingestion.pipeline import index_document
from app.retrieval.embeddings import EmbeddingVector
from app.retrieval.faiss_index import FaissIndexError


class RecordingEmbedding:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.vectors: list[EmbeddingVector] = []

    def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        text_list = list(texts)
        self.calls.append(text_list)
        self.vectors = [
            [
                1.0 if row == column else 0.0
                for column in range(len(text_list))
            ]
            for row in range(len(text_list))
        ]
        return self.vectors


class CountMismatchEmbedding:
    def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        return [[1.0, 0.0]]


def test_txt_file_can_be_indexed_with_one_call(tmp_path: Path) -> None:
    file_path = tmp_path / "notes.txt"
    file_path.write_text("ABCDEFGHIJ", encoding="utf-8")
    provider = RecordingEmbedding()

    index = index_document(
        file_path,
        provider,
        chunk_size=4,
        overlap=1,
    )

    assert provider.calls == [["ABCD", "DEFG", "GHIJ"]]
    assert index.count == 3
    assert index.dimension == 3
    result = index.search(provider.vectors[1], top_k=1)
    assert [chunk.content for chunk in result] == ["DEFG"]
    assert result[0].source == "notes.txt"
    assert result[0].position == 1


def test_markdown_file_can_be_indexed_with_one_call(tmp_path: Path) -> None:
    file_path = tmp_path / "attention.md"
    content = "# Attention\n\nQ、K、V负责匹配和汇总。"
    file_path.write_text(content, encoding="utf-8")
    provider = RecordingEmbedding()

    index = index_document(
        file_path,
        provider,
        chunk_size=100,
        overlap=10,
    )

    assert provider.calls == [[content]]
    assert index.count == 1
    result = index.search(provider.vectors[0], top_k=1)
    assert result[0].source == "attention.md"


def test_missing_file_stops_before_embedding(tmp_path: Path) -> None:
    provider = RecordingEmbedding()

    with pytest.raises(FileNotFoundError, match="TXT file not found"):
        index_document(
            tmp_path / "missing.txt",
            provider,
            chunk_size=100,
            overlap=10,
        )

    assert provider.calls == []


def test_invalid_chunk_settings_stop_before_embedding(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "notes.txt"
    file_path.write_text("content", encoding="utf-8")
    provider = RecordingEmbedding()

    with pytest.raises(ValueError, match="smaller than chunk_size"):
        index_document(
            file_path,
            provider,
            chunk_size=4,
            overlap=4,
        )

    assert provider.calls == []


def test_embedding_count_mismatch_is_rejected_by_faiss_boundary(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "notes.txt"
    file_path.write_text("ABCDEFG", encoding="utf-8")

    with pytest.raises(FaissIndexError, match="count mismatch"):
        index_document(
            file_path,
            CountMismatchEmbedding(),
            chunk_size=4,
            overlap=1,
        )
