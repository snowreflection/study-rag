from pathlib import Path

import pytest

from app.ingestion.chunking import split_document
from app.ingestion.loaders import DocumentLoadError, load_document


def test_txt_file_can_be_loaded_and_split(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("ABCDEFGHIJ", encoding="utf-8")

    document = load_document(txt_path)
    chunks = split_document(
        document,
        chunk_size=4,
        overlap=1,
    )

    assert [chunk.content for chunk in chunks] == [
        "ABCD",
        "DEFG",
        "GHIJ",
    ]
    assert [chunk.position for chunk in chunks] == [0, 1, 2]
    assert all(chunk.source == "notes.txt" for chunk in chunks)
    assert all(
        chunk.document_id == document.document_id
        for chunk in chunks
    )


def test_markdown_file_can_be_loaded_and_split(tmp_path: Path) -> None:
    markdown_path = tmp_path / "notes.md"
    markdown_path.write_text(
        "# Attention\n\nQ、K、V 负责匹配和汇总。",
        encoding="utf-8",
    )

    document = load_document(markdown_path)
    chunks = split_document(
        document,
        chunk_size=100,
        overlap=10,
    )

    assert document.title == "Attention"
    assert [chunk.content for chunk in chunks] == [document.content]
    assert chunks[0].source == "notes.md"
    assert chunks[0].document_id == document.document_id
    assert chunks[0].position == 0


@pytest.mark.parametrize(
    ("file_name", "raw_content", "message"),
    [
        ("empty.txt", b"  \n\t", "Document has no usable content"),
        ("damaged.md", b"\xff\xfe", "Document is not valid UTF-8"),
        ("notes.pdf", b"content", "Unsupported document format: .pdf"),
    ],
)
def test_invalid_file_is_rejected_before_splitting(
    tmp_path: Path,
    file_name: str,
    raw_content: bytes,
    message: str,
) -> None:
    file_path = tmp_path / file_name
    file_path.write_bytes(raw_content)

    with pytest.raises(DocumentLoadError, match=message):
        load_document(file_path)


def test_missing_txt_file_is_rejected_before_splitting(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError, match="TXT file not found"):
        load_document(missing_path)
