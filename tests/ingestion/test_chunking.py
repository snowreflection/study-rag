import pytest

from app.ingestion.chunking import split_document
from app.ingestion.models import Document


def _document(content: str = "ABCDEFGHIJ") -> Document:
    return Document(
        document_id="doc-001",
        content=content,
        source="notes.txt",
    )


def test_split_document_uses_size_overlap_and_positions() -> None:
    chunks = split_document(
        _document(),
        chunk_size=4,
        overlap=1,
    )

    assert [chunk.content for chunk in chunks] == [
        "ABCD",
        "DEFG",
        "GHIJ",
    ]
    assert [chunk.position for chunk in chunks] == [0, 1, 2]
    assert all(chunk.document_id == "doc-001" for chunk in chunks)
    assert all(chunk.source == "notes.txt" for chunk in chunks)


def test_split_document_returns_one_chunk_for_short_content() -> None:
    chunks = split_document(
        _document("ABC"),
        chunk_size=4,
        overlap=1,
    )

    assert [chunk.content for chunk in chunks] == ["ABC"]


def test_split_document_does_not_add_redundant_tail_chunk() -> None:
    chunks = split_document(
        _document(),
        chunk_size=4,
        overlap=1,
    )

    assert len(chunks) == 3
    assert chunks[-1].content == "GHIJ"


def test_split_document_supports_larger_overlap() -> None:
    chunks = split_document(
        _document(),
        chunk_size=4,
        overlap=2,
    )

    assert [chunk.content for chunk in chunks] == [
        "ABCD",
        "CDEF",
        "EFGH",
        "GHIJ",
    ]


def test_split_document_skips_blank_windows_without_position_gaps() -> None:
    chunks = split_document(
        _document("AB  CD"),
        chunk_size=2,
        overlap=0,
    )

    assert [chunk.content for chunk in chunks] == ["AB", "CD"]
    assert [chunk.position for chunk in chunks] == [0, 1]


def test_split_document_returns_stable_chunk_ids() -> None:
    first = split_document(_document(), chunk_size=4, overlap=1)
    second = split_document(_document(), chunk_size=4, overlap=1)

    assert [chunk.chunk_id for chunk in first] == [
        chunk.chunk_id for chunk in second
    ]
    assert len({chunk.chunk_id for chunk in first}) == len(first)


@pytest.mark.parametrize(
    ("chunk_size", "overlap", "message"),
    [
        (0, 0, "chunk_size must be greater than 0"),
        (-1, 0, "chunk_size must be greater than 0"),
        (4, -1, "overlap must be at least 0"),
        (4, 4, "overlap must be at least 0"),
        (4, 5, "overlap must be at least 0"),
    ],
)
def test_split_document_rejects_invalid_configuration(
    chunk_size: int,
    overlap: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        split_document(
            _document(),
            chunk_size=chunk_size,
            overlap=overlap,
        )
