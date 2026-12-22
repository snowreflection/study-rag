import pytest
from pydantic import ValidationError

from app.ingestion.models import Chunk, Document


def test_document_stores_content_and_source() -> None:
    document = Document(
        document_id="doc-001",
        content="Attention uses queries, keys, and values.",
        source="transformer-notes.txt",
    )

    assert document.document_id == "doc-001"
    assert document.source == "transformer-notes.txt"
    assert document.title is None


def test_document_accepts_optional_title() -> None:
    document = Document(
        document_id="doc-001",
        content="Attention uses queries, keys, and values.",
        source="transformer-notes.txt",
        title="Transformer Notes",
    )

    assert document.title == "Transformer Notes"


@pytest.mark.parametrize("missing_field", ["document_id", "content", "source"])
def test_document_requires_core_fields(missing_field: str) -> None:
    data = {
        "document_id": "doc-001",
        "content": "Attention uses queries, keys, and values.",
        "source": "transformer-notes.txt",
    }
    data.pop(missing_field)

    with pytest.raises(ValidationError):
        Document(**data)


def test_document_rejects_blank_content() -> None:
    with pytest.raises(ValidationError):
        Document(
            document_id="doc-001",
            content="   ",
            source="transformer-notes.txt",
        )


def test_chunk_links_to_document_and_position() -> None:
    chunk = Chunk(
        chunk_id="doc-001:0",
        document_id="doc-001",
        content="Attention uses queries, keys, and values.",
        source="transformer-notes.txt",
        position=0,
    )

    assert chunk.document_id == "doc-001"
    assert chunk.position == 0


def test_chunk_rejects_negative_position() -> None:
    with pytest.raises(ValidationError):
        Chunk(
            chunk_id="doc-001:-1",
            document_id="doc-001",
            content="Attention uses queries, keys, and values.",
            source="transformer-notes.txt",
            position=-1,
        )


def test_document_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Document(
            document_id="doc-001",
            content="Attention uses queries, keys, and values.",
            source="transformer-notes.txt",
            contnet="misspelled field",
        )
