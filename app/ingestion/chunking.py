from hashlib import sha256

from app.ingestion.models import Chunk, Document


def _chunk_id(
    document_id: str,
    position: int,
    content: str,
) -> str:
    payload = f"{document_id}\0{position}\0{content}"
    digest = sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"chunk-{digest}"


def split_document(
    document: Document,
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be at least 0 and smaller than chunk_size"
        )

    chunks: list[Chunk] = []
    step = chunk_size - overlap

    for start in range(0, len(document.content), step):
        end = min(start + chunk_size, len(document.content))
        content = document.content[start:end].strip()

        if content:
            position = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(
                        document.document_id,
                        position,
                        content,
                    ),
                    document_id=document.document_id,
                    content=content,
                    source=document.source,
                    position=position,
                )
            )

        if end == len(document.content):
            break

    return chunks
