from hashlib import sha256
from pathlib import Path

from app.ingestion.models import Document


class DocumentLoadError(ValueError):
    """Raised when a document cannot be loaded from supported input."""


def _document_id(file_path: Path) -> str:
    normalized_path = file_path.resolve().as_posix()
    digest = sha256(normalized_path.encode("utf-8")).hexdigest()[:16]
    return f"doc-{digest}"


def _first_level_heading(content: str) -> str | None:
    for line in content.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            if title:
                return title
    return None


def _read_utf8_text(file_path: Path) -> str:
    try:
        with file_path.open(
            mode="r",
            encoding="utf-8",
            newline=None,
        ) as file:
            content = file.read()
    except UnicodeDecodeError as error:
        raise DocumentLoadError(
            f"Document is not valid UTF-8: {file_path}"
        ) from error

    if not content.strip():
        raise DocumentLoadError(
            f"Document has no usable content: {file_path}"
        )

    return content


def load_txt(path: str | Path) -> Document:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"TXT file not found: {file_path}")

    content = _read_utf8_text(file_path)
    return Document(
        document_id=_document_id(file_path),
        content=content,
        source=file_path.name,
    )


def load_markdown(path: str | Path) -> Document:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {file_path}")

    content = _read_utf8_text(file_path)
    return Document(
        document_id=_document_id(file_path),
        content=content,
        source=file_path.name,
        title=_first_level_heading(content),
    )


def load_document(path: str | Path) -> Document:
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        return load_txt(file_path)
    if suffix == ".md":
        return load_markdown(file_path)

    raise DocumentLoadError(
        f"Unsupported document format: {suffix or '<none>'}"
    )
