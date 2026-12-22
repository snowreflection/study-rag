from pathlib import Path

import pytest

from app.ingestion.loaders import (
    DocumentLoadError,
    load_document,
    load_markdown,
    load_txt,
)
from app.ingestion.models import Document


FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "sample.txt"
MARKDOWN_FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "sample.md"


def test_load_txt_preserves_chinese_content_blank_line_and_source() -> None:
    document = load_txt(FIXTURE_PATH)

    assert isinstance(document, Document)
    assert document.content == (
        "第一段：Attention 汇总上下文。\n\n第二段：FFN 加工每个 token。"
    )
    assert document.source == "sample.txt"
    assert document.title is None


def test_load_txt_returns_stable_document_id() -> None:
    first = load_txt(FIXTURE_PATH)
    second = load_txt(FIXTURE_PATH)

    assert first.document_id == second.document_id
    assert first.document_id.startswith("doc-")


def test_load_txt_normalizes_mixed_newlines(tmp_path: Path) -> None:
    txt_path = tmp_path / "mixed-newlines.txt"
    txt_path.write_bytes(b"first\r\nsecond\rthird\n")

    document = load_txt(txt_path)

    assert document.content == "first\nsecond\nthird"


def test_load_txt_trims_outer_and_preserves_inner_whitespace(
    tmp_path: Path,
) -> None:
    txt_path = tmp_path / "whitespace.txt"
    txt_path.write_text(
        "  \nfirst  line\n\nsecond\tline  \n",
        encoding="utf-8",
    )

    document = load_txt(txt_path)

    assert document.content == "first  line\n\nsecond\tline"


def test_load_txt_raises_clear_error_for_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError, match="TXT file not found"):
        load_txt(missing_path)


def test_load_markdown_preserves_content_source_and_first_heading() -> None:
    document = load_markdown(MARKDOWN_FIXTURE_PATH)

    assert document.content.startswith("# Attention 原理\n\n")
    assert "## Q/K/V" in document.content
    assert document.source == "sample.md"
    assert document.title == "Attention 原理"


def test_load_markdown_without_level_one_heading_uses_none(tmp_path: Path) -> None:
    markdown_path = tmp_path / "notes.md"
    markdown_path.write_text("## 二级标题\n\n正文内容。", encoding="utf-8")

    document = load_markdown(markdown_path)

    assert document.title is None


def test_load_markdown_raises_clear_error_for_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.md"

    with pytest.raises(FileNotFoundError, match="Markdown file not found"):
        load_markdown(missing_path)


def test_load_document_routes_txt_to_txt_loader() -> None:
    document = load_document(FIXTURE_PATH)

    assert document.source == "sample.txt"
    assert document.title is None


def test_load_document_routes_markdown_to_markdown_loader() -> None:
    document = load_document(MARKDOWN_FIXTURE_PATH)

    assert document.source == "sample.md"
    assert document.title == "Attention 原理"


def test_load_document_rejects_unsupported_format(tmp_path: Path) -> None:
    unsupported_path = tmp_path / "notes.pdf"

    with pytest.raises(
        DocumentLoadError,
        match="Unsupported document format: .pdf",
    ):
        load_document(unsupported_path)


def test_load_document_rejects_empty_content(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.txt"
    empty_path.write_text("  \n\t  ", encoding="utf-8")

    with pytest.raises(
        DocumentLoadError,
        match="Document has no usable content",
    ):
        load_document(empty_path)


def test_load_document_wraps_invalid_utf8_error(tmp_path: Path) -> None:
    damaged_path = tmp_path / "damaged.txt"
    damaged_path.write_bytes(b"\xff\xfe\xfd")

    with pytest.raises(
        DocumentLoadError,
        match="Document is not valid UTF-8",
    ) as error_info:
        load_document(damaged_path)

    assert isinstance(error_info.value.__cause__, UnicodeDecodeError)


def test_load_document_accepts_uppercase_txt_suffix(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.TXT"
    txt_path.write_text("大写扩展名测试", encoding="utf-8")

    document = load_document(txt_path)

    assert document.content == "大写扩展名测试"
    assert document.source == "notes.TXT"
    assert document.title is None
