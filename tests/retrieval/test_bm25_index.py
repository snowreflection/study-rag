import pytest

from app.ingestion.models import Chunk
from app.retrieval.bm25_index import BM25ChunkIndex, BM25IndexError, tokenize


def _chunk(index: int, content: str) -> Chunk:
    return Chunk(
        chunk_id=f"chunk-{index}",
        document_id="document-test",
        content=content,
        source="notes.md",
        position=index,
    )


def test_tokenize_normalizes_identifiers_and_keeps_chinese_characters() -> None:
    assert tokenize("处理 VALIDATION_ERROR！") == [
        "处",
        "理",
        "validation_error",
    ]


def test_bm25_ranks_exact_identifier_match_first() -> None:
    exact = _chunk(0, "系统使用 ValidationError 处理模型校验异常")
    generic = _chunk(1, "程序遇到错误时会停止并返回提示")
    index = BM25ChunkIndex([exact, generic])

    results = index.search("VALIDATIONERROR 在哪里处理", top_k=2)

    assert len(results) == 1
    assert results[0].chunk == exact
    assert results[0].rank == 1


def test_bm25_gives_rare_term_more_ranking_power() -> None:
    rare = _chunk(0, "系统 ValidationError")
    common = _chunk(1, "系统 普通错误")
    index = BM25ChunkIndex([rare, common])

    results = index.search("系统 ValidationError", top_k=2)

    assert [result.chunk for result in results] == [rare, common]


def test_bm25_deduplicates_repeated_query_terms() -> None:
    chunk = _chunk(0, "系统使用 ValidationError 处理异常")
    index = BM25ChunkIndex([chunk])

    single = index.search("ValidationError", top_k=1)
    repeated = index.search("ValidationError ValidationError", top_k=1)

    assert repeated == single


def test_bm25_prefers_concentrated_match_in_shorter_chunk() -> None:
    short = _chunk(0, "ValidationError")
    long = _chunk(1, "ValidationError " + "普通内容 " * 30)
    index = BM25ChunkIndex([short, long])

    results = index.search("ValidationError", top_k=2)

    assert [result.chunk for result in results] == [short, long]
    assert results[0].score > results[1].score


def test_bm25_returns_no_results_without_keyword_overlap() -> None:
    index = BM25ChunkIndex([_chunk(0, "只支持 TXT 和 Markdown")])

    assert index.search("PostgreSQL", top_k=3) == []


def test_bm25_preserves_original_order_for_equal_scores() -> None:
    first = _chunk(0, "事务回滚")
    second = _chunk(1, "事务回滚")
    index = BM25ChunkIndex([first, second])

    results = index.search("事务", top_k=2)

    assert [result.chunk for result in results] == [first, second]
    assert [result.rank for result in results] == [1, 2]


@pytest.mark.parametrize(
    "kwargs",
    [{"k1": 0}, {"k1": float("nan")}, {"b": -0.1}, {"b": 1.1}],
)
def test_bm25_rejects_invalid_parameters(kwargs: dict[str, float]) -> None:
    with pytest.raises(BM25IndexError):
        BM25ChunkIndex([_chunk(0, "正文")], **kwargs)


def test_bm25_rejects_empty_or_unsearchable_input() -> None:
    with pytest.raises(BM25IndexError, match="at least one chunk"):
        BM25ChunkIndex([])

    with pytest.raises(BM25IndexError, match="searchable token"):
        BM25ChunkIndex([_chunk(0, "!?！")])


@pytest.mark.parametrize("query", ["", "   ", "!?！"])
def test_bm25_rejects_unsearchable_query(query: str) -> None:
    index = BM25ChunkIndex([_chunk(0, "正文")])

    with pytest.raises(BM25IndexError, match="query must contain"):
        index.search(query, top_k=1)


def test_bm25_rejects_non_positive_top_k() -> None:
    index = BM25ChunkIndex([_chunk(0, "正文")])

    with pytest.raises(BM25IndexError, match="top_k"):
        index.search("正文", top_k=0)
