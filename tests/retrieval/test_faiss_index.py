import pytest

from app.ingestion.models import Chunk
from app.retrieval.faiss_index import FaissChunkIndex, FaissIndexError


def _chunk(index: int, content: str, source: str) -> Chunk:
    return Chunk(
        chunk_id=f"chunk-{index}",
        document_id=f"document-{index}",
        content=content,
        source=source,
        position=index,
    )


def test_faiss_index_preserves_chunk_vector_order() -> None:
    chunks = [
        _chunk(0, "猫喜欢吃鱼", "cat.txt"),
        _chunk(1, "事务可以回滚", "database.md"),
        _chunk(2, "矩阵可以相乘", "math.md"),
    ]
    vectors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    index = FaissChunkIndex(chunks, vectors)

    result = index.search([0.0, 1.0, 0.0], top_k=1)

    assert result == [chunks[1]]
    assert result[0].content == "事务可以回滚"
    assert result[0].source == "database.md"
    assert index.count == 3
    assert index.dimension == 3


def test_faiss_index_returns_scores_and_one_based_ranks() -> None:
    chunks = [
        _chunk(0, "猫喜欢吃鱼", "cat.txt"),
        _chunk(1, "事务可以回滚", "database.md"),
    ]
    index = FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]])

    results = index.search_results([1.0, 0.0], top_k=2)

    assert [result.chunk for result in results] == chunks
    assert [result.score for result in results] == pytest.approx([1.0, 0.0])
    assert [result.rank for result in results] == [1, 2]


def test_faiss_index_rejects_count_mismatch_immediately() -> None:
    chunks = [_chunk(0, "猫喜欢吃鱼", "cat.txt")]

    with pytest.raises(FaissIndexError, match="count mismatch"):
        FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]])


def test_faiss_index_rejects_inconsistent_vector_dimensions() -> None:
    chunks = [
        _chunk(0, "猫喜欢吃鱼", "cat.txt"),
        _chunk(1, "事务可以回滚", "database.md"),
    ]

    with pytest.raises(FaissIndexError, match="numeric matrix"):
        FaissChunkIndex(chunks, [[1.0, 0.0], [0.0]])


def test_faiss_index_rejects_empty_input() -> None:
    with pytest.raises(FaissIndexError, match="at least one"):
        FaissChunkIndex([], [])


def test_faiss_index_rejects_query_dimension_mismatch() -> None:
    index = FaissChunkIndex(
        [_chunk(0, "猫喜欢吃鱼", "cat.txt")],
        [[1.0, 0.0, 0.0]],
    )

    with pytest.raises(FaissIndexError, match="query dimension mismatch"):
        index.search([1.0, 0.0], top_k=1)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf")])
def test_faiss_index_rejects_non_finite_query_values(
    invalid_value: float,
) -> None:
    index = FaissChunkIndex(
        [_chunk(0, "猫喜欢吃鱼", "cat.txt")],
        [[1.0, 0.0]],
    )

    with pytest.raises(FaissIndexError, match="only finite numbers"):
        index.search([1.0, invalid_value], top_k=1)


def test_faiss_index_rejects_non_positive_top_k() -> None:
    index = FaissChunkIndex(
        [_chunk(0, "猫喜欢吃鱼", "cat.txt")],
        [[1.0, 0.0, 0.0]],
    )

    with pytest.raises(FaissIndexError, match="top_k must be greater than 0"):
        index.search([1.0, 0.0, 0.0], top_k=0)


def test_faiss_index_does_not_return_missing_positions() -> None:
    chunks = [
        _chunk(0, "猫喜欢吃鱼", "cat.txt"),
        _chunk(1, "事务可以回滚", "database.md"),
    ]
    index = FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]])

    result = index.search([1.0, 0.0], top_k=5)

    assert len(result) == 2
    assert set(chunk.chunk_id for chunk in result) == {"chunk-0", "chunk-1"}
