import pytest

from app.ingestion.models import Chunk
from app.retrieval.bm25_index import BM25ChunkIndex
from app.retrieval.faiss_index import FaissChunkIndex
from app.retrieval.hybrid import (
    HybridChunkIndex,
    HybridRetrievalError,
    fuse_retrieval_results,
)
from app.retrieval.models import RetrievalResult


def _chunk(identifier: str, content: str) -> Chunk:
    return Chunk(
        chunk_id=f"chunk-{identifier}",
        document_id="document-test",
        content=content,
        source="notes.md",
        position=ord(identifier) - ord("a"),
    )


def _result(chunk: Chunk, *, score: float, rank: int) -> RetrievalResult:
    return RetrievalResult(chunk=chunk, score=score, rank=rank)


def test_fuse_retrieval_results_uses_weights_and_deduplicates_chunks() -> None:
    chunk_a = _chunk("a", "语义相近")
    chunk_b = _chunk("b", "ValidationError")
    vector_results = [
        _result(chunk_a, score=0.92, rank=1),
        _result(chunk_b, score=0.80, rank=2),
    ]
    bm25_results = [_result(chunk_b, score=12.0, rank=1)]

    fused = fuse_retrieval_results(
        vector_results,
        bm25_results,
        vector_weight=0.6,
        bm25_weight=0.4,
        top_k=2,
    )

    assert [result.chunk for result in fused] == [chunk_b, chunk_a]
    assert [result.score for result in fused] == pytest.approx([0.7, 0.6])
    assert [result.rank for result in fused] == [1, 2]


def test_fuse_retrieval_results_keeps_candidates_from_either_ranking() -> None:
    chunk_a = _chunk("a", "向量命中")
    chunk_b = _chunk("b", "两路命中")
    chunk_c = _chunk("c", "关键词命中")

    fused = fuse_retrieval_results(
        [
            _result(chunk_a, score=0.9, rank=1),
            _result(chunk_b, score=0.8, rank=2),
        ],
        [
            _result(chunk_b, score=9.0, rank=1),
            _result(chunk_c, score=7.0, rank=2),
        ],
        vector_weight=0.5,
        bm25_weight=0.5,
        top_k=3,
    )

    assert {result.chunk.chunk_id for result in fused} == {
        "chunk-a",
        "chunk-b",
        "chunk-c",
    }


def test_fuse_retrieval_results_uses_chunk_id_for_stable_ties() -> None:
    chunk_a = _chunk("a", "A")
    chunk_b = _chunk("b", "B")

    fused = fuse_retrieval_results(
        [_result(chunk_b, score=0.9, rank=1)],
        [_result(chunk_a, score=9.0, rank=1)],
        vector_weight=0.5,
        bm25_weight=0.5,
        top_k=2,
    )

    assert [result.chunk.chunk_id for result in fused] == ["chunk-a", "chunk-b"]


def test_fuse_retrieval_results_applies_top_k_after_fusion() -> None:
    chunks = [_chunk(identifier, identifier) for identifier in "abc"]

    fused = fuse_retrieval_results(
        [_result(chunks[0], score=0.9, rank=1)],
        [
            _result(chunks[1], score=9.0, rank=1),
            _result(chunks[2], score=8.0, rank=2),
        ],
        vector_weight=0.5,
        bm25_weight=0.5,
        top_k=2,
    )

    assert len(fused) == 2


@pytest.mark.parametrize(
    ("vector_weight", "bm25_weight"),
    [(-0.1, 1.1), (0.5, 0.6), (0.0, 0.0), (float("nan"), 0.0)],
)
def test_fuse_retrieval_results_rejects_invalid_weights(
    vector_weight: float,
    bm25_weight: float,
) -> None:
    with pytest.raises(HybridRetrievalError, match="weights|sum to 1"):
        fuse_retrieval_results(
            [],
            [],
            vector_weight=vector_weight,
            bm25_weight=bm25_weight,
            top_k=1,
        )


def test_fuse_retrieval_results_rejects_non_positive_top_k() -> None:
    with pytest.raises(HybridRetrievalError, match="top_k"):
        fuse_retrieval_results(
            [],
            [],
            vector_weight=0.5,
            bm25_weight=0.5,
            top_k=0,
        )


def test_fuse_retrieval_results_rejects_conflicting_chunk_data() -> None:
    original = _chunk("a", "原始正文")
    conflicting = original.model_copy(update={"content": "冲突正文"})

    with pytest.raises(HybridRetrievalError, match="conflicting chunk data"):
        fuse_retrieval_results(
            [_result(original, score=0.9, rank=1)],
            [_result(conflicting, score=9.0, rank=1)],
            vector_weight=0.5,
            bm25_weight=0.5,
            top_k=1,
        )


def test_hybrid_chunk_index_searches_both_indexes_reproducibly() -> None:
    chunk_a = _chunk("a", "普通语义说明")
    chunk_b = _chunk("b", "ValidationError 精确说明")
    chunks = [chunk_a, chunk_b]
    hybrid = HybridChunkIndex(
        FaissChunkIndex(chunks, [[1.0, 0.0], [0.8, 0.0]]),
        BM25ChunkIndex(chunks),
        vector_weight=0.6,
        bm25_weight=0.4,
    )

    first = hybrid.search("ValidationError", [1.0, 0.0], top_k=2)
    second = hybrid.search("ValidationError", [1.0, 0.0], top_k=2)

    assert first == second
    assert [result.chunk for result in first] == [chunk_b, chunk_a]
    assert [result.score for result in first] == pytest.approx([0.7, 0.6])


def test_hybrid_chunk_index_rejects_invalid_candidate_k() -> None:
    chunk = _chunk("a", "ValidationError")
    hybrid = HybridChunkIndex(
        FaissChunkIndex([chunk], [[1.0]]),
        BM25ChunkIndex([chunk]),
    )

    with pytest.raises(HybridRetrievalError, match="candidate_k"):
        hybrid.search("ValidationError", [1.0], top_k=1, candidate_k=0)


def test_hybrid_chunk_index_skips_zero_weight_bm25() -> None:
    chunk = _chunk("a", "ValidationError")
    hybrid = HybridChunkIndex(
        FaissChunkIndex([chunk], [[1.0]]),
        BM25ChunkIndex([chunk]),
        vector_weight=1.0,
        bm25_weight=0.0,
    )

    results = hybrid.search("!!!", [1.0], top_k=1)

    assert [result.chunk for result in results] == [chunk]
    assert results[0].score == 1.0


def test_hybrid_chunk_index_skips_zero_weight_vector_search() -> None:
    chunk = _chunk("a", "ValidationError")
    hybrid = HybridChunkIndex(
        FaissChunkIndex([chunk], [[1.0]]),
        BM25ChunkIndex([chunk]),
        vector_weight=0.0,
        bm25_weight=1.0,
    )

    results = hybrid.search("ValidationError", [1.0, 0.0], top_k=1)

    assert [result.chunk for result in results] == [chunk]
    assert results[0].score == 1.0
