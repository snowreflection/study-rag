import pytest

from app.ingestion.models import Chunk
from app.retrieval.faiss_index import FaissChunkIndex
from app.retrieval.similarity import (
    SimilarityError,
    cosine_similarity,
    top_k_positions,
)


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        ([1.0, 0.0], 1.0),
        ([0.0, 1.0], 0.0),
        ([-1.0, 0.0], -1.0),
    ],
)
def test_cosine_similarity_matches_hand_calculated_examples(
    candidate: list[float],
    expected: float,
) -> None:
    assert cosine_similarity([1.0, 0.0], candidate) == pytest.approx(
        expected
    )


def test_cosine_similarity_rejects_dimension_mismatch() -> None:
    with pytest.raises(SimilarityError, match="dimension mismatch"):
        cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0])


def test_cosine_similarity_rejects_empty_vectors() -> None:
    with pytest.raises(SimilarityError, match="must not be empty"):
        cosine_similarity([], [])


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ([0.0, 0.0], [1.0, 0.0]),
        ([1.0, 0.0], [0.0, 0.0]),
    ],
)
def test_cosine_similarity_rejects_zero_vectors(
    first: list[float],
    second: list[float],
) -> None:
    with pytest.raises(SimilarityError, match="zero vector"):
        cosine_similarity(first, second)


def test_top_k_positions_returns_highest_scores_first() -> None:
    vectors = [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ]

    positions = top_k_positions([1.0, 0.0], vectors, top_k=2)

    assert positions == [0, 1]


def test_top_k_positions_preserves_input_order_for_ties() -> None:
    vectors = [
        [0.0, 1.0],
        [0.0, -1.0],
        [1.0, 0.0],
    ]

    positions = top_k_positions([1.0, 0.0], vectors, top_k=3)

    assert positions == [2, 0, 1]


def test_top_k_positions_does_not_return_missing_positions() -> None:
    positions = top_k_positions(
        [1.0, 0.0],
        [[1.0, 0.0], [0.0, 1.0]],
        top_k=5,
    )

    assert positions == [0, 1]


def test_top_k_positions_rejects_non_positive_top_k() -> None:
    with pytest.raises(SimilarityError, match="greater than 0"):
        top_k_positions([1.0, 0.0], [[1.0, 0.0]], top_k=0)


def test_handwritten_top_k_matches_faiss_order() -> None:
    chunks = [
        Chunk(
            chunk_id=f"chunk-{position}",
            document_id="document-1",
            content=content,
            source="notes.txt",
            position=position,
        )
        for position, content in enumerate(["A", "B", "C"])
    ]
    vectors = [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ]
    query_vector = [1.0, 0.0]

    handwritten_positions = top_k_positions(
        query_vector,
        vectors,
        top_k=3,
    )
    faiss_chunks = FaissChunkIndex(chunks, vectors).search(
        query_vector,
        top_k=3,
    )

    assert handwritten_positions == [0, 1, 2]
    assert [chunk.position for chunk in faiss_chunks] == handwritten_positions
