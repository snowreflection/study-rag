import pytest

from app.retrieval.fake_embedding import FakeEmbedding


def test_fake_embedding_returns_hand_calculable_vectors() -> None:
    provider = FakeEmbedding(dimension=3)

    vectors = provider.embed(["A", "ABCD", "学习"])

    assert vectors == [
        [65.0, 0.0, 0.0],
        [133.0, 66.0, 67.0],
        [23398.0, 20064.0, 0.0],
    ]


def test_fake_embedding_is_deterministic() -> None:
    provider = FakeEmbedding(dimension=3)
    texts = ["cat", "学习"]

    first = provider.embed(texts)
    second = provider.embed(texts)

    assert first == second


def test_fake_embedding_uses_configured_dimension() -> None:
    provider = FakeEmbedding(dimension=5)

    vectors = provider.embed(["A", "AB"])

    assert [len(vector) for vector in vectors] == [5, 5]


def test_fake_embedding_accepts_an_empty_batch() -> None:
    provider = FakeEmbedding(dimension=3)

    assert provider.embed([]) == []


@pytest.mark.parametrize("dimension", [0, -1])
def test_fake_embedding_rejects_non_positive_dimension(
    dimension: int,
) -> None:
    with pytest.raises(ValueError, match="dimension must be greater than 0"):
        FakeEmbedding(dimension=dimension)
