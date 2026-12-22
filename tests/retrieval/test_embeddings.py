from collections.abc import Sequence

from app.retrieval.embeddings import EmbeddingProvider, EmbeddingVector


class ExampleEmbedding:
    def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        return [
            [float(index), float(len(text))]
            for index, text in enumerate(texts)
        ]


def _embed_for_retrieval(
    provider: EmbeddingProvider,
    texts: Sequence[str],
) -> list[EmbeddingVector]:
    return provider.embed(texts)


def test_business_code_accepts_a_compatible_embedding_provider() -> None:
    vectors = _embed_for_retrieval(
        ExampleEmbedding(),
        ["cat", "study rag"],
    )

    assert vectors == [
        [0.0, 3.0],
        [1.0, 9.0],
    ]
