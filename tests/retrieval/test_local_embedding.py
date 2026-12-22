from pathlib import Path

import pytest

from app.retrieval import local_embedding
from app.retrieval.local_embedding import (
    EmbeddingModelError,
    LocalChineseEmbedding,
    MODEL_NAME,
    OUTPUT_DIMENSION,
)


class ExampleEncodedVectors:
    def __init__(self, vectors: list[list[float]]) -> None:
        self._vectors = vectors

    def tolist(self) -> list[list[float]]:
        return self._vectors


class ExampleModel:
    def __init__(self, vectors: list[list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[tuple[list[str], bool]] = []

    def encode(
        self,
        texts: list[str],
        *,
        normalize_embeddings: bool,
    ) -> ExampleEncodedVectors:
        self.calls.append((texts, normalize_embeddings))
        return ExampleEncodedVectors(self.vectors)


def _install_example_model(
    monkeypatch: pytest.MonkeyPatch,
    model: ExampleModel,
) -> None:
    monkeypatch.setattr(
        local_embedding,
        "_load_model",
        lambda cache_folder, device: model,
    )


def test_local_embedding_records_model_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ExampleModel([[0.0] * OUTPUT_DIMENSION])
    _install_example_model(monkeypatch, model)

    provider = LocalChineseEmbedding()

    assert provider.model_name == MODEL_NAME
    assert provider.output_dimension == 512


def test_local_embedding_returns_one_normalized_vector_per_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = [
        [0.0] * OUTPUT_DIMENSION,
        [1.0] * OUTPUT_DIMENSION,
        [2.0] * OUTPUT_DIMENSION,
    ]
    model = ExampleModel(expected)
    _install_example_model(monkeypatch, model)
    provider = LocalChineseEmbedding()
    texts = ["猫喜欢吃鱼", "小猫爱吃鱼", "数据库事务回滚"]

    vectors = provider.embed(texts)

    assert vectors == expected
    assert model.calls == [(texts, True)]
    assert [len(vector) for vector in vectors] == [512, 512, 512]


def test_local_embedding_accepts_an_empty_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ExampleModel([])
    _install_example_model(monkeypatch, model)
    provider = LocalChineseEmbedding()

    assert provider.embed([]) == []
    assert model.calls == []


def test_local_embedding_uses_the_requested_cache_and_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    received: list[tuple[Path, str]] = []
    model = ExampleModel([])

    def load_model(cache_folder: Path, device: str) -> ExampleModel:
        received.append((cache_folder, device))
        return model

    monkeypatch.setattr(local_embedding, "_load_model", load_model)

    LocalChineseEmbedding(cache_folder=tmp_path, device="cpu")

    assert received == [(tmp_path, "cpu")]


def test_local_embedding_wraps_model_load_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_to_load(cache_folder: Path, device: str) -> ExampleModel:
        raise OSError("model cache is damaged")

    monkeypatch.setattr(local_embedding, "_load_model", fail_to_load)

    with pytest.raises(
        EmbeddingModelError,
        match="failed to load local embedding model",
    ) as caught:
        LocalChineseEmbedding()

    assert isinstance(caught.value.__cause__, OSError)


def test_local_embedding_wraps_encode_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenModel(ExampleModel):
        def encode(
            self,
            texts: list[str],
            *,
            normalize_embeddings: bool,
        ) -> ExampleEncodedVectors:
            raise RuntimeError("encoding failed")

    _install_example_model(monkeypatch, BrokenModel([]))
    provider = LocalChineseEmbedding()

    with pytest.raises(
        EmbeddingModelError,
        match="failed to encode texts",
    ) as caught:
        provider.embed(["学习"])

    assert isinstance(caught.value.__cause__, RuntimeError)


def test_local_embedding_rejects_vector_count_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ExampleModel([[0.0] * OUTPUT_DIMENSION])
    _install_example_model(monkeypatch, model)
    provider = LocalChineseEmbedding()

    with pytest.raises(EmbeddingModelError, match="count mismatch"):
        provider.embed(["第一段", "第二段"])


def test_local_embedding_rejects_vector_dimension_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ExampleModel([[0.0] * (OUTPUT_DIMENSION - 1)])
    _install_example_model(monkeypatch, model)
    provider = LocalChineseEmbedding()

    with pytest.raises(EmbeddingModelError, match="dimension mismatch"):
        provider.embed(["学习"])
