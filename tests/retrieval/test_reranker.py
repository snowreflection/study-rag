from collections.abc import Sequence

import pytest

from app.ingestion.models import Chunk
from app.retrieval.fake_reranker import FakeReranker
from app.retrieval.models import RetrievalResult
from app.retrieval.reranker import RerankerError, apply_reranker


def _result(identifier: str, *, score: float, rank: int) -> RetrievalResult:
    return RetrievalResult(
        chunk=Chunk(
            chunk_id=f"chunk-{identifier}",
            document_id="document-test",
            content=f"正文{identifier}",
            source="notes.md",
            position=ord(identifier) - ord("a"),
        ),
        score=score,
        rank=rank,
    )


def _candidates() -> list[RetrievalResult]:
    return [
        _result("a", score=0.8, rank=1),
        _result("b", score=0.7, rank=2),
        _result("c", score=0.6, rank=3),
    ]


def test_apply_reranker_rescores_reorders_and_renumbers_candidates() -> None:
    reranker = FakeReranker(
        {"chunk-a": 0.7, "chunk-b": 0.95, "chunk-c": 0.2}
    )

    results = apply_reranker(
        "哪个片段最相关？",
        _candidates(),
        reranker=reranker,
        enabled=True,
        top_k=3,
    )

    assert [result.chunk.chunk_id for result in results] == [
        "chunk-b",
        "chunk-a",
        "chunk-c",
    ]
    assert [result.score for result in results] == [0.95, 0.7, 0.2]
    assert [result.rank for result in results] == [1, 2, 3]


def test_apply_reranker_applies_top_k_after_reranking() -> None:
    reranker = FakeReranker(
        {"chunk-a": 0.7, "chunk-b": 0.95, "chunk-c": 0.2}
    )

    results = apply_reranker(
        "问题",
        _candidates(),
        reranker=reranker,
        enabled=True,
        top_k=2,
    )

    assert [result.chunk.chunk_id for result in results] == [
        "chunk-b",
        "chunk-a",
    ]
    assert [result.rank for result in results] == [1, 2]


def test_apply_reranker_disabled_preserves_original_order_without_call() -> None:
    reranker = FakeReranker(
        {"chunk-a": 0.1, "chunk-b": 0.9, "chunk-c": 0.8}
    )

    results = apply_reranker(
        "问题",
        _candidates(),
        reranker=reranker,
        enabled=False,
        top_k=2,
    )

    assert results == _candidates()[:2]
    assert reranker.call_history == []


def test_apply_reranker_empty_candidates_skip_provider() -> None:
    reranker = FakeReranker({})

    assert apply_reranker(
        "问题",
        [],
        reranker=reranker,
        enabled=True,
        top_k=2,
    ) == []
    assert reranker.call_history == []


def test_reranker_protocol_uses_structural_interface() -> None:
    class ReverseReranker:
        def rerank(
            self,
            question: str,
            results: Sequence[RetrievalResult],
        ) -> list[RetrievalResult]:
            return list(reversed(results))

    results = apply_reranker(
        "问题",
        _candidates(),
        reranker=ReverseReranker(),
        enabled=True,
        top_k=3,
    )

    assert [result.chunk.chunk_id for result in results] == [
        "chunk-c",
        "chunk-b",
        "chunk-a",
    ]
    assert [result.rank for result in results] == [1, 2, 3]


class _MalformedReranker:
    def __init__(self, output: list[RetrievalResult]) -> None:
        self.output = output

    def rerank(
        self,
        question: str,
        results: Sequence[RetrievalResult],
    ) -> list[RetrievalResult]:
        return self.output


def test_apply_reranker_rejects_duplicate_output_chunks() -> None:
    candidates = _candidates()

    with pytest.raises(RerankerError, match="duplicate chunks"):
        apply_reranker(
            "问题",
            candidates,
            reranker=_MalformedReranker(
                [candidates[1], candidates[1], candidates[0]]
            ),
            enabled=True,
            top_k=3,
        )


def test_apply_reranker_rejects_changed_candidate_set() -> None:
    candidates = _candidates()

    with pytest.raises(RerankerError, match="changed the candidate set"):
        apply_reranker(
            "问题",
            candidates,
            reranker=_MalformedReranker(candidates[:2]),
            enabled=True,
            top_k=2,
        )


def test_apply_reranker_rejects_changed_chunk_data() -> None:
    candidates = _candidates()
    changed = candidates[0].model_copy(
        update={"chunk": candidates[0].chunk.model_copy(update={"content": "篡改"})}
    )

    with pytest.raises(RerankerError, match="changed candidate chunk data"):
        apply_reranker(
            "问题",
            candidates,
            reranker=_MalformedReranker([changed, *candidates[1:]]),
            enabled=True,
            top_k=3,
        )


def test_apply_reranker_requires_provider_when_enabled() -> None:
    with pytest.raises(RerankerError, match="requires a provider"):
        apply_reranker(
            "问题",
            _candidates(),
            reranker=None,
            enabled=True,
            top_k=1,
        )


@pytest.mark.parametrize("question", ["", "   "])
def test_apply_reranker_rejects_empty_question_when_enabled(
    question: str,
) -> None:
    with pytest.raises(RerankerError, match="question cannot be empty"):
        apply_reranker(
            question,
            _candidates(),
            reranker=FakeReranker({}),
            enabled=True,
            top_k=1,
        )


@pytest.mark.parametrize("top_k", [0, -1, True])
def test_apply_reranker_rejects_invalid_top_k(top_k: object) -> None:
    with pytest.raises(RerankerError, match="top_k"):
        apply_reranker(
            "问题",
            _candidates(),
            reranker=None,
            enabled=False,
            top_k=top_k,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("enabled", ["false", 0, None])
def test_apply_reranker_rejects_non_boolean_enabled(enabled: object) -> None:
    with pytest.raises(RerankerError, match="enabled must be a boolean"):
        apply_reranker(
            "问题",
            _candidates(),
            reranker=None,
            enabled=enabled,  # type: ignore[arg-type]
            top_k=1,
        )


def test_apply_reranker_wraps_provider_failure() -> None:
    class BrokenReranker:
        def rerank(
            self,
            question: str,
            results: Sequence[RetrievalResult],
        ) -> list[RetrievalResult]:
            raise RuntimeError("model unavailable")

    with pytest.raises(RerankerError, match="provider failed") as captured:
        apply_reranker(
            "问题",
            _candidates(),
            reranker=BrokenReranker(),
            enabled=True,
            top_k=1,
        )

    assert isinstance(captured.value.__cause__, RuntimeError)
