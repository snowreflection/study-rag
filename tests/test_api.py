from collections.abc import Sequence
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.external_calls import ExternalCallPolicy
from app.generation.fake_llm import FakeLLM
from app.generation.llm import LLMError, LLMTimeoutError
from app.main import create_app
from app.retrieval.embeddings import EmbeddingVector
from app.retrieval.fake_embedding import FakeEmbedding


def _assert_error(
    response,
    *,
    status_code: int,
    code: str,
    message: str,
) -> dict:
    assert response.status_code == status_code
    body = response.json()
    assert body["error"]["code"] == code
    assert body["error"]["message"] == message
    assert isinstance(body["error"]["details"], list)
    return body


def _client(
    *,
    llm_response: str = "StudyRAG支持TXT和Markdown。[来源1]",
) -> tuple[TestClient, FakeLLM]:
    llm = FakeLLM(llm_response)
    app = create_app(
        embedding_provider=FakeEmbedding(dimension=3),
        llm_provider=llm,
    )
    return TestClient(app), llm


def test_documents_then_query_runs_end_to_end(tmp_path: Path) -> None:
    document = tmp_path / "资料.txt"
    document.write_text("StudyRAG支持TXT和Markdown。", encoding="utf-8")
    client, llm = _client()

    document_response = client.post(
        "/documents",
        json={
            "path": str(document),
            "chunk_size": 100,
            "overlap": 0,
        },
    )
    query_response = client.post(
        "/query",
        json={"question": "StudyRAG支持什么格式？", "top_k": 1},
    )

    assert document_response.status_code == 200
    assert document_response.json() == {
        "status": "indexed",
        "chunk_count": 1,
        "dimension": 3,
    }
    assert query_response.status_code == 200
    answer_json = query_response.json()["answer"]
    assert answer_json["text"] == "StudyRAG支持TXT和Markdown。[来源1]"
    assert answer_json["citations"] == [
        {
            "sentence": "StudyRAG支持TXT和Markdown。",
            "chunk_ids": [answer_json["retrieval_results"][0]["chunk"]["chunk_id"]],
        }
    ]
    assert answer_json["retrieval_results"][0]["chunk"]["source"] == "资料.txt"
    assert answer_json["retrieval_results"][0]["rank"] == 1
    assert answer_json["refused"] is False
    assert answer_json["duration_ms"] >= 0
    assert len(llm.call_history) == 1
    assert "文件：资料.txt" in llm.call_history[0]
    assert "内容：StudyRAG支持TXT和Markdown。" in llm.call_history[0]


def test_documents_then_query_returns_successful_refusal_without_evidence(
    tmp_path: Path,
) -> None:
    class DocumentThenUnrelatedQueryEmbedding:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
            self.calls.append(list(texts))
            if len(self.calls) == 1:
                return [[1.0, 0.0] for _ in texts]
            return [[0.0, 1.0]]

    document = tmp_path / "资料.txt"
    document.write_text("StudyRAG支持TXT。", encoding="utf-8")
    embedding = DocumentThenUnrelatedQueryEmbedding()
    llm = FakeLLM("不应调用这个回答。[来源1]")
    client = TestClient(
        create_app(embedding_provider=embedding, llm_provider=llm)
    )

    document_response = client.post(
        "/documents",
        json={"path": str(document), "chunk_size": 100, "overlap": 0},
    )
    query_response = client.post(
        "/query",
        json={"question": "资料外的问题", "top_k": 1, "min_score": 0.5},
    )

    assert document_response.status_code == 200
    assert query_response.status_code == 200
    answer_json = query_response.json()["answer"]
    assert answer_json["text"] == "根据现有资料无法回答"
    assert answer_json["refused"] is True
    assert answer_json["citations"] == []
    assert len(answer_json["retrieval_results"]) == 1
    assert llm.call_history == []
    assert len(embedding.calls) == 2


def test_multichunk_document_query_serializes_ranked_citations(
    tmp_path: Path,
) -> None:
    class DocumentThenQueryEmbedding:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
            self.calls.append(list(texts))
            if len(self.calls) == 1:
                return [[1.0, 0.0], [0.0, 1.0]]
            return [[1.0, 0.5]]

    document = tmp_path / "两块资料.txt"
    document.write_text("AAAABBBB", encoding="utf-8")
    embedding = DocumentThenQueryEmbedding()
    llm = FakeLLM("两个片段共同支持结论。[来源1][来源2]")
    client = TestClient(
        create_app(embedding_provider=embedding, llm_provider=llm)
    )

    document_response = client.post(
        "/documents",
        json={"path": str(document), "chunk_size": 4, "overlap": 0},
    )
    query_response = client.post(
        "/query",
        json={"question": "两个片段是什么？", "top_k": 2, "min_score": 0.0},
    )

    assert document_response.status_code == 200
    assert document_response.json()["chunk_count"] == 2
    assert query_response.status_code == 200
    answer_json = query_response.json()["answer"]
    results = answer_json["retrieval_results"]
    assert [result["chunk"]["content"] for result in results] == ["AAAA", "BBBB"]
    assert [result["rank"] for result in results] == [1, 2]
    assert answer_json["citations"] == [
        {
            "sentence": "两个片段共同支持结论。",
            "chunk_ids": [
                results[0]["chunk"]["chunk_id"],
                results[1]["chunk"]["chunk_id"],
            ],
        }
    ]
    assert len(llm.call_history) == 1
    assert "[来源1]" in llm.call_history[0]
    assert "[来源2]" in llm.call_history[0]


def test_validation_error_does_not_clear_an_existing_index(
    tmp_path: Path,
) -> None:
    document = tmp_path / "资料.txt"
    document.write_text("StudyRAG支持TXT。", encoding="utf-8")
    client, llm = _client(llm_response="StudyRAG支持TXT。[来源1]")

    document_response = client.post(
        "/documents",
        json={"path": str(document), "chunk_size": 100, "overlap": 0},
    )
    invalid_response = client.post(
        "/query",
        json={"question": "问题", "top_k": 0},
    )
    valid_response = client.post(
        "/query",
        json={"question": "StudyRAG支持什么？", "top_k": 1},
    )

    assert document_response.status_code == 200
    _assert_error(
        invalid_response,
        status_code=422,
        code="validation_error",
        message="request validation failed",
    )
    assert valid_response.status_code == 200
    assert valid_response.json()["answer"]["refused"] is False
    assert len(llm.call_history) == 1


def test_query_requires_an_existing_index() -> None:
    client, llm = _client()

    response = client.post(
        "/query",
        json={"question": "问题", "top_k": 1},
    )

    _assert_error(
        response,
        status_code=409,
        code="index_not_ready",
        message="no document index available",
    )
    assert llm.call_history == []


def test_query_rejects_invalid_top_k_before_the_route_runs() -> None:
    client, llm = _client()

    response = client.post(
        "/query",
        json={"question": "问题", "top_k": 0},
    )

    body = _assert_error(
        response,
        status_code=422,
        code="validation_error",
        message="request validation failed",
    )
    assert body["error"]["details"][0]["location"] == ["body", "top_k"]
    assert llm.call_history == []


def test_query_rejects_string_top_k_instead_of_coercing_it() -> None:
    client, llm = _client()

    response = client.post(
        "/query",
        json={"question": "private question", "top_k": "1"},
    )

    body = _assert_error(
        response,
        status_code=422,
        code="validation_error",
        message="request validation failed",
    )
    assert body["error"]["details"][0]["type"] == "int_type"
    assert "private question" not in response.text
    assert llm.call_history == []


def test_query_rejects_boolean_top_k_as_a_strict_integer() -> None:
    client, llm = _client()

    response = client.post(
        "/query",
        json={"question": "question", "top_k": True},
    )

    body = _assert_error(
        response,
        status_code=422,
        code="validation_error",
        message="request validation failed",
    )
    assert body["error"]["details"][0]["type"] == "int_type"
    assert llm.call_history == []


def test_query_rejects_invalid_min_score_before_the_route_runs() -> None:
    client, llm = _client()

    response = client.post(
        "/query",
        json={"question": "问题", "top_k": 1, "min_score": 1.1},
    )

    _assert_error(
        response,
        status_code=422,
        code="validation_error",
        message="request validation failed",
    )
    assert llm.call_history == []


def test_documents_returns_not_found_for_missing_file(tmp_path: Path) -> None:
    client, _ = _client()

    response = client.post(
        "/documents",
        json={
            "path": str(tmp_path / "missing.txt"),
            "chunk_size": 100,
            "overlap": 0,
        },
    )

    _assert_error(
        response,
        status_code=404,
        code="document_not_found",
        message="document file was not found",
    )


def test_documents_returns_bad_request_for_invalid_chunk_settings(
    tmp_path: Path,
) -> None:
    document = tmp_path / "资料.txt"
    document.write_text("正文", encoding="utf-8")
    client, _ = _client()

    response = client.post(
        "/documents",
        json={
            "path": str(document),
            "chunk_size": 10,
            "overlap": 10,
        },
    )

    body = _assert_error(
        response,
        status_code=422,
        code="validation_error",
        message="request validation failed",
    )
    assert "overlap" in body["error"]["details"][0]["message"]


def test_documents_requires_an_embedding_provider() -> None:
    client = TestClient(create_app())

    response = client.post(
        "/documents",
        json={"path": "资料.txt", "chunk_size": 100, "overlap": 0},
    )

    _assert_error(
        response,
        status_code=503,
        code="embedding_provider_unavailable",
        message="embedding provider is not configured",
    )


def test_query_embedding_timeout_short_circuits_before_llm(
    tmp_path: Path,
) -> None:
    class DocumentThenTimeoutEmbedding:
        def __init__(self) -> None:
            self.calls = 0
            self.fake = FakeEmbedding(dimension=3)

        def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
            self.calls += 1
            if self.calls > 1:
                raise TimeoutError("embedding timed out")
            return self.fake.embed(texts)

    document = tmp_path / "资料.txt"
    document.write_text("StudyRAG支持TXT。", encoding="utf-8")
    embedding = DocumentThenTimeoutEmbedding()
    llm = FakeLLM("回答。[来源1]")
    app = create_app(
        embedding_provider=embedding,
        llm_provider=llm,
        call_policy=ExternalCallPolicy(
            timeout_seconds=1,
            max_attempts=3,
            retry_delay_seconds=0,
        ),
    )
    client = TestClient(app)
    assert client.post(
        "/documents",
        json={"path": str(document), "chunk_size": 100, "overlap": 0},
    ).status_code == 200

    response = client.post(
        "/query",
        json={"question": "问题", "top_k": 1},
    )

    _assert_error(
        response,
        status_code=504,
        code="model_timeout",
        message="external model request timed out",
    )
    assert embedding.calls == 4
    assert llm.call_history == []


def test_llm_timeout_retries_only_llm_call(tmp_path: Path) -> None:
    class CountingEmbedding(FakeEmbedding):
        def __init__(self) -> None:
            super().__init__(dimension=3)
            self.calls = 0

        def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
            self.calls += 1
            return super().embed(texts)

    class TimeoutLLM:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str) -> str:
            self.calls += 1
            raise LLMTimeoutError("LLM timed out")

    document = tmp_path / "资料.txt"
    document.write_text("StudyRAG支持TXT。", encoding="utf-8")
    embedding = CountingEmbedding()
    llm = TimeoutLLM()
    app = create_app(
        embedding_provider=embedding,
        llm_provider=llm,
        call_policy=ExternalCallPolicy(
            timeout_seconds=1,
            max_attempts=3,
            retry_delay_seconds=0,
        ),
    )
    client = TestClient(app)
    assert client.post(
        "/documents",
        json={"path": str(document), "chunk_size": 100, "overlap": 0},
    ).status_code == 200

    response = client.post(
        "/query",
        json={"question": "StudyRAG支持什么？", "top_k": 1},
    )

    _assert_error(
        response,
        status_code=504,
        code="model_timeout",
        message="external model request timed out",
    )
    assert embedding.calls == 2
    assert llm.calls == 3


def test_permanent_llm_error_is_not_retried(tmp_path: Path) -> None:
    class PermanentFailureLLM:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str) -> str:
            self.calls += 1
            raise LLMError("invalid API key: secret-value")

    document = tmp_path / "资料.txt"
    document.write_text("StudyRAG支持TXT。", encoding="utf-8")
    llm = PermanentFailureLLM()
    app = create_app(
        embedding_provider=FakeEmbedding(dimension=3),
        llm_provider=llm,
        call_policy=ExternalCallPolicy(
            timeout_seconds=1,
            max_attempts=3,
            retry_delay_seconds=0,
        ),
    )
    client = TestClient(app)
    assert client.post(
        "/documents",
        json={"path": str(document), "chunk_size": 100, "overlap": 0},
    ).status_code == 200

    response = client.post(
        "/query",
        json={"question": "StudyRAG支持什么？", "top_k": 1},
    )

    _assert_error(
        response,
        status_code=502,
        code="llm_provider_failed",
        message="language model request failed",
    )
    assert llm.calls == 1
    assert "secret-value" not in response.text
