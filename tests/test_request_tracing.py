import asyncio
import json
from collections.abc import Sequence
from io import StringIO
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.external_calls import ExternalCallPolicy, call_sync_with_retry
from app.core.logging import (
    configure_logging,
    get_request_id,
    reset_request_id,
    set_request_id,
)
from app.generation.fake_llm import FakeLLM
from app.generation.llm import LLMTimeoutError
from app.main import create_app
from app.retrieval.embeddings import EmbeddingVector
from app.retrieval.fake_embedding import FakeEmbedding


def _log_entries(stream: StringIO) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_request_context_is_isolated_and_reset_after_each_task() -> None:
    stream = StringIO()
    logger = configure_logging(stream=stream).getChild("context_test")

    async def worker(request_id: str) -> None:
        token = set_request_id(request_id)
        try:
            await asyncio.sleep(0)
            logger.info("worker.completed")
        finally:
            reset_request_id(token)

    async def run_workers() -> None:
        await asyncio.gather(worker("request-a"), worker("request-b"))

    asyncio.run(run_workers())

    assert {
        entry["request_id"] for entry in _log_entries(stream)
    } == {"request-a", "request-b"}
    assert get_request_id() is None


def test_request_context_reaches_blocking_worker_thread() -> None:
    observed_request_ids: list[str | None] = []
    token = set_request_id("request-thread")
    try:
        result = asyncio.run(
            call_sync_with_retry(
                lambda: observed_request_ids.append(get_request_id()) or "done",
                operation_name="test operation",
                policy=ExternalCallPolicy(max_attempts=1),
            )
        )
    finally:
        reset_request_id(token)

    assert result == "done"
    assert observed_request_ids == ["request-thread"]
    assert get_request_id() is None


def test_successful_query_uses_one_request_id_across_the_pipeline(
    tmp_path: Path,
) -> None:
    private_text = "private-study-rag-evidence"
    private_question = "private-study-rag-question"
    document = tmp_path / "notes.txt"
    document.write_text(private_text, encoding="utf-8")
    app = create_app(
        embedding_provider=FakeEmbedding(dimension=3),
        llm_provider=FakeLLM("Supported.[\u6765\u6e901]"),
    )
    stream = StringIO()
    configure_logging(stream=stream)
    client = TestClient(app)

    document_response = client.post(
        "/documents",
        json={"path": str(document), "chunk_size": 100, "overlap": 0},
    )
    query_response = client.post(
        "/query",
        json={"question": private_question, "top_k": 1, "min_score": -1},
    )

    assert document_response.status_code == 200
    assert query_response.status_code == 200
    request_id = query_response.headers["X-Request-ID"]
    assert request_id
    assert request_id != document_response.headers["X-Request-ID"]

    query_entries = [
        entry
        for entry in _log_entries(stream)
        if entry["request_id"] == request_id
    ]
    messages = {entry["message"] for entry in query_entries}
    assert {
        "request.started",
        "external_call.started",
        "external_call.completed",
        "retrieval.completed",
        "generation.completed",
        "request.completed",
    } <= messages
    assert {entry["request_id"] for entry in query_entries} == {request_id}
    assert private_text not in stream.getvalue()
    assert private_question not in stream.getvalue()


def test_timeout_retries_share_the_response_request_id(tmp_path: Path) -> None:
    class CountingEmbedding(FakeEmbedding):
        def __init__(self) -> None:
            super().__init__(dimension=3)
            self.calls = 0

        def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
            self.calls += 1
            return super().embed(texts)

    class TimeoutLLM:
        def generate(self, prompt: str) -> str:
            raise LLMTimeoutError("secret provider detail")

    document = tmp_path / "notes.txt"
    document.write_text("retrievable evidence", encoding="utf-8")
    embedding = CountingEmbedding()
    app = create_app(
        embedding_provider=embedding,
        llm_provider=TimeoutLLM(),
        call_policy=ExternalCallPolicy(
            timeout_seconds=1,
            max_attempts=3,
            retry_delay_seconds=0,
        ),
    )
    stream = StringIO()
    configure_logging(stream=stream)
    client = TestClient(app)
    assert client.post(
        "/documents",
        json={"path": str(document), "chunk_size": 100, "overlap": 0},
    ).status_code == 200

    response = client.post(
        "/query",
        json={"question": "retrievable evidence", "top_k": 1, "min_score": -1},
    )

    assert response.status_code == 504
    request_id = response.headers["X-Request-ID"]
    entries = [
        entry
        for entry in _log_entries(stream)
        if entry["request_id"] == request_id
    ]
    llm_attempts = [
        entry["attempt"]
        for entry in entries
        if entry["message"] == "external_call.started"
        and entry["operation"] == "llm"
    ]
    assert llm_attempts == [1, 2, 3]
    assert any(
        entry["message"] == "request.completed"
        and entry["status_code"] == 504
        for entry in entries
    )
    assert "secret provider detail" not in stream.getvalue()


def test_validation_error_response_still_has_request_id() -> None:
    app = create_app(
        embedding_provider=FakeEmbedding(dimension=3),
        llm_provider=FakeLLM("unused"),
    )
    stream = StringIO()
    configure_logging(stream=stream)
    client = TestClient(app)

    response = client.post(
        "/query",
        json={"question": "question", "top_k": 0},
    )

    assert response.status_code == 422
    request_id = response.headers["X-Request-ID"]
    entries = [
        entry
        for entry in _log_entries(stream)
        if entry["request_id"] == request_id
    ]
    assert [entry["message"] for entry in entries] == [
        "request.started",
        "request.completed",
    ]
    assert entries[-1]["status_code"] == 422
