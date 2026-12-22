"""J1 production persistence and commercial API integration tests (>=25)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.generation.fake_llm import FakeLLM
from app.generation.llm import LLMError, LLMTimeoutError
from app.main import create_production_app
from app.service import HashingEmbedding

ROOT = Path(__file__).resolve().parents[1]


class CountingEmbedding(HashingEmbedding):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.embedded_texts = 0

    def embed(self, texts):
        self.calls += 1
        self.embedded_texts += len(texts)
        return super().embed(texts)


def _make_app(tmp_path, embedding=None, llm=None):
    return create_production_app(
        storage_dir=tmp_path / "store",
        embedding_provider=embedding or HashingEmbedding(),
        llm_provider=llm or FakeLLM(default_response="根据证据，HTTP 409 Conflict 表示状态冲突。[来源1]"),
    )


@pytest.fixture()
def client(tmp_path):
    app = _make_app(tmp_path)
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def loaded(client):
    r = client.post("/api/documents/load-demo")
    assert r.status_code == 200
    return client


def test_production_app_health_legacy_contract(client):
    assert client.get("/health").json() == {"status": "ok", "service": "study-rag"}


def test_load_demo_loads_eight_documents(client):
    r = client.post("/api/documents/load-demo")
    assert r.status_code == 200
    body = r.json()
    assert body["loaded_count"] == 8 and body["skipped_count"] == 0
    assert body["stats"]["total_documents"] == 8
    assert body["stats"]["total_chunks"] > 0
    assert body["stats"]["index_ready"] is True


def test_documents_list_shape(client):
    client.post("/api/documents/load-demo")
    body = client.get("/api/documents").json()
    assert len(body["documents"]) == 8
    assert set(body["documents"][0]) >= {"document_id", "source", "title", "chunk_count", "created_at"}
    assert body["total_documents"] == 8 and body["total_chunks"] == body["stats"]["total_chunks"]
    assert body["stats"]["vector_dimension"] == 512


def test_load_demo_second_call_skips_all(client):
    client.post("/api/documents/load-demo")
    second = client.post("/api/documents/load-demo").json()
    assert second["loaded_count"] == 0 and second["skipped_count"] == 8
    assert second["stats"]["total_documents"] == 8


def test_document_chunks_endpoint(client):
    client.post("/api/documents/load-demo")
    doc_id = client.get("/api/documents").json()["documents"][0]["document_id"]
    r = client.get(f"/api/documents/{doc_id}/chunks")
    assert r.status_code == 200
    body = r.json()
    assert body["chunk_count"] == len(body["chunks"]) > 0
    c = body["chunks"][0]
    assert {"chunk_id", "position", "char_count", "preview"} <= set(c)
    assert c["char_count"] >= len(c["preview"]) > 0


def test_document_chunks_404(client):
    assert client.get("/api/documents/nope/chunks").status_code == 404


def test_upload_markdown_success(client):
    r = client.post("/api/documents/upload", files={"file": ("note.md", "# Note\n\nSQLite busy_timeout is 5000 ms.".encode(), "text/markdown")})
    assert r.status_code == 200
    b = r.json()
    assert b["status"] == "indexed" and b["chunk_count"] >= 1
    assert b["document_id"].startswith("doc-")


def test_upload_txt_success(client):
    r = client.post("/api/documents/upload", files={"file": ("note.txt", "纯文本资料".encode(), "text/plain")})
    assert r.status_code == 200 and r.json()["status"] == "indexed"


def test_upload_invalid_extension_400(client):
    r = client.post("/api/documents/upload", files={"file": ("evil.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_file_type"


def test_upload_path_traversal_rejected_400(client):
    r = client.post("/api/documents/upload", files={"file": ("../../etc/passwd.txt", b"hello", "text/plain")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_filename"


def test_upload_too_large_413(client):
    data = b"a" * (2 * 1024 * 1024 + 1)
    r = client.post("/api/documents/upload", files={"file": ("big.txt", data, "text/plain")})
    assert r.status_code == 413 and r.json()["error"]["code"] == "file_too_large"


def test_upload_invalid_utf8_400(client):
    r = client.post("/api/documents/upload", files={"file": ("bad.txt", b"\xff\xfe\x00bad", "text/plain")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_encoding"


def test_upload_empty_file_400(client):
    r = client.post("/api/documents/upload", files={"file": ("empty.txt", b"   ", "text/plain")})
    assert r.status_code == 400


def test_upload_missing_file_422(client):
    assert client.post("/api/documents/upload").status_code == 422


def test_upload_invalid_chunk_params_422(client):
    r = client.post("/api/documents/upload", files={"file": ("a.txt", b"abc", "text/plain")}, data={"chunk_size": "100", "overlap": "100"})
    assert r.status_code == 422


def test_upload_duplicate_is_skipped_duplicate(client):
    a = client.post("/api/documents/upload", files={"file": ("same.md", "# A\n\nalpha text".encode(), "text/markdown")})
    b = client.post("/api/documents/upload", files={"file": ("same.md", "# A\n\nalpha text".encode(), "text/markdown")})
    assert a.json()["status"] == "indexed" and b.json()["status"] == "skipped_duplicate"
    assert a.json()["document_id"] == b.json()["document_id"]
    assert client.get("/api/documents").json()["total_documents"] == 1


def test_duplicate_skip_does_not_call_embedding(tmp_path):
    emb = CountingEmbedding()
    app = _make_app(tmp_path, embedding=emb)
    with TestClient(app) as c:
        data = {"file": ("same.md", b"# A\n\nalpha text", "text/markdown")}
        c.post("/api/documents/upload", files=data)
        calls_before = emb.calls
        c.post("/api/documents/upload", files=data)
        assert emb.calls == calls_before


def test_same_content_different_chunk_params_409(client):
    data = {"file": ("same.md", b"# A\n\nalpha text", "text/markdown")}
    assert client.post("/api/documents/upload", files=data).status_code == 200
    r = client.post("/api/documents/upload", files=data, data={"chunk_size": "200", "overlap": "20"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "document_conflict"


def test_upload_new_document_appends(client):
    client.post("/api/documents/upload", files={"file": ("a.txt", b"alpha beta " * 50, "text/plain")})
    client.post("/api/documents/upload", files={"file": ("b.txt", b"gamma delta " * 50, "text/plain")})
    assert client.get("/api/documents").json()["total_documents"] == 2


def test_same_source_changed_content_new_document(client):
    a = client.post("/api/documents/upload", files={"file": ("same.md", b"# A\n\nfirst version", "text/markdown")}).json()
    b = client.post("/api/documents/upload", files={"file": ("same.md", b"# A\n\nsecond version", "text/markdown")}).json()
    assert a["document_id"] != b["document_id"] and b["status"] == "indexed"


def test_upload_chunk_rows_match_response(client):
    r = client.post("/api/documents/upload", files={"file": ("c.txt", b"chunk me " * 200, "text/plain")})
    doc = r.json()["document_id"]
    chunks = client.get(f"/api/documents/{doc}/chunks").json()
    assert chunks["chunk_count"] == r.json()["chunk_count"]


def test_restart_restores_documents_and_stats(tmp_path):
    app1 = _make_app(tmp_path)
    with TestClient(app1) as c1:
        c1.post("/api/documents/load-demo")
        before = c1.get("/api/documents").json()
    app2 = _make_app(tmp_path)
    with TestClient(app2) as c2:
        after = c2.get("/api/documents").json()
    assert [d["document_id"] for d in after["documents"]] == [d["document_id"] for d in before["documents"]]
    assert after["stats"]["total_chunks"] == before["stats"]["total_chunks"]
    assert after["stats"]["index_ready"] is True


def test_restart_restores_chunk_contents(tmp_path):
    app1 = _make_app(tmp_path)
    with TestClient(app1) as c1:
        c1.post("/api/documents/load-demo")
        doc_id = c1.get("/api/documents").json()["documents"][0]["document_id"]
        cs1 = c1.get(f"/api/documents/{doc_id}/chunks").json()["chunks"]
    with TestClient(_make_app(tmp_path)) as c2:
        cs2 = c2.get(f"/api/documents/{doc_id}/chunks").json()["chunks"]
    assert [[x["chunk_id"], x["content"]] for x in cs1] == [[x["chunk_id"], x["content"]] for x in cs2]


def test_restart_restores_bm25_ranking(tmp_path):
    app1 = _make_app(tmp_path, llm=FakeLLM(default_response="依据 [来源1]"))
    with TestClient(app1) as c1:
        c1.post("/api/documents/load-demo")
        a = c1.post("/api/query/hybrid", json={"question": "SQLite BEGIN IMMEDIATE", "mode": "bm25", "top_k": 3}).json()
    with TestClient(_make_app(tmp_path)) as c2:
        b = c2.post("/api/query/hybrid", json={"question": "SQLite BEGIN IMMEDIATE", "mode": "bm25", "top_k": 3}).json()
    assert [h["chunk_id"] for h in a["hits"]] == [h["chunk_id"] for h in b["hits"]]


def test_restart_restores_query_history(tmp_path):
    with TestClient(_make_app(tmp_path)) as c1:
        c1.post("/api/documents/load-demo")
        c1.post("/api/query/hybrid", json={"question": "SQLite BEGIN IMMEDIATE", "mode": "bm25", "top_k": 3})
        before = c1.get("/api/history").json()["total"]
    with TestClient(_make_app(tmp_path)) as c2:
        assert c2.get("/api/history").json()["total"] == before > 0


def test_delete_document_removes_and_stats(client):
    client.post("/api/documents/load-demo")
    doc = client.get("/api/documents").json()["documents"][0]["document_id"]
    r = client.delete(f"/api/documents/{doc}")
    assert r.status_code == 200 and r.json()["deleted"] == doc
    assert client.get("/api/documents").json()["total_documents"] == 7


def test_delete_unknown_404(client):
    assert client.delete("/api/documents/nope").status_code == 404


def test_deleted_document_not_recalled(client):
    client.post("/api/documents/load-demo")
    doc = client.get("/api/documents").json()["documents"][0]["document_id"]
    chunk_ids = {c["chunk_id"] for c in client.get(f"/api/documents/{doc}/chunks").json()["chunks"]}
    client.delete(f"/api/documents/{doc}")
    r = client.post("/api/query/hybrid", json={"question": "HTTP REST 状态码", "mode": "bm25", "top_k": 20})
    assert not (chunk_ids & {h["chunk_id"] for h in r.json()["hits"]})


def test_delete_then_restart_absent(tmp_path):
    with TestClient(_make_app(tmp_path)) as c1:
        c1.post("/api/documents/load-demo")
        doc = c1.get("/api/documents").json()["documents"][0]["document_id"]
        c1.delete(f"/api/documents/{doc}")
    with TestClient(_make_app(tmp_path)) as c2:
        assert doc not in [d["document_id"] for d in c2.get("/api/documents").json()["documents"]]


def test_query_hybrid_structure(client):
    client.post("/api/documents/load-demo")
    r = client.post("/api/query/hybrid", json={"question": "SQLite BEGIN IMMEDIATE 写锁", "mode": "hybrid", "vector_weight": 0.6, "top_k": 5, "min_score": 0.0})
    assert r.status_code == 200
    body = r.json()
    for key in ("query_id", "request_id", "mode", "vector_weight", "top_k", "answer", "refused", "citations", "hits", "duration_ms"):
        assert key in body
    assert body["mode"] == "hybrid" and len(body["hits"]) <= 5


@pytest.mark.parametrize("mode", ["hybrid", "vector", "bm25"])
def test_query_all_three_modes_work(client, mode):
    client.post("/api/documents/load-demo")
    r = client.post("/api/query/hybrid", json={"question": "SQLite BEGIN IMMEDIATE", "mode": mode, "top_k": 3})
    assert r.status_code == 200 and r.json()["mode"] == mode and 1 <= len(r.json()["hits"]) <= 3


def test_query_invalid_mode_422(client):
    assert client.post("/api/query/hybrid", json={"question": "x", "mode": "magic"}).status_code == 422


@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
def test_vector_weight_boundaries_ok(client, weight):
    client.post("/api/documents/load-demo")
    r = client.post("/api/query/hybrid", json={"question": "SQLite", "mode": "hybrid", "vector_weight": weight})
    assert r.status_code == 200


@pytest.mark.parametrize("weight", [-0.1, 1.1])
def test_vector_weight_out_of_range_422(client, weight):
    assert client.post("/api/query/hybrid", json={"question": "SQLite", "vector_weight": weight}).status_code == 422


@pytest.mark.parametrize("top_k", [0, 51])
def test_top_k_boundaries_422(client, top_k):
    assert client.post("/api/query/hybrid", json={"question": "SQLite", "top_k": top_k}).status_code == 422


def test_query_empty_question_422(client):
    assert client.post("/api/query/hybrid", json={"question": "   "}).status_code == 422


def test_query_no_documents_409(client):
    assert client.post("/api/query/hybrid", json={"question": "anything"}).status_code == 409


def test_query_min_score_can_force_refusal(client):
    client.post("/api/documents/load-demo")
    r = client.post("/api/query/hybrid", json={"question": "SQLite", "mode": "bm25", "top_k": 3, "min_score": 20})
    assert r.status_code == 200
    assert r.json()["refused"] is True and r.json()["citations"] == []


def test_query_response_has_request_id_header(client):
    client.post("/api/documents/load-demo")
    r = client.post("/api/query/hybrid", json={"question": "SQLite", "top_k": 3})
    assert r.headers.get("X-Request-ID") == r.json()["request_id"] and r.json()["request_id"]


def test_history_records_success(client):
    client.post("/api/documents/load-demo")
    q = client.post("/api/query/hybrid", json={"question": "SQLite", "top_k": 3}).json()
    h = client.get("/api/history").json()
    assert h["total"] >= 1
    first = h["items"][0]
    assert first["query_id"] == q["query_id"] and first["status"] == "succeeded"
    assert first["hit_count"] == len(q["hits"]) and first["mode"] == "hybrid"


def test_history_refused_filter(client):
    client.post("/api/documents/load-demo")
    client.post("/api/query/hybrid", json={"question": "SQLite", "mode": "bm25", "top_k": 3, "min_score": 20})
    h = client.get("/api/history", params={"status": "refused"}).json()
    assert h["total"] >= 1 and all(x["refused"] is True for x in h["items"])


def test_history_status_filter_succeeded(client):
    h = client.get("/api/history", params={"status": "succeeded"}).json()
    assert all(x["status"] == "succeeded" for x in h["items"])


def test_history_limit(client):
    client.post("/api/documents/load-demo")
    for _ in range(3):
        client.post("/api/query/hybrid", json={"question": "SQLite", "top_k": 1})
    assert len(client.get("/api/history", params={"limit": 2}).json()["items"]) == 2


class RaisingLLM:
    def generate(self, prompt):
        raise LLMError("secret sk-notleaking should not appear")


class TimeoutLLM:
    def generate(self, prompt):
        raise LLMTimeoutError("timeout")


def test_llm_failure_returns_502_and_records_safe_error(tmp_path):
    app = _make_app(tmp_path, llm=RaisingLLM())
    with TestClient(app) as c:
        c.post("/api/documents/load-demo")
        r = c.post("/api/query/hybrid", json={"question": "SQLite", "top_k": 3})
        assert r.status_code == 502 and r.json()["error"]["code"] == "llm_provider_failed"
        assert "sk-notleaking" not in r.text
        h = c.get("/api/history").json()["items"][0]
        assert h["status"] == "failed" and h["error_type"] == "LLMError"
        assert "sk-notleaking" not in json.dumps(h)


def test_llm_timeout_returns_504(tmp_path):
    app = _make_app(tmp_path, llm=TimeoutLLM())
    with TestClient(app) as c:
        c.post("/api/documents/load-demo")
        r = c.post("/api/query/hybrid", json={"question": "SQLite", "top_k": 3})
        assert r.status_code == 504 and r.json()["error"]["code"] == "model_timeout"


def test_evals_latest_endpoint_returns_json(client):
    r = client.get("/api/evals/latest")
    assert r.status_code == 200
    body = r.json()
    if body.get("available"):
        assert "eval_mode" in body or "metrics" in body