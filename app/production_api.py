"""Commercial production API routes for StudyRAG Studio (/api/...)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import File, Form, Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.errors import ApiError
from app.api.production_models import (
    DeleteDocumentResponse,
    DocumentChunksResponse,
    DocumentListResponse,
    HistoryResponse,
    LoadDemoResponse,
    QueryHybridRequest,
    QueryHybridResponse,
    UploadResponse,
)
from app.service import MAX_UPLOAD_BYTES, ProductionService, ProductionServiceError

ROOT = Path(__file__).resolve().parents[1]
EVAL_REPORT_PATH = ROOT / "reports" / "live_rag_eval_report.json"


def _map_error(exc: ProductionServiceError) -> ApiError:
    return ApiError(status_code=exc.status_code, code=exc.code, message=exc.message)


def _safe_filename(filename: str | None) -> str:
    if not filename:
        raise ApiError(status_code=400, code="invalid_filename", message="filename is required")
    if "/" in filename or "\\" in filename or ".." in filename:
        raise ApiError(status_code=400, code="invalid_filename", message="path traversal filename is not allowed")
    name = Path(filename).name
    if not name or name in (".", ".."):
        raise ApiError(status_code=400, code="invalid_filename", message="invalid filename")
    return name


def register_production_routes(app) -> None:
    def service(request: Request) -> ProductionService:
        return request.app.state.service

    @app.post("/api/documents/upload", response_model=UploadResponse)
    async def upload_document(
        request: Request,
        file: UploadFile = File(...),
        chunk_size: int = Form(500),
        overlap: int = Form(50),
    ):
        name = _safe_filename(file.filename)
        suffix = Path(name).suffix.lower()
        if suffix not in (".md", ".txt"):
            raise ApiError(status_code=400, code="unsupported_file_type", message="only .md and .txt files are supported")
        if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
            raise ApiError(status_code=422, code="invalid_chunk_params", message="overlap must be >=0 and smaller than chunk_size")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise ApiError(status_code=413, code="file_too_large", message="file exceeds 2MB limit")
        try:
            content = data.decode("utf-8")
        except UnicodeDecodeError:
            raise ApiError(status_code=400, code="invalid_encoding", message="file must be valid UTF-8")
        if not content.strip():
            raise ApiError(status_code=400, code="empty_document", message="document is empty")
        try:
            result = await run_in_threadpool(service(request).upload_document, name, content, chunk_size=chunk_size, overlap=overlap)
        except ProductionServiceError as exc:
            raise _map_error(exc)
        request.app.state.index = service(request)._vector_index
        return result

    @app.post("/api/documents/load-demo", response_model=LoadDemoResponse)
    def load_demo(request: Request):
        try:
            result = service(request).load_demo()
        except ProductionServiceError as exc:
            raise _map_error(exc)
        request.app.state.index = service(request)._vector_index
        return result

    @app.get("/api/documents", response_model=DocumentListResponse)
    def list_documents(request: Request):
        try:
            svc = service(request)
            docs = svc.list_documents()
            return {"documents": docs, "stats": svc.stats(), "total_documents": len(docs), "total_chunks": sum(d["chunk_count"] for d in docs)}
        except ProductionServiceError as exc:
            raise _map_error(exc)

    @app.get("/api/documents/{document_id}/chunks", response_model=DocumentChunksResponse)
    def document_chunks(document_id: str, request: Request):
        svc = service(request)
        chunks = svc.get_chunks(document_id)
        if chunks is None:
            raise ApiError(status_code=404, code="document_not_found", message="document not found")
        return {"document_id": document_id, "chunk_count": len(chunks), "chunks": chunks}

    @app.delete("/api/documents/{document_id}", response_model=DeleteDocumentResponse)
    def delete_document(document_id: str, request: Request):
        try:
            result = service(request).delete_document(document_id)
        except ProductionServiceError as exc:
            raise _map_error(exc)
        request.app.state.index = service(request)._vector_index
        return result

    @app.post("/api/query/hybrid", response_model=QueryHybridResponse)
    def query_hybrid(payload: QueryHybridRequest, request: Request):
        from app.generation.llm import LLMError, LLMTimeoutError
        from app.generation.pipeline import QueryPipelineError

        try:
            result = service(request).query_hybrid(
                payload.question, payload.mode, payload.vector_weight, payload.top_k,
                payload.min_score, request_id=getattr(request.state, "request_id", ""),
            )
        except ProductionServiceError as exc:
            raise _map_error(exc)
        except LLMTimeoutError:
            raise ApiError(status_code=504, code="model_timeout", message="language model request timed out")
        except LLMError:
            raise ApiError(status_code=502, code="llm_provider_failed", message="language model request failed")
        except QueryPipelineError:
            raise ApiError(status_code=400, code="query_invalid", message="query could not be completed")
        return result

    @app.get("/api/history", response_model=HistoryResponse)
    def history(request: Request, limit: int = Query(100, ge=1, le=500), status: str | None = Query(None)):
        return service(request).list_history(limit=limit, status=status)

    @app.get("/api/evals/latest")
    def evals_latest():
        if not EVAL_REPORT_PATH.exists():
            return {"available": False, "message": "live_rag_eval_report.json not generated yet"}
        try:
            payload = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {"available": False, "message": "eval report unreadable"}
        if isinstance(payload, dict):
            payload = dict(payload)
            payload["available"] = True
            try:
                rs = json.loads((ROOT / "reports" / "run_summary.json").read_text(encoding="utf-8"))
                payload["total_tests"] = rs.get("tests_total") or (rs.get("tests") or {}).get("total") or 0
            except Exception:
                payload["total_tests"] = 0
        return payload