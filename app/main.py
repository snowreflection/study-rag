import logging
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request, status

from app.api.errors import ApiError, register_exception_handlers
from app.api.models import (
    DocumentRequest,
    DocumentResponse,
    QueryRequest,
    QueryResponse,
)
from app.core.external_calls import ExternalCallPolicy, ExternalCallTimeoutError
from app.core.logging import (
    LOGGER_NAME,
    configure_logging,
    reset_request_id,
    set_request_id,
)
from app.generation.llm import LLMError, LLMProvider
from app.generation.pipeline import QueryPipelineError, answer_question_async
from app.ingestion.pipeline import index_document_async
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.faiss_index import FaissChunkIndex, FaissIndexError


configure_logging()
logger = logging.getLogger(f"{LOGGER_NAME}.api")


def create_app(
    embedding_provider: EmbeddingProvider | None = None,
    llm_provider: LLMProvider | None = None,
    call_policy: ExternalCallPolicy | None = None,
) -> FastAPI:
    app = FastAPI(title="StudyRAG")
    register_exception_handlers(app)
    app.state.embedding_provider = embedding_provider
    app.state.llm_provider = llm_provider
    app.state.index = None
    app.state.call_policy = call_policy or ExternalCallPolicy()

    @app.middleware("http")
    async def add_request_context(request: Request, call_next):
        request_id = uuid4().hex
        token = set_request_id(request_id)
        request.state.request_id = request_id
        started_at = perf_counter()
        request_context = {
            "method": request.method,
            "path": request.url.path,
        }
        logger.info("request.started", extra=request_context)

        try:
            response = await call_next(request)
        except Exception as error:
            logger.error(
                "request.failed",
                extra={
                    **request_context,
                    "duration_ms": (perf_counter() - started_at) * 1000,
                    "error_type": type(error).__name__,
                },
            )
            raise
        else:
            response.headers["X-Request-ID"] = request_id
            logger.info(
                "request.completed",
                extra={
                    **request_context,
                    "duration_ms": (perf_counter() - started_at) * 1000,
                    "status_code": response.status_code,
                },
            )
            return response
        finally:
            reset_request_id(token)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "study-rag"}

    @app.post("/documents", response_model=DocumentResponse)
    async def create_document(request: DocumentRequest) -> DocumentResponse:
        provider = app.state.embedding_provider
        if provider is None:
            raise ApiError(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                code="embedding_provider_unavailable",
                message="embedding provider is not configured",
            )

        try:
            index = await index_document_async(
                request.path,
                provider,
                chunk_size=request.chunk_size,
                overlap=request.overlap,
                call_policy=app.state.call_policy,
            )
        except ExternalCallTimeoutError as error:
            raise ApiError(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                code="model_timeout",
                message="external model request timed out",
            ) from error
        except FileNotFoundError as error:
            raise ApiError(
                status_code=status.HTTP_404_NOT_FOUND,
                code="document_not_found",
                message="document file was not found",
            ) from error
        except (ValueError, FaissIndexError) as error:
            raise ApiError(
                status_code=status.HTTP_400_BAD_REQUEST,
                code="document_invalid",
                message="document could not be indexed",
            ) from error

        app.state.index = index
        return DocumentResponse(
            status="indexed",
            chunk_count=index.count,
            dimension=index.dimension,
        )

    @app.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest) -> QueryResponse:
        embedding = app.state.embedding_provider
        llm = app.state.llm_provider
        index: FaissChunkIndex | None = app.state.index

        if embedding is None or llm is None:
            raise ApiError(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                code="query_provider_unavailable",
                message="query providers are not configured",
            )
        if index is None:
            raise ApiError(
                status_code=status.HTTP_409_CONFLICT,
                code="index_not_ready",
                message="no document index available",
            )

        try:
            answer = await answer_question_async(
                request.question,
                index,
                embedding,
                llm,
                top_k=request.top_k,
                min_score=request.min_score,
                call_policy=app.state.call_policy,
            )
        except ExternalCallTimeoutError as error:
            raise ApiError(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                code="model_timeout",
                message="external model request timed out",
            ) from error
        except (QueryPipelineError, FaissIndexError) as error:
            raise ApiError(
                status_code=status.HTTP_400_BAD_REQUEST,
                code="query_invalid",
                message="query could not be completed",
            ) from error
        except LLMError as error:
            raise ApiError(
                status_code=status.HTTP_502_BAD_GATEWAY,
                code="llm_provider_failed",
                message="language model request failed",
            ) from error

        return QueryResponse(answer=answer)

    return app

def create_production_app(
    storage_dir: str | Path | None = None,
    embedding_provider=None,
    llm_provider=None,
    call_policy: ExternalCallPolicy | None = None,
):
    """Commercial StudyRAG Studio app: persistent multi-doc service + /api/* routes.

    create_app(...) above stays byte-for-byte compatible for the 350 baseline tests.
    """
    from app.production_api import register_production_routes
    from app.service import ProductionService, build_default_embedding_provider, build_default_llm_provider

    if embedding_provider is None:
        embedding_provider = build_default_embedding_provider()
    if llm_provider is None:
        llm_provider = build_default_llm_provider()
    production = create_app(embedding_provider=embedding_provider, llm_provider=llm_provider, call_policy=call_policy)
    service = ProductionService(storage_dir=storage_dir, embedding_provider=embedding_provider, llm_provider=llm_provider)
    production.state.service = service
    production.state.index = service._vector_index
    register_production_routes(production)
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    static_dir = Path(__file__).resolve().parent / "static"
    if (static_dir / "index.html").exists():
        production.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @production.get("/", include_in_schema=False)
        def _studyrag_ui():
            return FileResponse(static_dir / "index.html")
    return production


# Default ASGI entrypoint: the commercial production application.
app = create_production_app()