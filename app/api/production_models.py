"""Pydantic v2 contracts for the commercial StudyRAG Studio production API (/api/...)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UploadResponse(BaseModel):
    document_id: str
    source: str
    title: str | None = None
    chunk_count: int
    status: Literal["indexed", "skipped_duplicate"]
    duration_ms: float = 0.0
    message: str = ""


class DocumentSummary(BaseModel):
    document_id: str
    source: str
    title: str | None = None
    chunk_count: int
    created_at: str = ""


class IndexStats(BaseModel):
    total_documents: int = 0
    total_chunks: int = 0
    vector_dimension: int = 0
    embedding_backend: str = "unknown"
    llm_backend: str = "unknown"
    index_ready: bool = False


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]
    stats: IndexStats
    total_documents: int = 0
    total_chunks: int = 0


class ChunkPreview(BaseModel):
    chunk_id: str
    position: int
    char_count: int
    preview: str
    content: str = ""


class DocumentChunksResponse(BaseModel):
    document_id: str
    chunk_count: int
    chunks: list[ChunkPreview]


class DeleteDocumentResponse(BaseModel):
    deleted: str
    stats: IndexStats


class LoadDemoResponse(BaseModel):
    loaded_count: int
    skipped_count: int
    documents: list[DocumentSummary]
    stats: IndexStats


class QueryHybridRequest(StrictModel):
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    vector_weight: float = Field(default=0.6, ge=0.0, le=1.0, strict=True)
    top_k: int = Field(default=5, ge=1, le=50, strict=True)
    min_score: float = Field(default=0.0, ge=-1.0, le=20.0, strict=True)


class QueryHitOut(BaseModel):
    rank: int
    chunk_id: str
    document_id: str
    source: str
    position: int
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None
    preview: str


class CitationOut(BaseModel):
    sentence: str
    chunk_ids: list[str]
    markers: list[int] = Field(default_factory=list)


class QueryHybridResponse(BaseModel):
    query_id: str
    request_id: str
    mode: str
    vector_weight: float
    top_k: int
    answer: str
    refused: bool
    citations: list[CitationOut]
    hits: list[QueryHitOut]
    duration_ms: float
    token_usage: dict = Field(default_factory=dict)


class HistoryItem(BaseModel):
    query_id: str
    question: str
    mode: str | None = None
    hit_count: int = 0
    duration_ms: float = 0.0
    refused: bool | None = None
    status: str = "succeeded"
    error_type: str | None = None
    created_at: str = ""
    request_id: str | None = None
    answer_preview: str | None = None


class HistoryResponse(BaseModel):
    items: list[HistoryItem]
    total: int
    records: list[HistoryItem] = Field(default_factory=list)