from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class DocumentRecord(BaseModel):
    """Document metadata that survives process restarts."""

    model_config = ConfigDict(extra="forbid")

    document_id: NonEmptyStr
    source: NonEmptyStr
    content_hash: NonEmptyStr
    title: NonEmptyStr | None = None
    created_at: datetime


class ChunkRecord(BaseModel):
    """One persisted chunk belonging to a document."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: NonEmptyStr
    document_id: NonEmptyStr
    position: int = Field(ge=0)
    content: NonEmptyStr


class QueryRecord(BaseModel):
    """One successful or failed question execution."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    query_id: NonEmptyStr
    question: NonEmptyStr
    status: Literal["succeeded", "failed"] = "succeeded"
    answer_text: NonEmptyStr | None = None
    refused: bool | None = None
    duration_ms: float = Field(ge=0)
    error_type: NonEmptyStr | None = None
    error_message: NonEmptyStr | None = None
    created_at: datetime

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if self.status == "succeeded":
            if self.answer_text is None or self.refused is None:
                raise ValueError("successful query requires answer_text and refused")
            if self.error_type is not None or self.error_message is not None:
                raise ValueError("successful query must not contain error fields")
        else:
            if self.answer_text is not None or self.refused is not None:
                raise ValueError("failed query must not contain answer fields")
            if self.error_type is None or self.error_message is None:
                raise ValueError("failed query requires error_type and error_message")
        return self


class QueryHitRecord(BaseModel):
    """One ranked retrieval candidate observed during a query."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    query_id: NonEmptyStr
    chunk_id: NonEmptyStr
    score: float
    rank: int = Field(ge=1)


class EvaluationRecord(BaseModel):
    """Optional retrieval metrics for one query execution."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    evaluation_id: NonEmptyStr
    query_id: NonEmptyStr
    case_id: NonEmptyStr
    recall_at_k: float = Field(ge=0, le=1)
    reciprocal_rank: float = Field(ge=0, le=1)
    created_at: datetime
