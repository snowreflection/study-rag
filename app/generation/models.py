from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.retrieval.models import RetrievalResult


NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class Citation(BaseModel):
    """A sentence in the answer and the evidence chunks that support it."""

    model_config = ConfigDict(extra="forbid")

    sentence: NonEmptyStr
    chunk_ids: list[NonEmptyStr] = Field(min_length=1)

    @field_validator("chunk_ids")
    @classmethod
    def reject_duplicate_chunk_ids(cls, chunk_ids: list[str]) -> list[str]:
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("chunk_ids must not contain duplicates")
        return chunk_ids


class Answer(BaseModel):
    """A grounded answer together with evidence and execution metadata."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    text: NonEmptyStr
    retrieval_results: list[RetrievalResult]
    citations: list[Citation]
    refused: bool
    duration_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_citation_chunk_ids(self) -> Self:
        available_chunk_ids = {
            result.chunk.chunk_id for result in self.retrieval_results
        }
        cited_chunk_ids = {
            chunk_id
            for citation in self.citations
            for chunk_id in citation.chunk_ids
        }
        missing_chunk_ids = cited_chunk_ids - available_chunk_ids
        if missing_chunk_ids:
            missing_text = ", ".join(sorted(missing_chunk_ids))
            raise ValueError(
                f"citations reference unknown chunk ids: {missing_text}"
            )
        return self
