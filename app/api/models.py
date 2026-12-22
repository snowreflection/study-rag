from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.generation.models import Answer


NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class DocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: NonEmptyStr
    chunk_size: int = Field(default=500, gt=0, strict=True)
    overlap: int = Field(default=50, ge=0, strict=True)

    @model_validator(mode="after")
    def validate_overlap(self) -> "DocumentRequest":
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self


class DocumentResponse(BaseModel):
    status: Literal["indexed"]
    chunk_count: int = Field(ge=1)
    dimension: int = Field(ge=1)


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    question: NonEmptyStr
    top_k: int = Field(default=5, gt=0, strict=True)
    min_score: float = Field(default=0.5, ge=-1.0, le=1.0, strict=True)


class QueryResponse(BaseModel):
    answer: Answer


class ErrorDetail(BaseModel):
    location: list[str | int]
    type: str
    message: str


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorBody
