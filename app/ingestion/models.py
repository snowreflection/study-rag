from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: NonEmptyStr
    content: NonEmptyStr
    source: NonEmptyStr
    title: NonEmptyStr | None = None


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: NonEmptyStr
    document_id: NonEmptyStr
    content: NonEmptyStr
    source: NonEmptyStr
    position: int = Field(ge=0)
