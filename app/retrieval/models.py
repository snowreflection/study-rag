from pydantic import BaseModel, ConfigDict, Field

from app.ingestion.models import Chunk


class RetrievalResult(BaseModel):
    """One ranked chunk returned by a retrieval operation."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    chunk: Chunk
    score: float
    rank: int = Field(ge=1)
