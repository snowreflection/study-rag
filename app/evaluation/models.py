from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)


NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class EvaluationCase(BaseModel):
    """One fixed answerability case and its expected evidence contract."""

    model_config = ConfigDict(extra="forbid")

    case_id: NonEmptyStr
    question: NonEmptyStr
    expected_chunk_ids: list[NonEmptyStr] = Field(default_factory=list)
    should_refuse: bool
    tags: list[NonEmptyStr] = Field(min_length=1)

    @field_validator("tags")
    @classmethod
    def normalize_tags(cls, tags: list[str]) -> list[str]:
        return [tag.lower() for tag in tags]

    @model_validator(mode="after")
    def validate_answerability_contract(self) -> "EvaluationCase":
        if len(self.expected_chunk_ids) != len(set(self.expected_chunk_ids)):
            raise ValueError("expected chunk ids must be unique")
        if len(self.tags) != len(set(self.tags)):
            raise ValueError("tags must be unique")

        has_expected_evidence = bool(self.expected_chunk_ids)
        if has_expected_evidence == self.should_refuse:
            raise ValueError(
                "refused cases must have no expected chunks, and answerable "
                "cases must have expected chunks"
            )
        return self
