import json
from pathlib import Path

from pydantic import ValidationError

from app.evaluation.models import EvaluationCase


class EvaluationDatasetError(ValueError):
    """Raised when an evaluation JSONL file violates the dataset contract."""


DEFAULT_DATASET_PATH = Path(__file__).with_name("cases.jsonl")


def load_evaluation_cases(path: str | Path) -> tuple[EvaluationCase, ...]:
    """Load and validate one evaluation case per JSONL line."""

    dataset_path = Path(path)
    cases: list[EvaluationCase] = []
    seen_case_ids: set[str] = set()

    try:
        lines = dataset_path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise EvaluationDatasetError(
            f"{dataset_path}: dataset must be UTF-8 encoded"
        ) from exc

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise EvaluationDatasetError(
                f"{dataset_path}:{line_number}: blank lines are not allowed"
            )

        try:
            raw_case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvaluationDatasetError(
                f"{dataset_path}:{line_number}: invalid JSON: {exc.msg}"
            ) from exc

        try:
            case = EvaluationCase.model_validate(raw_case)
        except ValidationError as exc:
            raise EvaluationDatasetError(
                f"{dataset_path}:{line_number}: invalid evaluation case: {exc}"
            ) from exc

        if case.case_id in seen_case_ids:
            raise EvaluationDatasetError(
                f"{dataset_path}:{line_number}: duplicate case_id: {case.case_id}"
            )
        seen_case_ids.add(case.case_id)
        cases.append(case)

    if not cases:
        raise EvaluationDatasetError(f"{dataset_path}: dataset must not be empty")

    return tuple(cases)


ANSWERABILITY_CASES = load_evaluation_cases(DEFAULT_DATASET_PATH)
