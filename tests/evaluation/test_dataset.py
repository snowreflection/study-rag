import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.evaluation.dataset import (
    ANSWERABILITY_CASES,
    EvaluationDatasetError,
    load_evaluation_cases,
)
from app.evaluation.models import EvaluationCase


def test_answerability_dataset_has_twenty_varied_cases() -> None:
    assert len(ANSWERABILITY_CASES) == 20
    assert sum(not case.should_refuse for case in ANSWERABILITY_CASES) == 11
    assert sum(case.should_refuse for case in ANSWERABILITY_CASES) == 9
    assert len({case.case_id for case in ANSWERABILITY_CASES}) == 20
    assert all(case.tags for case in ANSWERABILITY_CASES)
    all_tags = {tag for case in ANSWERABILITY_CASES for tag in case.tags}
    assert {"direct", "multi-chunk", "unanswerable"} <= all_tags


def test_multi_chunk_cases_require_multiple_expected_chunks() -> None:
    multi_chunk_cases = [
        case for case in ANSWERABILITY_CASES if "multi-chunk" in case.tags
    ]

    assert multi_chunk_cases
    assert all(len(case.expected_chunk_ids) >= 2 for case in multi_chunk_cases)


@pytest.mark.parametrize(
    "should_refuse, expected_chunk_ids",
    [(True, ["chunk-0"]), (False, [])],
)
def test_evaluation_case_rejects_inconsistent_evidence_contract(
    should_refuse: bool,
    expected_chunk_ids: list[str],
) -> None:
    with pytest.raises(ValidationError, match="expected chunks"):
        EvaluationCase(
            case_id="contract-case",
            question="问题",
            expected_chunk_ids=expected_chunk_ids,
            should_refuse=should_refuse,
            tags=["contract"],
        )


def _valid_case(**overrides: object) -> dict[str, object]:
    case: dict[str, object] = {
        "case_id": "case-1",
        "question": "支持什么格式？",
        "expected_chunk_ids": ["chunk-0"],
        "should_refuse": False,
        "tags": ["format"],
    }
    case.update(overrides)
    return case


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        encoding="utf-8",
    )


def test_load_evaluation_cases_reads_jsonl(tmp_path: Path) -> None:
    dataset = tmp_path / "cases.jsonl"
    _write_jsonl(
        dataset,
        [
            _valid_case(),
            _valid_case(
                case_id="case-2",
                expected_chunk_ids=[],
                should_refuse=True,
                tags=["refusal"],
            ),
        ],
    )

    cases = load_evaluation_cases(dataset)

    assert [case.case_id for case in cases] == ["case-1", "case-2"]


def test_evaluation_case_normalizes_tags_to_lowercase() -> None:
    case = EvaluationCase.model_validate(
        _valid_case(tags=["PDF", "Format"])
    )

    assert case.tags == ["pdf", "format"]


def test_evaluation_case_rejects_tags_duplicated_after_normalization() -> None:
    with pytest.raises(ValidationError, match="tags must be unique"):
        EvaluationCase.model_validate(_valid_case(tags=["PDF", "pdf"]))


def test_load_evaluation_cases_rejects_invalid_json_with_line_number(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        json.dumps(_valid_case(), ensure_ascii=False) + "\n{bad json}",
        encoding="utf-8",
    )

    with pytest.raises(EvaluationDatasetError, match=r"cases\.jsonl:2: invalid JSON"):
        load_evaluation_cases(dataset)


def test_load_evaluation_cases_rejects_duplicate_case_id(tmp_path: Path) -> None:
    dataset = tmp_path / "cases.jsonl"
    _write_jsonl(dataset, [_valid_case(), _valid_case(question="另一个问题")])

    with pytest.raises(EvaluationDatasetError, match="duplicate case_id: case-1"):
        load_evaluation_cases(dataset)


def test_load_evaluation_cases_allows_duplicate_question(tmp_path: Path) -> None:
    dataset = tmp_path / "cases.jsonl"
    _write_jsonl(
        dataset,
        [_valid_case(), _valid_case(case_id="case-2")],
    )

    cases = load_evaluation_cases(dataset)

    assert [case.question for case in cases] == ["支持什么格式？"] * 2


def test_load_evaluation_cases_rejects_blank_line(tmp_path: Path) -> None:
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        json.dumps(_valid_case(), ensure_ascii=False) + "\n\n",
        encoding="utf-8",
    )

    with pytest.raises(EvaluationDatasetError, match=r":2: blank lines"):
        load_evaluation_cases(dataset)
