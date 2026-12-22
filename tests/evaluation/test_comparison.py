import json
from pathlib import Path

import pytest

from app.evaluation.comparison import (
    CONFIGURATION_ORDER,
    RetrievalComparisonError,
    compare_retrieval_configurations,
    render_comparison_markdown,
)
from app.evaluation.metrics import RetrievalEvaluationRun


FIXTURE_PATH = (
    Path(__file__).parents[2] / "app" / "evaluation" / "comparison_fixture.json"
)
REPORT_PATH = Path(__file__).parents[2] / "reports" / "m3-12-retrieval-comparison.md"


def _fixture() -> tuple[int, dict[str, list[RetrievalEvaluationRun]]]:
    raw = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    runs = {
        name: [RetrievalEvaluationRun.model_validate(run) for run in raw_runs]
        for name, raw_runs in raw["configurations"].items()
    }
    return raw["k"], runs


def test_compare_retrieval_configurations_is_reproducible() -> None:
    k, runs = _fixture()

    reports = compare_retrieval_configurations(runs, k=k)

    assert [report.configuration for report in reports] == list(CONFIGURATION_ORDER)
    assert [report.summary.recall_at_k for report in reports] == pytest.approx(
        [0.875, 1.0, 1.0, 1.0]
    )
    assert [report.summary.mrr for report in reports] == pytest.approx(
        [0.875, 0.75, 0.875, 1.0]
    )
    assert [report.summary.average_latency_ms for report in reports] == pytest.approx(
        [5.4, 8.4, 12.4, 31.0]
    )


def test_render_comparison_markdown_has_fixed_order_and_precision() -> None:
    k, runs = _fixture()
    reports = compare_retrieval_configurations(runs, k=k)

    markdown = render_comparison_markdown(reports)

    assert markdown.index("| BM25 |") < markdown.index("| 向量 |")
    assert markdown.index("| 向量 |") < markdown.index("| 混合 |")
    assert markdown.index("| 混合 |") < markdown.index("| 混合 + Rerank |")
    assert "| 混合 + Rerank | 1.0000 | 1.0000 | 31.00 | 35.00 |" in markdown
    assert REPORT_PATH.read_text(encoding="utf-8") == markdown


def test_comparison_rejects_missing_configuration() -> None:
    k, runs = _fixture()
    del runs["bm25"]

    with pytest.raises(RetrievalComparisonError, match="configuration mismatch"):
        compare_retrieval_configurations(runs, k=k)


def test_comparison_rejects_different_case_set() -> None:
    k, runs = _fixture()
    runs["vector"] = runs["vector"][:-1]

    with pytest.raises(RetrievalComparisonError, match="same cases"):
        compare_retrieval_configurations(runs, k=k)


def test_comparison_rejects_different_expected_chunks() -> None:
    k, runs = _fixture()
    runs["hybrid"][0] = runs["hybrid"][0].model_copy(
        update={"expected_chunk_ids": ["chunk-1"]}
    )

    with pytest.raises(RetrievalComparisonError, match="expected chunks"):
        compare_retrieval_configurations(runs, k=k)


def test_comparison_rejects_duplicate_case_id() -> None:
    k, runs = _fixture()
    runs["bm25"].append(runs["bm25"][0])

    with pytest.raises(RetrievalComparisonError, match="duplicate case_id"):
        compare_retrieval_configurations(runs, k=k)
