from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from app.evaluation.metrics import (
    RetrievalEvaluationRun,
    RetrievalMetricSummary,
    summarize_retrieval_runs,
)


CONFIGURATION_ORDER = (
    "bm25",
    "vector",
    "hybrid",
    "hybrid_rerank",
)


class RetrievalComparisonError(ValueError):
    """Raised when retrieval configurations are not fairly comparable."""


class RetrievalConfigurationReport(BaseModel):
    """One named retrieval configuration and its metric summary."""

    model_config = ConfigDict(extra="forbid")

    configuration: str
    summary: RetrievalMetricSummary


def compare_retrieval_configurations(
    runs_by_configuration: Mapping[str, Sequence[RetrievalEvaluationRun]],
    *,
    k: int,
) -> tuple[RetrievalConfigurationReport, ...]:
    """Compare four configurations only when their evaluation cases match."""

    actual_names = set(runs_by_configuration)
    expected_names = set(CONFIGURATION_ORDER)
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        raise RetrievalComparisonError(
            f"configuration mismatch: missing={missing}, extra={extra}"
        )

    baseline_contract: dict[str, tuple[str, ...]] | None = None
    reports: list[RetrievalConfigurationReport] = []

    for configuration in CONFIGURATION_ORDER:
        runs = list(runs_by_configuration[configuration])
        contract = _case_contract(runs, configuration=configuration)
        if baseline_contract is None:
            baseline_contract = contract
        elif contract != baseline_contract:
            raise RetrievalComparisonError(
                f"{configuration} must use the same cases and expected chunks"
            )

        reports.append(
            RetrievalConfigurationReport(
                configuration=configuration,
                summary=summarize_retrieval_runs(runs, k=k),
            )
        )

    return tuple(reports)


def render_comparison_markdown(
    reports: Sequence[RetrievalConfigurationReport],
) -> str:
    """Render a deterministic Markdown table in the fixed configuration order."""

    reports_by_name = {report.configuration: report for report in reports}
    if set(reports_by_name) != set(CONFIGURATION_ORDER) or len(reports) != len(
        CONFIGURATION_ORDER
    ):
        raise RetrievalComparisonError("reports must contain each configuration once")

    first_summary = reports_by_name[CONFIGURATION_ORDER[0]].summary
    lines = [
        "# M3-12 检索配置对比",
        "",
        "> 离线固定样例；延迟为可复现实验输入，不代表生产机器实测性能。",
        "",
        f"- Top-K：`{first_summary.k}`",
        f"- 总案例：`{first_summary.total_cases}`",
        f"- 质量计分案例：`{first_summary.scored_cases}`",
        "",
        "| 配置 | Recall@K | MRR | 平均延迟(ms) | 最大延迟(ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    display_names = {
        "bm25": "BM25",
        "vector": "向量",
        "hybrid": "混合",
        "hybrid_rerank": "混合 + Rerank",
    }
    for configuration in CONFIGURATION_ORDER:
        summary = reports_by_name[configuration].summary
        lines.append(
            "| "
            f"{display_names[configuration]} | "
            f"{summary.recall_at_k:.4f} | "
            f"{summary.mrr:.4f} | "
            f"{summary.average_latency_ms:.2f} | "
            f"{summary.max_latency_ms:.2f} |"
        )
    return "\n".join(lines) + "\n"


def _case_contract(
    runs: Sequence[RetrievalEvaluationRun],
    *,
    configuration: str,
) -> dict[str, tuple[str, ...]]:
    contract: dict[str, tuple[str, ...]] = {}
    for run in runs:
        if run.case_id in contract:
            raise RetrievalComparisonError(
                f"{configuration} contains duplicate case_id: {run.case_id}"
            )
        contract[run.case_id] = tuple(run.expected_chunk_ids)
    return contract
