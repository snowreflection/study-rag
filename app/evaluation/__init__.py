"""Offline retrieval and answer quality evaluation."""

from app.evaluation.comparison import (
    CONFIGURATION_ORDER,
    RetrievalComparisonError,
    RetrievalConfigurationReport,
    compare_retrieval_configurations,
    render_comparison_markdown,
)
from app.evaluation.dataset import (
    ANSWERABILITY_CASES,
    EvaluationDatasetError,
    load_evaluation_cases,
)
from app.evaluation.models import EvaluationCase
from app.evaluation.metrics import (
    EvaluationMetricError,
    RetrievalEvaluationRun,
    RetrievalMetricSummary,
    recall_at_k,
    reciprocal_rank,
    summarize_retrieval_runs,
)

__all__ = [
    "ANSWERABILITY_CASES",
    "CONFIGURATION_ORDER",
    "EvaluationCase",
    "EvaluationDatasetError",
    "EvaluationMetricError",
    "RetrievalEvaluationRun",
    "RetrievalComparisonError",
    "RetrievalConfigurationReport",
    "RetrievalMetricSummary",
    "load_evaluation_cases",
    "compare_retrieval_configurations",
    "recall_at_k",
    "reciprocal_rank",
    "render_comparison_markdown",
    "summarize_retrieval_runs",
]
