"""Evaluation metrics and stratified reporting (Section 11)."""

from caucasus_cdhw.eval.metrics import (
    brier_score,
    brier_skill_score,
    pr_auc,
    roc_auc,
    optimal_threshold,
    compute_all_metrics,
)
from caucasus_cdhw.eval.reporting import (
    reference_probabilities,
    stratified_metrics,
    skill_by_scheme,
)

__all__ = [
    "brier_score",
    "brier_skill_score",
    "pr_auc",
    "roc_auc",
    "optimal_threshold",
    "compute_all_metrics",
    "reference_probabilities",
    "stratified_metrics",
    "skill_by_scheme",
]
