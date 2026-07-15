"""Skill, discrimination and probabilistic metrics (Section 11).

Given the strong class imbalance, PR-AUC and the Brier Skill Score vs climatology
are the primary metrics; accuracy is intentionally not reported.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def brier_score(y_true, y_prob) -> float:
    y_true = np.asarray(y_true, dtype="float64")
    y_prob = np.asarray(y_prob, dtype="float64")
    return float(np.mean((y_prob - y_true) ** 2))


def brier_skill_score(y_true, y_prob, y_ref) -> float:
    """BSS = 1 − BS(forecast) / BS(reference). Positive = better than reference."""
    bs = brier_score(y_true, y_prob)
    bs_ref = brier_score(y_true, y_ref)
    if bs_ref <= 0:
        return float("nan")
    return float(1.0 - bs / bs_ref)


def pr_auc(y_true, y_prob) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


def roc_auc(y_true, y_prob) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def safe_log_loss(y_true, y_prob) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6), labels=[0, 1]))


def optimal_threshold(y_true, y_prob) -> float:
    """Threshold maximizing F1 on the precision–recall curve."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    if len(thr) == 0:
        return 0.5
    return float(thr[max(0, np.nanargmax(f1[:-1]))])


def compute_all_metrics(y_true, y_prob, y_ref=None, n_bins: int = 10) -> dict:
    """Full metric bundle for one (model × stratum) prediction set."""
    from caucasus_cdhw.calibration.reliability import (
        calibration_slope_intercept,
        expected_calibration_error,
        maximum_calibration_error,
    )

    y_true = np.asarray(y_true, dtype="int")
    y_prob = np.asarray(y_prob, dtype="float64")
    thr = optimal_threshold(y_true, y_prob)
    y_hat = (y_prob >= thr).astype(int)
    slope, intercept = calibration_slope_intercept(y_true, y_prob)
    out = {
        "n": int(len(y_true)),
        "base_rate": float(np.mean(y_true)),
        "pr_auc": pr_auc(y_true, y_prob),
        "roc_auc": roc_auc(y_true, y_prob),
        "brier": brier_score(y_true, y_prob),
        "log_loss": safe_log_loss(y_true, y_prob),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "threshold": thr,
        "ece": expected_calibration_error(y_true, y_prob, n_bins),
        "mce": maximum_calibration_error(y_true, y_prob, n_bins),
        "cal_slope": slope,
        "cal_intercept": intercept,
    }
    if y_ref is not None:
        out["bss"] = brier_skill_score(y_true, y_prob, y_ref)
    return out
