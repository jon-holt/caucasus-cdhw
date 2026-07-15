"""Reliability diagnostics: reliability curve, ECE, MCE, calibration slope/intercept."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def reliability_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """Equal-width reliability binning.

    Returns ``(bin_conf, bin_acc, bin_count, bin_edges)`` where ``bin_conf`` is the
    mean predicted probability and ``bin_acc`` the observed frequency per bin.
    """
    y_true = np.asarray(y_true, dtype="float64")
    y_prob = np.asarray(y_prob, dtype="float64")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges[1:-1]), 0, n_bins - 1)
    conf = np.full(n_bins, np.nan)
    acc = np.full(n_bins, np.nan)
    count = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        m = idx == b
        count[b] = int(m.sum())
        if count[b] > 0:
            conf[b] = y_prob[m].mean()
            acc[b] = y_true[m].mean()
    return conf, acc, count, edges


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """ECE: count-weighted mean |accuracy − confidence| over bins."""
    conf, acc, count, _ = reliability_curve(y_true, y_prob, n_bins)
    m = count > 0
    if not m.any():
        return float("nan")
    return float(np.sum(count[m] * np.abs(acc[m] - conf[m])) / count.sum())


def maximum_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """MCE: maximum |accuracy − confidence| over populated bins."""
    conf, acc, count, _ = reliability_curve(y_true, y_prob, n_bins)
    m = count > 0
    if not m.any():
        return float("nan")
    return float(np.max(np.abs(acc[m] - conf[m])))


def calibration_slope_intercept(y_true, y_prob) -> tuple[float, float]:
    """Logistic-recalibration slope and intercept: fit ``y ~ logit(p)``.

    A perfectly calibrated forecast has slope 1 and intercept 0."""
    p = np.clip(np.asarray(y_prob, dtype="float64"), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    y = np.asarray(y_true, dtype="int")
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    lr = LogisticRegression(max_iter=1000)
    lr.fit(logit, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])
