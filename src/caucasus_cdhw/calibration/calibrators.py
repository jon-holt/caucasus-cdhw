"""Isotonic and Platt (sigmoid) calibrators, fit on a held-out calibration slice."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class Calibrator:
    """Wrap a fitted calibration map with a uniform ``transform`` interface."""

    def __init__(self, method: str, model):
        self.method = method
        self.model = model

    def transform(self, probs: np.ndarray) -> np.ndarray:
        probs = np.asarray(probs, dtype="float64")
        if self.method == "isotonic":
            out = self.model.predict(probs)
        elif self.method == "sigmoid":
            logits = _safe_logit(probs).reshape(-1, 1)
            out = self.model.predict_proba(logits)[:, 1]
        else:  # pragma: no cover
            raise ValueError(self.method)
        return np.clip(out, 1e-6, 1 - 1e-6)


def _safe_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibrator(probs: np.ndarray, y: np.ndarray, method: str = "isotonic") -> Calibrator:
    """Fit a calibrator mapping raw probabilities to calibrated probabilities.

    * ``isotonic`` — monotonic non-parametric (primary).
    * ``sigmoid`` — Platt scaling (logistic on the logit of the raw probability).
    """
    probs = np.asarray(probs, dtype="float64")
    y = np.asarray(y, dtype="int")
    if method == "isotonic":
        ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        ir.fit(probs, y)
        return Calibrator("isotonic", ir)
    if method == "sigmoid":
        lr = LogisticRegression(max_iter=1000)
        lr.fit(_safe_logit(probs).reshape(-1, 1), y)
        return Calibrator("sigmoid", lr)
    raise ValueError(f"Unknown calibration method {method!r}")
