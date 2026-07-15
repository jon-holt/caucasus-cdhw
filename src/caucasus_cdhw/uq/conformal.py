"""Mondrian (class-conditional) conformal prediction (Section 10.1).

Split-conformal classification: nonconformity score s = 1 − p(true class) on a
held-out calibration set, with **class-conditional** quantiles (Mondrian) so
coverage holds within each class despite imbalance. Test prediction sets contain
every label k with 1 − p_k ≤ q̂_k; sets may be empty, singletons or {0,1}.

The Mondrian taxonomy can be extended beyond the class label: passing ``groups`` to
:meth:`MondrianConformal.fit` calibrates a separate per-class quantile *within each
group* (e.g. per season). This restores group-conditional coverage by construction,
which a single pooled class-conditional calibration does not guarantee when the
nonconformity distribution shifts across groups — as it does across seasons, where a
pooled calibration leaves the summer (JJA) block under-covered.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class MondrianConformal:
    """Class-conditional split-conformal predictor for binary classification.

    When ``groups`` are supplied at fit time the calibration is additionally
    conditioned on the group (a season-, subregion- or season×subregion label), so
    the finite-sample coverage guarantee holds within each group as well as within
    each class. Groups absent at prediction time fall back to the pooled
    class-conditional quantile.
    """

    def __init__(self, alpha: float = 0.10):
        self.alpha = float(alpha)
        self.qhat_: dict[int, float] = {}          # pooled class-conditional quantiles
        self.group_qhat_: dict[tuple, float] = {}  # (group, class) -> quantile
        self.grouped_: bool = False

    def _class_quantile(self, scores: np.ndarray) -> float:
        n = scores.size
        if n == 0:
            return 1.0
        # Finite-sample-corrected (1−alpha) quantile.
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        return float(np.quantile(scores, level, method="higher"))

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray,
            groups: np.ndarray | pd.Series | None = None) -> "MondrianConformal":
        """Calibrate per-class nonconformity quantiles on a held-out slice.

        If ``groups`` is given, also calibrate a per-class quantile within each group;
        the pooled per-class quantiles are always computed and used as the fallback
        for groups that are absent (or empty for a class) at prediction time.
        """
        probs_cal = _as_2col(probs_cal)
        y_cal = np.asarray(y_cal, dtype="int")
        for k in (0, 1):
            mask = y_cal == k
            self.qhat_[k] = self._class_quantile(1.0 - probs_cal[mask, k])

        self.grouped_ = groups is not None
        self.group_qhat_ = {}
        if self.grouped_:
            g = np.asarray(groups)
            for grp in np.unique(g):
                for k in (0, 1):
                    mask = (g == grp) & (y_cal == k)
                    if mask.sum() == 0:
                        # No calibration examples of this class in this group: use the
                        # pooled quantile rather than the vacuous 1.0 (which would force
                        # the class into every set and inflate set size).
                        self.group_qhat_[(grp, k)] = self.qhat_[k]
                    else:
                        self.group_qhat_[(grp, k)] = self._class_quantile(
                            1.0 - probs_cal[mask, k])
        return self

    def _qhat_matrix(self, groups: np.ndarray | pd.Series | None, n: int) -> np.ndarray:
        """(n, 2) array of the quantile to apply to each row and class."""
        q = np.empty((n, 2), dtype="float64")
        if self.grouped_ and groups is not None:
            g = np.asarray(groups)
            for k in (0, 1):
                q[:, k] = np.array(
                    [self.group_qhat_.get((grp, k), self.qhat_.get(k, 1.0)) for grp in g])
        else:
            for k in (0, 1):
                q[:, k] = self.qhat_.get(k, 1.0)
        return q

    def predict_sets(self, probs_test: np.ndarray,
                     groups: np.ndarray | pd.Series | None = None) -> np.ndarray:
        """Boolean (n, 2) membership matrix; column k True ⇒ label k in the set.

        Pass the same ``groups`` used at fit time to apply group-conditional
        quantiles; omit it to use the pooled class-conditional quantiles.
        """
        probs_test = _as_2col(probs_test)
        scores = 1.0 - probs_test  # (n, 2)
        q = self._qhat_matrix(groups, scores.shape[0])
        return scores <= q

    def set_sizes(self, probs_test: np.ndarray,
                  groups: np.ndarray | pd.Series | None = None) -> np.ndarray:
        return self.predict_sets(probs_test, groups).sum(axis=1)


def _as_2col(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype="float64")
    if p.ndim == 1:
        return np.column_stack([1 - p, p])
    return p


def coverage_by_group(sets: np.ndarray, y_true: np.ndarray,
                      groups: pd.Series | None = None) -> pd.DataFrame:
    """Empirical coverage (true label contained in the set) overall and per group."""
    y_true = np.asarray(y_true, dtype="int")
    covered = sets[np.arange(len(y_true)), y_true]
    sizes = sets.sum(axis=1)
    rows = [{"group": "all", "coverage": float(covered.mean()),
             "mean_set_size": float(sizes.mean()), "n": int(len(y_true))}]
    if groups is not None:
        g = pd.Series(np.asarray(groups))
        for val, idx in g.groupby(g).groups.items():
            ii = np.asarray(idx)
            rows.append({"group": str(val), "coverage": float(covered[ii].mean()),
                         "mean_set_size": float(sizes[ii].mean()), "n": int(len(ii))})
    return pd.DataFrame(rows)
