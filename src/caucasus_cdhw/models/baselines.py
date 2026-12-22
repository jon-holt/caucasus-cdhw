"""Mandatory baselines (Section 8.1).

* :class:`ClimatologyBaseline` — per-(sub-region, calendar-window) base rate of
  onset within L days (the reference for the Brier Skill Score).
* :class:`PersistenceBaseline` — predicts from the current compound/hot/dry state,
  using the training-set conditional onset probability given that state.

Both expose ``fit(df, label_col)`` / ``predict_proba(df)`` operating on the tidy
feature table (they need metadata columns, not just the numeric feature matrix).
The penalized logistic regression and single-XGBoost baselines are ordinary core
learners (see :mod:`learners`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class ClimatologyBaseline:
    """Onset climatology: base rate by (sub-region, month). Used as the BSS
    reference forecast.

    A test row whose (sub-region, month) pair was never seen in training, which is
    every row of a held-out sub-region under spatial or combined blocking, gets
    the calendar-month rate pooled over all training rows (``fallback_by``), so
    the reference keeps the seasonal cycle instead of collapsing to a constant.
    Pooling is row-weighted: each training cell-day counts once. Only if the month
    itself is unseen does the forecast fall back to the overall training rate.

    Fit on natural-prevalence rows only (never on negative-subsampled rows).
    """

    def __init__(self, by: tuple[str, ...] = ("subregion", "month"),
                 fallback_by: str | None = "month"):
        self.by = list(by)
        self.fallback_by = fallback_by if (fallback_by in self.by and len(self.by) > 1) else None
        self.table_: pd.Series | None = None
        self.fallback_table_: pd.Series | None = None
        self.global_rate_: float = 0.0

    def fit(self, df: pd.DataFrame, label_col: str) -> "ClimatologyBaseline":
        self.global_rate_ = float(df[label_col].mean())
        self.table_ = df.groupby(self.by)[label_col].mean()
        if self.fallback_by is not None:
            self.fallback_table_ = df.groupby(self.fallback_by)[label_col].mean()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        keys = list(zip(*[df[b] for b in self.by])) if len(self.by) > 1 else df[self.by[0]]
        idx = pd.MultiIndex.from_tuples(keys) if len(self.by) > 1 else pd.Index(keys)
        probs = self.table_.reindex(idx).to_numpy(dtype=float)
        if self.fallback_table_ is not None:
            fallback = self.fallback_table_.reindex(pd.Index(df[self.fallback_by])).to_numpy(dtype=float)
            probs = np.where(np.isnan(probs), fallback, probs)
        probs = np.where(np.isnan(probs), self.global_rate_, probs)
        return np.clip(probs, 1e-6, 1 - 1e-6)


class PersistenceBaseline:
    """State-persistence: P(onset within L | current compound/hot/dry state),
    estimated on the training set."""

    STATE_COLS = ["compound_day", "hot_day", "dry_day"]

    def __init__(self):
        self.table_: pd.Series | None = None
        self.global_rate_: float = 0.0

    def fit(self, df: pd.DataFrame, label_col: str) -> "PersistenceBaseline":
        self.global_rate_ = float(df[label_col].mean())
        self.table_ = df.groupby(self.STATE_COLS)[label_col].mean()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays([df[c] for c in self.STATE_COLS])
        probs = self.table_.reindex(idx).to_numpy()
        probs = np.where(np.isnan(probs), self.global_rate_, probs)
        return np.clip(probs, 1e-6, 1 - 1e-6)
