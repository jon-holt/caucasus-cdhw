"""Ensemble-spread epistemic uncertainty (Section 10.2).

Disagreement across the stack's base learners is an epistemic-uncertainty proxy.
We compute per-prediction spread (std of base-learner probabilities) and map it
spatially to show where the model is confidently right versus uncertain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def base_columns(pred_df: pd.DataFrame) -> list[str]:
    return [c for c in pred_df.columns if c.startswith("base_")]


def ensemble_spread(pred_df: pd.DataFrame) -> pd.Series:
    """Std of base-learner probabilities per row (NaN where bases are absent)."""
    cols = base_columns(pred_df)
    if not cols:
        return pd.Series(np.nan, index=pred_df.index, name="spread")
    return pred_df[cols].std(axis=1, ddof=0).rename("spread")


def spread_by_cell(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Mean ensemble spread and mean predicted probability per grid cell."""
    df = pred_df.copy()
    df["spread"] = ensemble_spread(df)
    grp = df.groupby("cell_id").agg(
        spread=("spread", "mean"),
        prob=("y_prob", "mean"),
        lat=("lat", "first") if "lat" in df else ("y_prob", "size"),
        lon=("lon", "first") if "lon" in df else ("y_prob", "size"),
        n=("y_prob", "size"),
    )
    return grp.reset_index()
