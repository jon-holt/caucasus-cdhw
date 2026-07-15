"""Spatial SHAP interaction maps and dependence data (Section 12.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def interaction_per_cell(interaction_values: np.ndarray, feature_names: list[str],
                         meta: pd.DataFrame, feat_a: str, feat_b: str) -> pd.DataFrame:
    """Mean SHAP interaction value for the (feat_a, feat_b) pair per grid cell.

    The interaction value is symmetric; we take the off-diagonal element and double
    it (the full pairwise interaction effect)."""
    ia = feature_names.index(feat_a)
    ib = feature_names.index(feat_b)
    pair = 2.0 * interaction_values[:, ia, ib]
    df = pd.DataFrame({
        "cell_id": meta["cell_id"].to_numpy(),
        "lat": meta["lat"].to_numpy(),
        "lon": meta["lon"].to_numpy(),
        "interaction": pair,
    })
    return df.groupby(["cell_id", "lat", "lon"], as_index=False)["interaction"].mean()


def dependence_data(shap_values: np.ndarray, X: np.ndarray, feature_names: list[str],
                    feature: str, color_by: str) -> pd.DataFrame:
    """Data for a SHAP dependence plot: feature value, its SHAP, and a colour variable
    (exposes non-linear thresholds such as dry-soil-amplifies-heat coupling)."""
    fi = feature_names.index(feature)
    ci = feature_names.index(color_by)
    return pd.DataFrame({
        feature: X[:, fi],
        f"shap_{feature}": shap_values[:, fi],
        color_by: X[:, ci],
    })
