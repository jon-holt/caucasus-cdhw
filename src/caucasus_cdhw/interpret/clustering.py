"""Driver-regime clustering of per-cell SHAP profiles (Section 12.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from caucasus_cdhw.interpret.shap_spatial import shap_columns


def cluster_driver_regimes(per_cell: pd.DataFrame, feature_names: list[str],
                           k: int = 4, seed: int = 0) -> pd.DataFrame:
    """Cluster cells by their mean-SHAP vectors to reveal driver regimes.

    Returns ``per_cell`` with an added ``regime`` label and ``dominant_feature``
    (the feature with the largest mean |SHAP| within each cell)."""
    cols = shap_columns(per_cell, feature_names)   # SHAP columns, never the coordinates
    X = per_cell[cols].to_numpy()
    Xs = StandardScaler().fit_transform(np.nan_to_num(X))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(Xs)
    out = per_cell.copy()
    out["regime"] = labels
    abs_vals = np.abs(X)
    out["dominant_feature"] = [feature_names[i] for i in abs_vals.argmax(axis=1)]
    return out
