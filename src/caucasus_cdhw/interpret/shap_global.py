"""Global SHAP importance (Section 12.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def global_importance(shap_values: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    """Mean |SHAP| ranking with mean signed SHAP, sorted descending."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_signed = shap_values.mean(axis=0)
    df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
        "mean_signed_shap": mean_signed,
    })
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
