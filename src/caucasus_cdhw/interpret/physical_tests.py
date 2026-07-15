"""Physical-validation tests against the coupling literature (Section 12.5).

Three concrete tests plus the SHAP-as-leakage-diagnostic comparison:

1. **Seasonal coupling test** — the soil-moisture × temperature interaction SHAP
   should strengthen in the warm season (land-driven regime).
2. **Ridging test** — the 500 hPa geopotential-height anomaly SHAP should be
   positive and large for onset prediction (blocking-favoured heat build-up).
3. **Regime test** — spatial SHAP clusters should align with land-driven (lowland,
   soil-moisture-led) vs atmosphere-driven (elevated, synoptic-led) regimes.
4. **Leakage diagnostic** — the naive-CV model's importances shift toward
   positional/spurious features relative to the spatial-block model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def seasonal_coupling_test(interaction_values: np.ndarray, feature_names: list[str],
                           meta: pd.DataFrame, feat_a: str = "swvl2_pct",
                           feat_b: str = "t850") -> pd.DataFrame:
    """Mean |interaction| of (feat_a, feat_b) per season; expect JJA > DJF."""
    ia = feature_names.index(feat_a)
    ib = feature_names.index(feat_b)
    pair = np.abs(2.0 * interaction_values[:, ia, ib])
    df = pd.DataFrame({"season": meta["season"].to_numpy(), "interaction_strength": pair})
    out = df.groupby("season")["interaction_strength"].mean().reset_index()
    order = {"DJF": 0, "MAM": 1, "JJA": 2, "SON": 3}
    out["order"] = out["season"].map(order)
    out = out.sort_values("order").drop(columns="order").reset_index(drop=True)
    jja = out.loc[out["season"] == "JJA", "interaction_strength"]
    djf = out.loc[out["season"] == "DJF", "interaction_strength"]
    if len(jja) and len(djf):
        out.attrs["jja_minus_djf"] = float(jja.iloc[0] - djf.iloc[0])
        out.attrs["test_passed"] = bool(jja.iloc[0] > djf.iloc[0])
    return out


def ridging_test(shap_values: np.ndarray, X: np.ndarray, feature_names: list[str],
                 feature: str = "z500_anom") -> dict:
    """Correlation between the ridging feature value and its SHAP, and the mean SHAP
    in the high (ridge) vs low tercile. Expect positive ridge anomalies → positive
    SHAP (raise onset probability)."""
    fi = feature_names.index(feature)
    vals = X[:, fi]
    sv = shap_values[:, fi]
    corr = float(np.corrcoef(vals, sv)[0, 1]) if np.std(vals) > 0 else float("nan")
    hi = sv[vals >= np.quantile(vals, 2 / 3)].mean()
    lo = sv[vals <= np.quantile(vals, 1 / 3)].mean()
    return {
        "feature": feature,
        "corr_value_shap": corr,
        "mean_shap_high_tercile": float(hi),
        "mean_shap_low_tercile": float(lo),
        "test_passed": bool(corr > 0 and hi > lo),
    }


def regime_dominance_test(per_cell_with_regime: pd.DataFrame,
                          elevation: pd.Series | None = None) -> pd.DataFrame:
    """Per regime: the most frequent dominant feature and mean elevation, to check
    land-driven (lowland) vs atmosphere-driven (elevated) separation."""
    df = per_cell_with_regime.copy()
    agg = df.groupby("regime").agg(
        n=("dominant_feature", "size"),
        dominant_feature=("dominant_feature", lambda s: s.value_counts().index[0]),
    )
    if elevation is not None:
        df["_elev"] = elevation.to_numpy()
        agg["mean_elevation"] = df.groupby("regime")["_elev"].mean()
    return agg.reset_index()


def leakage_shap_comparison(importance_naive: pd.DataFrame, importance_spatial: pd.DataFrame,
                            positional_features: list[str]) -> dict:
    """Quantify how much |SHAP| mass a naive-CV model places on positional features
    relative to a spatially-blocked model (Section 12.4).

    For this diagnostic to be meaningful, **both** models must be trained with the
    *same* feature set — positional features (lat, lon, distance-to-coast, sub-region
    id) available to each. The comparison then measures a genuine behavioural
    difference: whether leave-region-out training leads the model to *rely less* on
    location proxies even though they remain available, because such proxies do not
    transfer to held-out regions. (Dropping the positional columns from the spatial
    model instead would force its share to zero by construction — a tautology, not a
    finding — so callers must not pass a positional-dropped model here.)
    """
    both = set(importance_naive["feature"]) & set(importance_spatial["feature"])
    pos_in_both = [f for f in positional_features if f in both]
    if not pos_in_both:
        raise ValueError(
            "leakage_shap_comparison requires both models to retain the positional "
            "features; none are present in importance_spatial. Train the spatial-block "
            "diagnostic model with positional features kept (matched to naive-CV)."
        )

    def positional_share(imp: pd.DataFrame) -> float:
        total = imp["mean_abs_shap"].sum()
        pos = imp.loc[imp["feature"].isin(positional_features), "mean_abs_shap"].sum()
        return float(pos / total) if total > 0 else float("nan")

    naive_share = positional_share(importance_naive)
    spatial_share = positional_share(importance_spatial)
    return {
        "naive_positional_share": naive_share,
        "spatial_positional_share": spatial_share,
        "shift": naive_share - spatial_share,
        "interpretation": (
            "With positional features available to both, the naive-CV model leans "
            "more heavily on location proxies than the spatially-blocked model, which "
            "shifts weight toward transferable physical predictors."
            if naive_share > spatial_share else
            "No positional-reliance inflation detected: the spatially-blocked model "
            "relies on location proxies as much as the naive-CV model."
        ),
    }
