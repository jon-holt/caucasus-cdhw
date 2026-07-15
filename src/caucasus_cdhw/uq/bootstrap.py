"""Block-bootstrap confidence intervals (Section 10.3).

Skill metrics are resampled by **block** — (sub-region, year) blocks by default —
to respect spatial and temporal autocorrelation, so the CV-scheme skill gap (RQ2)
can be shown to be significant rather than noise. Every headline skill number is
reported with a 95% CI.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from caucasus_cdhw.eval.metrics import brier_skill_score, pr_auc


def _make_blocks(df: pd.DataFrame, block: str) -> list[np.ndarray]:
    if block == "subregion_year":
        keys = list(zip(df["subregion"], df["year"]))
    elif block in df.columns:
        keys = list(df[block])
    else:
        keys = list(df["year"])
    s = pd.Series(keys, index=df.index)
    return [np.asarray(idx) for _, idx in s.groupby(s).groups.items()]


def block_bootstrap_ci(df: pd.DataFrame, metric_fn: Callable[[pd.DataFrame], float],
                       block: str = "subregion_year", n: int = 500,
                       alpha: float = 0.05, seed: int = 0) -> dict:
    """Bootstrap a metric by resampling blocks with replacement.

    ``metric_fn`` receives a resampled DataFrame and returns a scalar. Returns
    ``{point, lo, hi, se}``.
    """
    rng = np.random.default_rng(seed)
    blocks = _make_blocks(df, block)
    if not blocks:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "se": float("nan")}
    point = metric_fn(df)
    stats = []
    n_blocks = len(blocks)
    for _ in range(n):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[c] for c in chosen])
        sample = df.loc[idx]
        try:
            stats.append(metric_fn(sample))
        except Exception:
            continue
    stats = np.asarray([s for s in stats if np.isfinite(s)])
    if stats.size == 0:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "se": float("nan")}
    lo = float(np.quantile(stats, alpha / 2))
    hi = float(np.quantile(stats, 1 - alpha / 2))
    return {"point": float(point), "lo": lo, "hi": hi, "se": float(stats.std(ddof=1))}


def _bss_metric(prob_col: str, ref_col: str):
    def fn(df: pd.DataFrame) -> float:
        return brier_skill_score(df["y_true"], df[prob_col], df[ref_col])
    return fn


def _prauc_metric(prob_col: str):
    def fn(df: pd.DataFrame) -> float:
        return pr_auc(df["y_true"], df[prob_col])
    return fn


def bootstrap_metric_table(pred_df: pd.DataFrame, ref_probs: pd.Series,
                           prob_col: str = "y_prob_iso", metrics=("bss", "pr_auc"),
                           block: str = "subregion_year", n: int = 500,
                           seed: int = 0) -> pd.DataFrame:
    """Bootstrap CIs of the chosen metrics per scheme × lead × model.

    ``ref_probs`` is a (cell_id, time)-indexed climatology reference series; it is
    merged in as ``y_ref`` for the BSS computation.
    """
    rows = []
    for (scheme, lead, model), g in pred_df.groupby(["scheme", "lead", "model"]):
        g = g.copy()
        key = pd.MultiIndex.from_arrays([g["cell_id"], g["time"]])
        yref = ref_probs.reindex(key).to_numpy()
        g["y_ref"] = np.where(np.isnan(yref), float(g["y_true"].mean()), yref)
        if prob_col not in g or g[prob_col].isna().all():
            g[prob_col] = g["y_prob"]
        else:
            g[prob_col] = g[prob_col].fillna(g["y_prob"])
        rec = {"scheme": scheme, "lead": lead, "model": model}
        if "bss" in metrics:
            ci = block_bootstrap_ci(g, _bss_metric(prob_col, "y_ref"), block, n, seed=seed)
            rec.update({"bss": ci["point"], "bss_lo": ci["lo"], "bss_hi": ci["hi"]})
        if "pr_auc" in metrics:
            ci = block_bootstrap_ci(g, _prauc_metric(prob_col), block, n, seed=seed)
            rec.update({"pr_auc": ci["point"], "pr_auc_lo": ci["lo"], "pr_auc_hi": ci["hi"]})
        rows.append(rec)
    return pd.DataFrame(rows)
