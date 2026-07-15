"""Stratified reporting (Section 11): metrics per scheme × lead × model × stratum.

The Brier Skill Score for every model uses the **climatology baseline** forecast as
its reference, aligned row-for-row on (cell_id, time) within each scheme × lead.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from caucasus_cdhw.eval.metrics import compute_all_metrics


def common_evaluation_block(pred_df: pd.DataFrame,
                            reference_scheme: str = "combined") -> pd.DataFrame:
    """Restrict every CV scheme to a single, shared held-out population (Section 7.6).

    The four splitters hold out different rows, so each scheme is otherwise scored on
    a different set of (cell, day) test cases with a different event base rate — the
    forward-chaining temporal and combined spatiotemporal blocks fall in the most
    recent, warming-influenced years and therefore carry a markedly higher base rate
    than the random/spatial schemes evaluated over all years. Because BSS and PR-AUC
    both move with prevalence, comparing skill *across* schemes on those different
    populations conflates cross-validation rigour with a base-rate shift.

    The only population for which **all** schemes produce out-of-fold predictions is
    the year-block held out by the most conservative (spatiotemporal) scheme: every
    other splitter also tests on those years. Filtering all schemes to it puts the
    cross-scheme comparison at one fixed base rate, so the remaining skill gap
    reflects train-side leakage alone. Returns the filtered predictions unchanged in
    all other respects.
    """
    years = pred_df.loc[pred_df["scheme"] == reference_scheme, "year"].unique()
    if len(years) == 0:
        return pred_df.copy()
    return pred_df[pred_df["year"].isin(years)].copy()


def reference_probabilities(pred_df: pd.DataFrame, scheme: str, lead: int,
                            ref_model: str = "climatology") -> pd.Series:
    """Climatology reference probabilities indexed by (cell_id, time)."""
    sub = pred_df[(pred_df["scheme"] == scheme) & (pred_df["lead"] == lead)
                  & (pred_df["model"] == ref_model)]
    if sub.empty:
        return pd.Series(dtype="float64")
    return sub.set_index(["cell_id", "time"])["y_prob"]


def _probs(group: pd.DataFrame, prob_col: str) -> np.ndarray:
    if prob_col in group and group[prob_col].notna().any():
        return group[prob_col].fillna(group["y_prob"]).to_numpy()
    return group["y_prob"].to_numpy()


def stratified_metrics(pred_df: pd.DataFrame, prob_col: str = "y_prob_iso",
                       strata_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    """Compute the full metric bundle per scheme × lead × model (× optional strata).

    ``strata_cols`` may include any of ``season``, ``subregion``, ``elevation_band``.
    """
    rows: list[dict] = []
    for (scheme, lead), g in pred_df.groupby(["scheme", "lead"]):
        ref = reference_probabilities(pred_df, scheme, lead)
        for model, gm in g.groupby("model"):
            strata_iter = _iter_strata(gm, strata_cols)
            for strata_values, gs in strata_iter:
                if len(gs) < 5:
                    continue
                key = pd.MultiIndex.from_arrays([gs["cell_id"], gs["time"]])
                if len(ref):
                    yref = ref.reindex(key).to_numpy()
                    yref = np.where(np.isnan(yref), float(gs["y_true"].mean()), yref)
                else:
                    yref = np.full(len(gs), float(gs["y_true"].mean()))
                metrics = compute_all_metrics(gs["y_true"].to_numpy(),
                                              _probs(gs, prob_col), y_ref=yref)
                row = {"scheme": scheme, "lead": lead, "model": model}
                row.update(dict(zip(strata_cols, strata_values)))
                row.update(metrics)
                rows.append(row)
    return pd.DataFrame(rows)


def _iter_strata(group: pd.DataFrame, strata_cols: tuple[str, ...]):
    if not strata_cols:
        yield (), group
        return
    levels = [sorted(group[c].dropna().unique()) for c in strata_cols]
    for combo in itertools.product(*levels):
        mask = np.ones(len(group), dtype=bool)
        for c, v in zip(strata_cols, combo):
            mask &= (group[c] == v).to_numpy()
        sub = group[mask]
        if len(sub):
            yield combo, sub


def skill_by_scheme(pred_df: pd.DataFrame, prob_col: str = "y_prob_iso") -> pd.DataFrame:
    """The leakage-audit centerpiece: model × scheme × lead skill (BSS, PR-AUC, ECE)."""
    m = stratified_metrics(pred_df, prob_col=prob_col)
    cols = ["model", "scheme", "lead", "n", "base_rate", "pr_auc", "roc_auc",
            "bss", "brier", "ece", "mce", "cal_slope"]
    cols = [c for c in cols if c in m.columns]
    return m[cols].sort_values(["lead", "model", "scheme"]).reset_index(drop=True)


def skill_by_seed(pred_df: pd.DataFrame, prob_col: str = "y_prob_iso",
                  common_block: bool = True) -> pd.DataFrame:
    """Per-seed skill table for the multi-seed robustness check.

    Requires a ``seed`` column in ``pred_df`` (added by
    :func:`caucasus_cdhw.models.train.run_multi_seed_experiment`). Returns one row
    per (seed, model, scheme, lead) with the same skill columns as
    :func:`skill_by_scheme`. Feed into :func:`multi_seed_summary` to obtain
    mean ± seed-SD across seeds.

    By default each seed's predictions are restricted to the shared held-out
    population via :func:`common_evaluation_block` **before** scoring, exactly as
    the single-seed leakage table does (Section 3.4). This keeps the multi-seed
    summary on the same one-base-rate footing as Table 2; without it every scheme
    is scored on its own native holdout at a different base rate, so the per-seed
    BSS is not comparable to the headline table and the cross-scheme comparison is
    reconfounded by prevalence. Pass ``common_block=False`` to score each scheme on
    its native holdout instead.
    """
    if "seed" not in pred_df.columns:
        raise KeyError("pred_df has no 'seed' column — use run_multi_seed_experiment")
    frames = []
    for seed, g in pred_df.groupby("seed"):
        gg = common_evaluation_block(g) if common_block else g
        s = skill_by_scheme(gg, prob_col=prob_col)
        s.insert(0, "seed", seed)
        frames.append(s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def multi_seed_summary(pred_df: pd.DataFrame, prob_col: str = "y_prob_iso",
                       metrics: tuple[str, ...] = ("bss", "pr_auc", "brier"),
                       common_block: bool = True) -> pd.DataFrame:
    """Aggregate per-seed skill into mean ± seed-SD per (model, scheme, lead).

    The block-bootstrap CIs elsewhere in the pipeline quantify *sampling*
    uncertainty on a single fit; this helper quantifies **algorithmic
    (initialisation / stochastic-training) uncertainty across seeds** — the
    variance both peer reviewers flagged as unguarded. Returns a tidy frame
    with, for each metric ``M``, columns ``M_mean``, ``M_std``, ``M_min``,
    ``M_max`` plus ``n_seeds`` for auditability.

    Scoring is on the common evaluation block by default (``common_block=True``),
    matching the single-seed leakage table; see :func:`skill_by_seed`.
    """
    per_seed = skill_by_seed(pred_df, prob_col=prob_col, common_block=common_block)
    if per_seed.empty:
        return per_seed
    keep = [m for m in metrics if m in per_seed.columns]
    if not keep:
        return pd.DataFrame()
    agg = (per_seed.groupby(["model", "scheme", "lead"])[keep]
           .agg(["mean", "std", "min", "max"]))
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    counts = (per_seed.groupby(["model", "scheme", "lead"])["seed"]
              .nunique().rename("n_seeds"))
    out = agg.join(counts).reset_index()
    return out.sort_values(["lead", "scheme", "model"]).reset_index(drop=True)
