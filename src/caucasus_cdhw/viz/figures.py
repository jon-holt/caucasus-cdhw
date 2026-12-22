"""High-level builders for recurring manuscript figures.

These return a Matplotlib ``Figure`` so the caller decides where to save (via
:func:`caucasus_cdhw.viz.style.save_figure`). Figure-specific one-offs (region
map, target schematic, SHAP beeswarm) are composed in the notebooks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from caucasus_cdhw.viz.style import SCHEME_COLORS, SCHEME_LABELS


def skill_vs_scheme(boot_table: pd.DataFrame, model: str = "stack", metric: str = "bss"):
    """The leakage-audit centerpiece (Fig. 4): metric vs CV scheme vs lead, with
    bootstrap CIs, for one model."""
    import matplotlib.pyplot as plt

    df = boot_table[boot_table["model"] == model].copy()
    leads = sorted(df["lead"].unique())
    schemes = [s for s in ["random", "temporal", "spatial", "combined"]
               if s in df["scheme"].unique()]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    width = 0.8 / max(len(schemes), 1)
    x = np.arange(len(leads))
    for i, scheme in enumerate(schemes):
        sub = df[df["scheme"] == scheme].set_index("lead").reindex(leads)
        vals = sub[metric].to_numpy()
        lo = sub.get(f"{metric}_lo", pd.Series(vals, index=sub.index)).to_numpy()
        hi = sub.get(f"{metric}_hi", pd.Series(vals, index=sub.index)).to_numpy()
        err = np.vstack([vals - lo, hi - vals])
        ax.bar(x + i * width, vals, width=width, color=SCHEME_COLORS.get(scheme, None),
               label=SCHEME_LABELS.get(scheme, scheme), yerr=np.abs(err), capsize=3,
               edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="0.3", linewidth=0.8)
    ax.set_xticks(x + width * (len(schemes) - 1) / 2)
    ax.set_xticklabels([f"{L} d" for L in leads])
    ax.set_xlabel("Lead time")
    ax.set_ylabel("Brier skill score (BSS)" if metric == "bss" else metric.upper().replace("_", " "))
    ax.set_title("Brier skill score by cross-validation scheme (95% block-bootstrap CI)")
    # Legend below the axes so that it cannot cover the bars or their intervals.
    ax.legend(title="CV scheme", ncol=len(schemes), fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), frameon=False)
    fig.tight_layout()
    return fig


def persistence_vs_stack(boot_table: pd.DataFrame, stack_model: str = "stack",
                         metric: str = "bss"):
    """Head-to-head skill of the ensemble vs the persistence baseline (Fig. 4b).

    One panel per CV scheme; within each, the ``stack_model`` and ``persistence`` bars
    are drawn side by side at every lead with 95% block-bootstrap CIs, and the
    climatology reference sits at metric = 0. Makes explicit where the trivial
    persistence baseline is competitive with or better than the ensemble (the honest
    ceiling result for the longer, blocked-CV leads).
    """
    import matplotlib.pyplot as plt

    schemes = [s for s in ["random", "temporal", "spatial", "combined"]
               if s in boot_table["scheme"].unique()]
    leads = sorted(boot_table["lead"].unique())
    series = [(stack_model, "#1f77b4"), ("persistence", "#ff7f0e")]
    fig, axes = plt.subplots(1, len(schemes), figsize=(3.3 * len(schemes), 4.2),
                             sharey=True, squeeze=False)
    x = np.arange(len(leads))
    width = 0.8 / len(series)
    for k, (ax, scheme) in enumerate(zip(axes[0], schemes)):
        sc = boot_table[boot_table["scheme"] == scheme]
        for j, (mdl, color) in enumerate(series):
            sub = sc[sc["model"] == mdl].set_index("lead").reindex(leads)
            vals = sub[metric].to_numpy()
            lo = sub.get(f"{metric}_lo", pd.Series(vals, index=sub.index)).to_numpy()
            hi = sub.get(f"{metric}_hi", pd.Series(vals, index=sub.index)).to_numpy()
            err = np.abs(np.vstack([vals - lo, hi - vals]))
            label = "stacking ensemble" if mdl == stack_model else mdl
            ax.bar(x + j * width, vals, width=width, color=color, label=label,
                   yerr=err, capsize=2, edgecolor="white", linewidth=0.5)
        ax.axhline(0, color="0.3", linewidth=0.8)
        ax.set_xticks(x + width * (len(series) - 1) / 2)
        ax.set_xticklabels([f"{L} d" for L in leads])
        ax.set_title(f"({'abcdefgh'[k]}) Scheme {SCHEME_LABELS.get(scheme, scheme)}", fontsize=9)
        ax.set_xlabel("Lead time")
    axes[0][0].set_ylabel(metric.upper().replace("_", " "))
    axes[0][0].legend(fontsize=8, title="forecast (0 = climatology)")
    fig.tight_layout()
    return fig


def reliability_panel(pred_df: pd.DataFrame, model: str, lead: int, scheme: str = "spatial",
                      n_bins: int = 10, raw_col: str = "y_prob", cal_col: str = "y_prob_iso"):
    """Reliability diagram before vs after calibration (Fig. 5)."""
    import matplotlib.pyplot as plt

    from caucasus_cdhw.calibration.reliability import (
        expected_calibration_error,
        reliability_curve,
    )

    sub = pred_df[(pred_df["model"] == model) & (pred_df["lead"] == lead)
                  & (pred_df["scheme"] == scheme)]
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="perfect")
    for col, label, color in [(raw_col, "raw", "#d62728"), (cal_col, "isotonic", "#1f77b4")]:
        if col not in sub or sub[col].isna().all():
            continue
        y = sub["y_true"].to_numpy()
        p = sub[col].fillna(sub["y_prob"]).to_numpy()
        conf, acc, count, _ = reliability_curve(y, p, n_bins)
        m = count > 0
        ece = expected_calibration_error(y, p, n_bins)
        ax.plot(conf[m], acc[m], "o-", color=color, label=f"{label} (ECE={ece:.3f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(f"Reliability — {model}, {lead} d, {scheme}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    return fig


def pr_curves_by_stratum(pred_df: pd.DataFrame, model: str, lead: int, scheme: str,
                         stratum: str = "season", prob_col: str = "y_prob_iso"):
    """Precision–recall curves stratified by a metadata column (Fig. 6)."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    sub = pred_df[(pred_df["model"] == model) & (pred_df["lead"] == lead)
                  & (pred_df["scheme"] == scheme)]
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    for val, g in sub.groupby(stratum):
        y = g["y_true"].to_numpy()
        if len(np.unique(y)) < 2:
            continue
        p = g[prob_col].fillna(g["y_prob"]).to_numpy()
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=f"{val} (base={y.mean():.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision–recall by {stratum} — {model}, {lead} d, {scheme}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
