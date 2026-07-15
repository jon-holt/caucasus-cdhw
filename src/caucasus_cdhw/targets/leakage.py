"""Leakage firewall — encode Section 5.3 as executable checks.

Two complementary guards:

1. **Structural.** No predictor column may be derived from the event's own label,
   intensity, duration or compound/onset state. :func:`check_columns_not_target_derived`
   fails if any feature name contains a target-derived token.

2. **Empirical future-invariance.** Features at base day t must be invariant to any
   data in the forecast window (t, end]; labels must *not* be. With the calendar-day
   climatology held fixed at the baseline (Section 5.3), we perturb all weather after
   a cutoff and assert every feature value at base days ≤ cutoff is unchanged, while
   at least one label at those base days does change.

These are exercised by ``tests/test_leakage_firewall.py`` and notebook 04, so the
firewall is enforced by code, not discipline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xarray as xr

from caucasus_cdhw.config import Config
from caucasus_cdhw.utils.logging import get_logger

logger = get_logger(__name__)

# Tokens that would indicate a predictor derived from the event/target itself.
TARGET_DERIVED_TOKENS = (
    "label", "onset", "compound", "spell", "heatwave",
    "intensity", "duration", "_hot", "hot_day", "dry_day",
)


def check_columns_not_target_derived(feature_cols: list[str]) -> list[str]:
    """Return any feature columns whose names indicate target leakage (empty = clean)."""
    offenders = []
    for c in feature_cols:
        lc = c.lower()
        if any(tok in lc for tok in TARGET_DERIVED_TOKENS):
            offenders.append(c)
    return offenders


@dataclass
class FirewallReport:
    passed: bool
    n_features: int
    structural_offenders: list[str] = field(default_factory=list)
    max_feature_drift: float = 0.0
    n_labels_changed: int = 0
    n_base_days_checked: int = 0
    details: dict = field(default_factory=dict)

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"Leakage firewall: {status}\n"
            f"  features audited            : {self.n_features}\n"
            f"  target-derived offenders    : {self.structural_offenders or 'none'}\n"
            f"  max feature drift (≤cutoff) : {self.max_feature_drift:.3e} (must be ~0)\n"
            f"  labels changed by future    : {self.n_labels_changed} (must be > 0)\n"
            f"  base-day rows checked        : {self.n_base_days_checked}"
        )


def run_firewall_checks(cfg: Config, ds: xr.Dataset | None = None,
                        tol: float = 1e-5) -> FirewallReport:
    """Run the full leakage firewall and return a structured report."""
    from caucasus_cdhw.data.synthetic import generate_synthetic_dataset
    from caucasus_cdhw.features import builders
    from caucasus_cdhw.features.assemble import build_feature_table, feature_columns
    from caucasus_cdhw.targets.vpd import vapour_pressure_deficit

    if ds is None:
        from caucasus_cdhw.data import subregions

        ds = subregions.attach_subregions(generate_synthetic_dataset(cfg), cfg)
    ds = ds.load() if ds.chunks else ds

    # Fix the climatology at the baseline so anomalies depend only on past weather.
    vpd = vapour_pressure_deficit(ds["t2m_max"], ds["d2m_mean"])
    clim = builders.precompute_climatology(ds, cfg, vpd=vpd)

    f0 = build_feature_table(ds, cfg, clim=clim, with_labels=True)
    feat_cols = feature_columns(f0)

    # 1) Structural check.
    offenders = check_columns_not_target_derived(feat_cols)

    # 2) Empirical future-invariance check.
    times = pd.DatetimeIndex(ds["time"].values)
    baseline_end = int(cfg.time.baseline_end)
    # Cutoff at the last baseline day so perturbed (post-cutoff) weather is also
    # outside the baseline climatology window.
    post = np.asarray(times.year > baseline_end)
    if post.sum() < 5:  # fall back to a mid-record cutoff if record is short
        cutoff_idx = int(len(times) * 0.7)
    else:
        cutoff_idx = int(np.argmax(post))  # first post-baseline index
    cutoff_time = times[cutoff_idx]

    rng = np.random.default_rng(int(cfg.project.random_seed))
    ds_pert = ds.copy(deep=True)
    future = ds_pert["time"].values > np.datetime64(cutoff_time)
    for v in ds_pert.data_vars:
        da = ds_pert[v]
        if "time" in da.dims:
            arr = da.transpose("time", ...).values.astype("float64")
            noise = rng.normal(0, np.nanstd(arr) * 0.5 + 1e-6, size=arr.shape)
            arr[future] = arr[future] + noise[future]
            ds_pert[v] = (da.dims, arr.astype(da.dtype))

    f1 = build_feature_table(ds_pert, cfg, clim=clim, with_labels=True)

    # Compare feature values for base days <= cutoff on matching (cell_id, time).
    key = ["cell_id", "time"]
    a = f0[f0["time"] <= cutoff_time].set_index(key).sort_index()
    b = f1[f1["time"] <= cutoff_time].set_index(key).sort_index()
    common = a.index.intersection(b.index)
    a = a.loc[common]
    b = b.loc[common]
    drift = float(np.abs(a[feat_cols].to_numpy() - b[feat_cols].to_numpy()).max())

    # Labels SHOULD change for base days whose window reaches into the perturbed future.
    label_cols = [c for c in f0.columns if c.startswith("label_L")]
    changed = int((a[label_cols].to_numpy() != b[label_cols].to_numpy()).sum())

    passed = (not offenders) and (drift <= tol) and (changed > 0)
    report = FirewallReport(
        passed=passed,
        n_features=len(feat_cols),
        structural_offenders=offenders,
        max_feature_drift=drift,
        n_labels_changed=changed,
        n_base_days_checked=len(common),
        details={"cutoff_time": str(cutoff_time), "tol": tol},
    )
    logger.info("\n%s", report.summary())
    return report
