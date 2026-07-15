"""Tests for metrics, calibration and conformal coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from caucasus_cdhw.calibration.calibrators import fit_calibrator
from caucasus_cdhw.calibration.reliability import expected_calibration_error
from caucasus_cdhw.eval.metrics import brier_skill_score, pr_auc
from caucasus_cdhw.eval.reporting import common_evaluation_block
from caucasus_cdhw.uq.conformal import MondrianConformal, coverage_by_group


def _toy_predictions(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    # Skilful but miscalibrated scores.
    score = np.clip(0.5 * y + rng.normal(0, 0.3, n) + 0.2, 0, 1)
    return y, score


def _toy_scheme_predictions():
    """Predictions where the recent years carry a higher base rate than the early
    years (as under a warming trend), so the schemes span different populations."""
    rng = np.random.default_rng(0)
    frames = []
    years = np.arange(2000, 2010)
    recent = set(years[-3:].tolist())  # combined only tests the recent block
    for scheme in ["random", "temporal", "spatial", "combined"]:
        scheme_years = recent if scheme == "combined" else years
        for yr in scheme_years:
            base = 0.20 if yr in recent else 0.05  # base-rate shift by period
            y = (rng.random(500) < base).astype(int)
            frames.append(pd.DataFrame({
                "scheme": scheme, "lead": 14, "model": "stack", "year": yr,
                "cell_id": np.arange(500), "time": yr * 1000 + np.arange(500),
                "y_true": y, "y_prob": np.clip(base + rng.normal(0, 0.1, 500), 0, 1),
            }))
    return pd.concat(frames, ignore_index=True)


def test_common_block_equalizes_base_rate_across_schemes():
    preds = _toy_scheme_predictions()
    # Before: random (all years) has a much lower base rate than combined (recent).
    raw = preds.groupby("scheme").y_true.mean()
    assert raw["random"] < raw["combined"] - 0.05
    # After restricting to the common (recent) block, base rates match.
    common = common_evaluation_block(preds)
    assert set(common.year.unique()) == set(preds[preds.scheme == "combined"].year.unique())
    eq = common.groupby("scheme").y_true.mean()
    assert eq.max() - eq.min() < 0.03  # all schemes now at one prevalence


def test_common_block_noop_without_reference_scheme():
    preds = _toy_scheme_predictions()
    preds = preds[preds.scheme != "combined"]
    # No combined scheme -> nothing to anchor on -> unchanged.
    assert len(common_evaluation_block(preds)) == len(preds)


def test_brier_skill_score_sign():
    y, p = _toy_predictions()
    ref = np.full_like(p, y.mean())
    assert brier_skill_score(y, p, ref) > 0  # skilful beats climatology


def test_pr_auc_above_base_rate():
    y, p = _toy_predictions()
    assert pr_auc(y, p) > y.mean()


def test_isotonic_improves_calibration():
    y, p = _toy_predictions()
    cal = fit_calibrator(p, y, "isotonic")
    p_cal = cal.transform(p)
    assert expected_calibration_error(y, p_cal) <= expected_calibration_error(y, p) + 1e-6


def test_conformal_coverage_near_target():
    y, p = _toy_predictions(n=6000)
    probs = np.column_stack([1 - p, p])
    n = len(y)
    cal_idx, test_idx = np.arange(n // 2), np.arange(n // 2, n)
    mc = MondrianConformal(alpha=0.10).fit(probs[cal_idx], y[cal_idx])
    sets = mc.predict_sets(probs[test_idx])
    cov = coverage_by_group(sets, y[test_idx])
    overall = cov.loc[cov["group"] == "all", "coverage"].iloc[0]
    assert overall >= 0.80  # close to the 90% target despite finite sample


def test_conformal_group_conditional_lifts_worst_group():
    """Season-conditional (grouped) Mondrian calibration should not leave any group
    materially worse-covered than the pooled calibration — the fix for the JJA
    summer under-coverage. We build groups with different score distributions and
    check the worst-group coverage improves under grouped calibration."""
    rng = np.random.default_rng(3)
    n = 12000
    groups = rng.integers(0, 4, n)  # 4 "seasons"
    y = (rng.random(n) < 0.2).astype(int)
    # Group 3 has a systematically over-confident, offset score distribution, so a
    # pooled quantile under-covers it.
    offset = np.where(groups == 3, 0.28, 0.0)
    p = np.clip(0.5 * y + rng.normal(0, 0.3, n) + 0.2 - offset, 0, 1)
    probs = np.column_stack([1 - p, p])
    cal_idx, test_idx = np.arange(n // 2), np.arange(n // 2, n)

    def worst(grouped: bool) -> float:
        mc = MondrianConformal(alpha=0.10)
        if grouped:
            mc.fit(probs[cal_idx], y[cal_idx], groups=groups[cal_idx])
            sets = mc.predict_sets(probs[test_idx], groups=groups[test_idx])
        else:
            mc.fit(probs[cal_idx], y[cal_idx])
            sets = mc.predict_sets(probs[test_idx])
        cov = coverage_by_group(sets, y[test_idx], groups[test_idx])
        return cov.loc[cov["group"] != "all", "coverage"].min()

    grouped_worst = worst(grouped=True)
    pooled_worst = worst(grouped=False)
    # Grouped calibration lifts the worst-covered group and gets it near nominal.
    assert grouped_worst >= pooled_worst
    assert grouped_worst >= 0.85
