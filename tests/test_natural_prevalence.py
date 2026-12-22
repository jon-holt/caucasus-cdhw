"""Baselines and calibrators must see natural-prevalence rows (prior-shift guard).

Negative subsampling lifts the onset rate of the learner's training rows to
1 / (1 + ratio). If the climatology reference or the calibration slice is taken
from those rows, the Brier skill score reference and every calibrated
probability sit at the subsampled rate instead of the rate of the record. These
tests fail if subsampling is ever moved back in front of either.
"""

from __future__ import annotations

import numpy as np
import pytest

from caucasus_cdhw.cv import splitters
from caucasus_cdhw.features.assemble import feature_columns
from caucasus_cdhw.models import baselines, train


@pytest.fixture(scope="module")
def lead(cfg):
    return int(cfg.project.primary_lead_time)


@pytest.fixture(scope="module")
def label_col(lead):
    return f"label_L{lead}"


def _subsampled_rate(cfg):
    return 1.0 / (1.0 + float(cfg.cv.negative_to_positive_ratio))


@pytest.mark.parametrize("scheme", ["random", "spatial"])
def test_climatology_is_fitted_on_natural_training_rows(cfg, small_features, lead,
                                                        label_col, scheme):
    df = small_features
    fold = splitters.get_splits(df, scheme, cfg, lead=lead)[0]
    natural = df.iloc[fold.train_idx]
    natural_rate = float(natural[label_col].mean())
    # The fixture must be able to tell the two rates apart, or the test is vacuous.
    assert abs(natural_rate - _subsampled_rate(cfg)) > 0.02

    preds = train.run_fold(df, fold, lead, label_col, feature_columns(df),
                           ["climatology", "persistence"], cfg)
    key = ["cell_id", "time"]
    test_df = df.iloc[fold.test_idx].set_index(key)

    for name, cls in (("climatology", baselines.ClimatologyBaseline),
                      ("persistence", baselines.PersistenceBaseline)):
        got = preds[preds["model"] == name].set_index(key)["y_prob"]
        rows = test_df.loc[got.index].reset_index()
        expected = cls().fit(natural, label_col).predict_proba(rows)
        np.testing.assert_allclose(got.to_numpy(), expected, rtol=0, atol=1e-12)

        subsampled = splitters.subsample_negatives(natural, label_col, cfg)
        wrong = cls().fit(subsampled, label_col).predict_proba(rows)
        assert not np.allclose(got.to_numpy(), wrong), \
            f"{name} matches a fit on negative-subsampled rows"


def test_spatial_climatology_uses_training_region_monthly_rate(cfg, small_features, lead,
                                                              label_col):
    # A held-out sub-region has no (sub-region, month) entry, so the climatology
    # uses the calendar-month onset rate pooled over the training regions, at
    # natural prevalence. It must not be a constant, and must not use test rows.
    df = small_features
    fold = splitters.get_splits(df, "spatial", cfg, lead=lead)[0]
    natural = df.iloc[fold.train_idx]
    held_out = set(df.iloc[fold.test_idx]["subregion"]) - set(natural["subregion"])
    assert held_out, "spatial fold should hold out at least one sub-region"

    preds = train.run_fold(df, fold, lead, label_col, feature_columns(df),
                           ["climatology"], cfg)
    key = ["cell_id", "time"]
    month = df.iloc[fold.test_idx].set_index(key)["month"]
    got = preds.set_index(key)["y_prob"]
    monthly = natural.groupby("month")[label_col].mean().clip(1e-6, 1 - 1e-6)
    expected = monthly.reindex(month.loc[got.index].to_numpy()).to_numpy()
    assert not np.isnan(expected).any()
    np.testing.assert_allclose(got.to_numpy(), expected, rtol=0, atol=1e-12)
    assert got.nunique() > 1, "reference collapsed to a constant"


def test_climatology_fallback_order():
    import pandas as pd

    tr = pd.DataFrame({"subregion": ["A", "A", "B", "B", "B", "B"],
                       "month": [1, 1, 1, 1, 2, 2],
                       "y": [1, 0, 0, 0, 1, 1]})
    bl = baselines.ClimatologyBaseline().fit(tr, "y")
    te = pd.DataFrame({"subregion": ["A", "C", "C", "C"], "month": [1, 1, 2, 3]})
    # seen pair; unseen region -> pooled month 1 (1/4), month 2 (1 -> clipped);
    # unseen month -> overall rate (3/6).
    np.testing.assert_allclose(bl.predict_proba(te), [0.5, 0.25, 1 - 1e-6, 0.5])


def test_calibration_slice_keeps_natural_prevalence(cfg, small_features, lead, label_col):
    df = small_features
    fold = splitters.get_splits(df, "spatial", cfg, lead=lead)[0]
    natural = df.iloc[fold.train_idx]
    natural_rate = float(natural[label_col].mean())
    core, calib = train.split_core_calibration(natural, label_col, cfg, seed=7)

    # Calibration slice: stratified draw at the natural rate.
    assert abs(float(calib[label_col].mean()) - natural_rate) < 1.0 / len(calib) + 1e-9
    assert abs(float(calib[label_col].mean()) - _subsampled_rate(cfg)) > 0.02

    # Core: negatives subsampled to the configured ratio and capped.
    n_pos = int(core[label_col].sum())
    n_neg = len(core) - n_pos
    ratio = float(cfg.cv.negative_to_positive_ratio)
    assert n_pos > 0
    assert n_neg <= n_pos * ratio + 1
    assert len(core) <= int(cfg.models.max_train_rows)

    # Disjoint, and every row comes from the training fold.
    key = ["cell_id", "time"]
    core_keys = set(map(tuple, core[key].to_numpy()))
    calib_keys = set(map(tuple, calib[key].to_numpy()))
    train_keys = set(map(tuple, natural[key].to_numpy()))
    assert core_keys.isdisjoint(calib_keys)
    assert core_keys <= train_keys and calib_keys <= train_keys


def test_calibrated_forecast_mean_tracks_natural_rate(cfg, small_features, lead, label_col):
    # End to end: a calibrator fitted at natural prevalence cannot push the mean
    # calibrated forecast up to the subsampled rate.
    pytest.importorskip("xgboost")
    df = small_features
    fold = splitters.get_splits(df, "random", cfg, lead=lead)[0]
    natural_rate = float(df.iloc[fold.train_idx][label_col].mean())
    preds = train.run_fold(df, fold, lead, label_col, feature_columns(df), ["xgboost"], cfg)
    if preds.empty:
        pytest.skip("xgboost fit unavailable in this environment")
    mean_iso = float(preds["y_prob_iso"].mean())
    assert abs(mean_iso - natural_rate) < abs(mean_iso - _subsampled_rate(cfg))
