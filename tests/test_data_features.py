"""Tests for synthetic data generation, sub-regions and feature assembly."""

from __future__ import annotations

import numpy as np

from caucasus_cdhw.data import subregions
from caucasus_cdhw.features import assemble


def test_synthetic_has_all_variables(cfg, small_dataset):
    expected = (
        [v["name"] for v in cfg.variables.era5_land]
        + [v["name"] for v in cfg.variables.era5_pressure]
        + [v["name"] for v in cfg.variables.era5_single]
    )
    for v in expected:
        assert v in small_dataset, f"missing variable {v}"


def test_all_subregions_populated(cfg, small_dataset):
    counts = {n: int((small_dataset["subregion_id"] == i).sum())
              for i, n in enumerate(cfg.subregions.names)}
    assert all(c > 0 for c in counts.values()), counts


def test_land_mask_excludes_water(cfg, small_dataset):
    mask = subregions.land_mask(small_dataset, cfg)
    water = small_dataset["water_fraction"]
    # No land cell may exceed the water-fraction cap.
    assert bool((water.where(mask).max() <= cfg.domain.land_water_fraction_max).item())


def test_feature_table_complete(cfg, small_features):
    feat_cols = assemble.feature_columns(small_features)
    assert len(feat_cols) > 30
    assert not small_features[feat_cols].isna().any().any()  # no NaNs after window drop
    for L in cfg.project.lead_times:
        assert f"label_L{L}" in small_features


def test_coupling_signal_present(cfg, small_dataset):
    """Sanity-check the injected coupling: in warm-season lowlands, soil-moisture
    anomaly and Tmax anomaly should be negatively correlated."""
    ds = small_dataset
    warm = ds["time"].dt.month.isin([6, 7, 8])
    low = ds["orography"] < 600
    sm = ds["swvl2"].where(low).sel(time=warm).mean("time")
    tmax = ds["t2m_max"].where(low).sel(time=warm).mean("time")
    # Spatial association across lowland cells (drier → hotter).
    s = sm.values.ravel()
    t = tmax.values.ravel()
    m = np.isfinite(s) & np.isfinite(t)
    assert np.corrcoef(s[m], t[m])[0, 1] < 0
