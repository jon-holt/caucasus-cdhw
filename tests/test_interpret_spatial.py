"""Regression tests for the per-cell SHAP table."""

import numpy as np
import pandas as pd

from caucasus_cdhw.interpret.clustering import cluster_driver_regimes
from caucasus_cdhw.interpret.shap_spatial import per_cell_shap, shap_columns, spatial_shap_grid


def _toy():
    rng = np.random.default_rng(0)
    feats = ["swvl2_anom", "lat", "lon", "z500_anom"]
    n = 200
    meta = pd.DataFrame({"cell_id": np.arange(n) % 40,
                         "lat": 38.0 + 0.1 * (np.arange(n) % 40 // 8),
                         "lon": 40.0 + 0.1 * (np.arange(n) % 8)})
    sv = rng.normal(0, 0.01, size=(n, len(feats)))
    sv[:, 0] = rng.normal(0, 1.0, size=n)          # soil moisture dominates the attribution
    return sv, feats, meta


def test_positional_shap_not_overwritten_by_coordinates():
    sv, feats, meta = _toy()
    pc = per_cell_shap(sv, feats, meta)
    cols = shap_columns(pc, feats)
    assert cols == ["swvl2_anom", "lat__shap", "lon__shap", "z500_anom"]
    assert pc["lat"].between(38, 39).all() and pc["lon"].between(40, 41).all()
    assert pc["lat__shap"].abs().max() < 0.1 and pc["lon__shap"].abs().max() < 0.1
    regimes = cluster_driver_regimes(pc, feats, k=2, seed=0)
    assert (regimes["dominant_feature"] == "swvl2_anom").mean() > 0.9


def test_block_grid_is_regular():
    sv, feats, meta = _toy()
    pc = per_cell_shap(sv, feats, meta)
    g = spatial_shap_grid(pc, "swvl2_anom", block_deg=0.5)
    assert np.allclose(np.diff(g.lon.values), 0.5) and np.isfinite(g.values).any()
