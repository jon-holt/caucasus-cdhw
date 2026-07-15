"""Spatial SHAP main-effect maps (Section 12.2).

Per grid cell, the mean local SHAP for each feature is computed by averaging the
SHAP contributions over all sampled days for that cell. The result can be rendered
onto the analysis grid for mapping.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


def per_cell_shap(shap_values: np.ndarray, feature_names: list[str],
                  meta: pd.DataFrame) -> pd.DataFrame:
    """Mean SHAP per (cell_id) for each feature.

    ``meta`` must align row-for-row with ``shap_values`` and contain ``cell_id``,
    ``lat`` and ``lon``.
    """
    sv = pd.DataFrame(shap_values, columns=feature_names)
    sv["cell_id"] = meta["cell_id"].to_numpy()
    sv["lat"] = meta["lat"].to_numpy()
    sv["lon"] = meta["lon"].to_numpy()
    agg = sv.groupby("cell_id").mean(numeric_only=True)
    return agg.reset_index()


def spatial_shap_grid(per_cell: pd.DataFrame, feature: str) -> xr.DataArray:
    """Rasterise a per-cell mean-SHAP column onto a (lat, lon) grid."""
    lats = np.sort(per_cell["lat"].unique())
    lons = np.sort(per_cell["lon"].unique())
    grid = np.full((len(lats), len(lons)), np.nan)
    lat_idx = {v: i for i, v in enumerate(lats)}
    lon_idx = {v: i for i, v in enumerate(lons)}
    for _, r in per_cell.iterrows():
        grid[lat_idx[r["lat"]], lon_idx[r["lon"]]] = r[feature]
    return xr.DataArray(grid, dims=("lat", "lon"),
                        coords={"lat": lats, "lon": lons}, name=f"shap_{feature}")
