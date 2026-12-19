"""Spatial SHAP main-effect maps (Section 12.2).

Per grid cell, the mean local SHAP for each feature is computed by averaging the
SHAP contributions over all sampled days for that cell. The result can be rendered
onto the analysis grid for mapping.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


_META_COLS = ("cell_id", "lat", "lon")


def shap_columns(per_cell: pd.DataFrame, feature_names: list[str]) -> list[str]:
    """Column names in a :func:`per_cell_shap` table that hold the SHAP values of
    ``feature_names``. A feature whose name collides with a metadata column (the
    positional predictors ``lat`` / ``lon``) is stored as ``<name>__shap``."""
    return [f"{c}__shap" if f"{c}__shap" in per_cell.columns else c for c in feature_names]


def per_cell_shap(shap_values: np.ndarray, feature_names: list[str],
                  meta: pd.DataFrame) -> pd.DataFrame:
    """Mean SHAP per (cell_id) for each feature.

    ``meta`` must align row-for-row with ``shap_values`` and contain ``cell_id``,
    ``lat`` and ``lon``. The returned ``lat`` / ``lon`` columns are the cell
    coordinates. When ``lat`` / ``lon`` are themselves model features, their SHAP
    values are returned as ``lat__shap`` / ``lon__shap`` so that the coordinates do
    not overwrite the attributions (use :func:`shap_columns` to resolve the names).
    """
    sv = pd.DataFrame(shap_values, columns=feature_names)
    sv = sv.rename(columns={c: f"{c}__shap" for c in _META_COLS if c in sv.columns})
    sv["cell_id"] = meta["cell_id"].to_numpy()
    sv["lat"] = meta["lat"].to_numpy()
    sv["lon"] = meta["lon"].to_numpy()
    agg = sv.groupby("cell_id").mean(numeric_only=True)
    return agg.reset_index()


def spatial_shap_grid(per_cell: pd.DataFrame, feature: str,
                      block_deg: float | None = None, agg: str = "mean") -> xr.DataArray:
    """Rasterise a per-cell mean-SHAP column onto a regular (lat, lon) grid.

    The grid is regular at the native cell spacing and spans the sampled extent, so
    unsampled rows/columns stay NaN instead of being stretched by the plotting
    routine. With ``block_deg`` set, the per-cell values are first aggregated
    (``agg`` = ``"mean"`` or ``"sum"``) onto square blocks of that size in degrees;
    this is a display aid for sparse SHAP samples, where a native-resolution raster
    is a speckle of isolated cells.
    """
    lat = per_cell["lat"].to_numpy(dtype="float64")
    lon = per_cell["lon"].to_numpy(dtype="float64")
    val = per_cell[feature].to_numpy(dtype="float64")
    if block_deg is None:
        def _step(v):
            d = np.diff(np.unique(np.round(v, 4)))
            return float(d.min()) if d.size else 1.0
        dlat, dlon = _step(lat), _step(lon)
        lat0, lon0 = lat.min(), lon.min()
    else:
        dlat = dlon = float(block_deg)
        lat0 = np.floor(lat.min() / dlat) * dlat
        lon0 = np.floor(lon.min() / dlon) * dlon
    if block_deg is None:
        ilat = np.rint((lat - lat0) / dlat).astype(int)
        ilon = np.rint((lon - lon0) / dlon).astype(int)
        lats = lat0 + dlat * np.arange(ilat.max() + 1)
        lons = lon0 + dlon * np.arange(ilon.max() + 1)
    else:
        ilat = np.floor((lat - lat0) / dlat + 1e-9).astype(int)
        ilon = np.floor((lon - lon0) / dlon + 1e-9).astype(int)
        lats = lat0 + dlat * (np.arange(ilat.max() + 1) + 0.5)
        lons = lon0 + dlon * (np.arange(ilon.max() + 1) + 0.5)
    total = np.zeros((len(lats), len(lons)))
    count = np.zeros((len(lats), len(lons)))
    ok = np.isfinite(val)
    np.add.at(total, (ilat[ok], ilon[ok]), val[ok])
    np.add.at(count, (ilat[ok], ilon[ok]), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = np.where(count > 0, total / count if agg == "mean" else total, np.nan)
    return xr.DataArray(grid, dims=("lat", "lon"),
                        coords={"lat": lats, "lon": lons}, name=f"shap_{feature}")
