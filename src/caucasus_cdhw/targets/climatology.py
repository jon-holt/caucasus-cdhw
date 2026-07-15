"""Calendar-day climatology: percentile thresholds and standardized anomalies.

All climatologies use a centered running window (default 15 days) and are computed
over the WMO baseline (default 1991–2020). Two products:

* **Empirical percentile thresholds** (e.g. T90, soil-moisture P20) — used to define
  the *target* components. Cheap: one masked percentile per calendar day.
* **Standardized anomalies** and a parametric percentile (``Φ`` of the z-score) —
  used as *features*. Fast and vectorised at any grid size.

Working on NumPy arrays keeps this tractable for both the small synthetic grid and
the full 0.1° ERA5-Land grid.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.stats import norm

_YEAR_LEN = 365.25


def _doy_year(da: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    doy = da["time"].dt.dayofyear.values.astype(int)
    year = da["time"].dt.year.values.astype(int)
    return doy, year


def _baseline_mask(year: np.ndarray, baseline: tuple[int, int]) -> np.ndarray:
    return (year >= baseline[0]) & (year <= baseline[1])


def _circular_doy_distance(doy: np.ndarray, k: int) -> np.ndarray:
    d = np.abs(doy - k)
    return np.minimum(d, 365 - d)


def _by_doy_reduce(values, doy, base, window, reducer):
    """Apply ``reducer(samples_for_doy_k)`` for every calendar day k=1..366.

    ``reducer`` takes an array shaped (n_samples, ...) and returns (...,)."""
    half = window // 2
    shape_tail = values.shape[1:]
    out = np.full((366, *shape_tail), np.nan, dtype="float64")
    for k in range(1, 367):
        mask = base & (_circular_doy_distance(doy, k) <= half)
        if mask.any():
            out[k - 1] = reducer(values[mask])
    return out


def _map_doy_to_time(by_doy: np.ndarray, doy: np.ndarray) -> np.ndarray:
    return by_doy[np.clip(doy, 1, 366) - 1]


def calendar_day_threshold(da: xr.DataArray, baseline: tuple[int, int], window: int,
                           q: float) -> xr.DataArray:
    """Empirical calendar-day ``q``-th percentile threshold, aligned to ``da``'s time."""
    doy, year = _doy_year(da)
    base = _baseline_mask(year, baseline)
    vals = da.values
    by_doy = _by_doy_reduce(vals, doy, base, window,
                            lambda s: np.nanpercentile(s, q, axis=0))
    out = _map_doy_to_time(by_doy, doy)
    return xr.DataArray(out.astype("float32"), dims=da.dims, coords=da.coords,
                        name=f"{da.name}_p{int(q)}")


def map_doy_to_time(by_doy: np.ndarray, doy: np.ndarray) -> np.ndarray:
    """Public alias: map a (366, ...) calendar-day array onto a timeline by day-of-year."""
    return _map_doy_to_time(by_doy, doy)


def moments_by_doy(da: xr.DataArray, baseline: tuple[int, int],
                   window: int) -> tuple[np.ndarray, np.ndarray]:
    """Calendar-day climatological mean and std as compact ``(366, lat, lon)`` arrays.

    Unlike :func:`calendar_day_moments`, this does **not** expand back to the full
    timeline, so the climatology of a multi-decade record is only a few MB — the key
    to memory-bounded, per-year feature assembly on the full 0.1° grid.
    """
    doy, year = _doy_year(da)
    base = _baseline_mask(year, baseline)
    vals = da.values
    mean = _by_doy_reduce(vals, doy, base, window, lambda s: np.nanmean(s, axis=0))
    std = _by_doy_reduce(vals, doy, base, window, lambda s: np.nanstd(s, axis=0))
    return mean.astype("float32"), std.astype("float32")


def calendar_day_moments(da: xr.DataArray, baseline: tuple[int, int],
                         window: int) -> tuple[xr.DataArray, xr.DataArray]:
    """Calendar-day climatological mean and standard deviation aligned to time."""
    doy, year = _doy_year(da)
    base = _baseline_mask(year, baseline)
    vals = da.values
    mean_by_doy = _by_doy_reduce(vals, doy, base, window, lambda s: np.nanmean(s, axis=0))
    std_by_doy = _by_doy_reduce(vals, doy, base, window, lambda s: np.nanstd(s, axis=0))
    mean_t = _map_doy_to_time(mean_by_doy, doy)
    std_t = _map_doy_to_time(std_by_doy, doy)
    mean_da = xr.DataArray(mean_t.astype("float32"), dims=da.dims, coords=da.coords)
    std_da = xr.DataArray(std_t.astype("float32"), dims=da.dims, coords=da.coords)
    return mean_da, std_da


def standardized_anomaly(da: xr.DataArray, baseline: tuple[int, int],
                         window: int) -> xr.DataArray:
    """(value − calendar-day mean) / calendar-day std."""
    mean_da, std_da = calendar_day_moments(da, baseline, window)
    out = (da - mean_da) / (std_da + 1e-6)
    out.name = f"{da.name}_anom"
    return out


def climatological_percentile(da: xr.DataArray, baseline: tuple[int, int],
                              window: int) -> xr.DataArray:
    """Parametric calendar-day percentile (0–100) via ``Φ`` of the standardized
    anomaly. Monotonic in the value within each cell; used as a feature."""
    z = standardized_anomaly(da, baseline, window)
    pct = xr.apply_ufunc(lambda a: norm.cdf(a) * 100.0, z)
    pct.name = f"{da.name}_pct"
    return pct
