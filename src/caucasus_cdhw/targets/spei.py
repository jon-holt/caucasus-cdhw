"""SPEI-30: standardized precipitation–evapotranspiration index (Section 5.1).

Daily 30-day-accumulation SPEI from the climatic water balance ``D = P − PET``
(ERA5-Land ``total_precipitation`` − ``potential_evaporation``), standardized per
calendar-day window over the baseline.

Two standardization methods:

* ``gaussian`` (default) — standardize the accumulated water balance by its
  calendar-day climatological mean and std. Fully vectorised, robust at any grid
  size; SPEI is by construction an approximately standard-normal index, so a
  Gaussian standardization of the (near-symmetric) accumulated balance is an
  accepted, fast variant.
* ``loglogistic`` — the classical SPEI three-parameter log-logistic fit per cell
  (via ``scipy.stats.fisk``), provided for fidelity; slower, used in sensitivity
  checks. Falls back to ``gaussian`` if a fit fails.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.stats import fisk, norm

from caucasus_cdhw.targets import climatology


def water_balance(precip: xr.DataArray, pet: xr.DataArray) -> xr.DataArray:
    """Climatic water balance D = P − PET (same units as inputs)."""
    d = precip - pet
    d.name = "water_balance"
    return d


def accumulate(da: xr.DataArray, days: int) -> xr.DataArray:
    """Trailing ``days``-day accumulation (rolling sum, right-aligned)."""
    acc = da.rolling(time=days, min_periods=max(1, days // 2)).sum()
    acc.name = f"{da.name}_acc{days}"
    return acc


def spei(precip: xr.DataArray, pet: xr.DataArray, baseline: tuple[int, int],
         window: int = 15, accumulation: int = 30, method: str = "gaussian") -> xr.DataArray:
    """Compute daily SPEI-``accumulation`` from precipitation and PET."""
    d = water_balance(precip, pet)
    acc = accumulate(d, accumulation)

    if method == "gaussian":
        out = climatology.standardized_anomaly(acc, baseline, window)
    elif method == "loglogistic":
        out = _spei_loglogistic(acc, baseline, window)
    else:  # pragma: no cover
        raise ValueError(f"Unknown SPEI method: {method!r}")

    out = out.clip(-3.5, 3.5)
    out.name = f"spei{accumulation}"
    out.attrs.update(long_name=f"SPEI-{accumulation}", method=method)
    return out


def _spei_loglogistic(acc: xr.DataArray, baseline: tuple[int, int],
                      window: int) -> xr.DataArray:  # pragma: no cover - slow path
    doy = acc["time"].dt.dayofyear.values.astype(int)
    year = acc["time"].dt.year.values.astype(int)
    base = (year >= baseline[0]) & (year <= baseline[1])
    vals = acc.values
    out = np.full_like(vals, np.nan, dtype="float64")
    half = window // 2
    Y, X = vals.shape[1], vals.shape[2]
    for k in range(1, 367):
        dd = np.abs(doy - k)
        dd = np.minimum(dd, 365 - dd)
        sample_mask = base & (dd <= half)
        day_mask = doy == k
        if not sample_mask.any() or not day_mask.any():
            continue
        samples = vals[sample_mask]      # (n, Y, X)
        target = vals[day_mask]          # (m, Y, X)
        for j in range(Y):
            for i in range(X):
                s = samples[:, j, i]
                s = s[np.isfinite(s)]
                if s.size < 20:
                    continue
                try:
                    c, loc, scale = fisk.fit(s)
                    cdf = fisk.cdf(target[:, j, i], c, loc=loc, scale=scale)
                    cdf = np.clip(cdf, 1e-4, 1 - 1e-4)
                    out[day_mask, j, i] = norm.ppf(cdf)
                except Exception:
                    mu, sd = np.nanmean(s), np.nanstd(s) + 1e-6
                    out[day_mask, j, i] = (target[:, j, i] - mu) / sd
    return xr.DataArray(out.astype("float32"), dims=acc.dims, coords=acc.coords)
