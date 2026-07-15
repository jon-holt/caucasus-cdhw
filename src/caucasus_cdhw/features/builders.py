"""Gridded predictor builders (Section 6.1–6.2).

Each function returns one or more :class:`xarray.DataArray` predictors on the
analysis grid. All are strictly antecedent (use only data at or before the base
day). Anomalies are standardized against the fixed baseline calendar-day
climatology, which makes the SHAP attributions physically legible.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from caucasus_cdhw.config import Config
from caucasus_cdhw.targets import climatology
from caucasus_cdhw.targets.vpd import vapour_pressure_deficit

# Variables that receive a standardized calendar-day anomaly predictor.
ANOMALY_VARS = ["t2m_max", "t2m_mean", "swvl2", "vpd", "z500", "t850", "q850", "msl", "ssr"]
# Soil-moisture layers that receive a parametric percentile predictor.
PERCENTILE_VARS = ["swvl1", "swvl2", "swvl3"]


class Climatology:
    """Compact fixed-baseline calendar-day climatology (mean/std per day-of-year).

    Holds ``(366, lat, lon)`` arrays per variable — a few MB for a multi-decade
    record — and maps them onto any time chunk on demand. This is what lets the
    feature matrix be built one year at a time without ever materialising the
    full-length anomaly fields. The mapping depends only on day-of-year and the
    cell, so a chunk covering any subset of dates is handled correctly.
    """

    def __init__(self):
        self.mean: dict[str, np.ndarray] = {}
        self.std: dict[str, np.ndarray] = {}

    def add(self, name: str, mean_doy: np.ndarray, std_doy: np.ndarray) -> None:
        self.mean[name] = mean_doy
        self.std[name] = std_doy

    def _moments_on(self, da: xr.DataArray, name: str):
        doy = da["time"].dt.dayofyear.values.astype(int)
        mean_t = climatology.map_doy_to_time(self.mean[name], doy)
        std_t = climatology.map_doy_to_time(self.std[name], doy)
        return mean_t, std_t

    def anomaly(self, da: xr.DataArray, name: str) -> xr.DataArray:
        mean_t, std_t = self._moments_on(da, name)
        out = (da.values - mean_t) / (std_t + 1e-6)
        return xr.DataArray(out.astype("float32"), dims=da.dims, coords=da.coords,
                            name=f"{name}_anom")

    def percentile(self, da: xr.DataArray, name: str) -> xr.DataArray:
        from scipy.stats import norm

        mean_t, std_t = self._moments_on(da, name)
        z = (da.values - mean_t) / (std_t + 1e-6)
        return xr.DataArray((norm.cdf(z) * 100.0).astype("float32"), dims=da.dims,
                            coords=da.coords, name=f"{name}_pct")


def surface_features(ds: xr.Dataset) -> dict[str, xr.DataArray]:
    """Surface state at day t (Section 6.1)."""
    out: dict[str, xr.DataArray] = {}
    for v in ["t2m_mean", "t2m_max", "swvl1", "swvl2", "swvl3", "skt_max", "ssr"]:
        out[v] = ds[v]
    out["vpd"] = vapour_pressure_deficit(ds["t2m_max"], ds["d2m_mean"])
    out["bowen"] = (ds["sshf"] / (ds["slhf"] + 1e-6)).rename("bowen")
    out["slhf"] = ds["slhf"]
    out["sshf"] = ds["sshf"]
    out["wind10"] = np.sqrt(ds["u10"] ** 2 + ds["v10"] ** 2).rename("wind10")
    return out


def synoptic_features(ds: xr.Dataset) -> dict[str, xr.DataArray]:
    """Synoptic predictors at day t (Section 6.1)."""
    out: dict[str, xr.DataArray] = {}
    for v in ["z500", "t850", "q700", "q850", "u250", "u850", "v850", "msl", "viwve", "viwvn"]:
        out[v] = ds[v]
    # Vertically-integrated moisture-flux convergence (−divergence).
    conv = -(ds["viwve"].differentiate("lon") + ds["viwvn"].differentiate("lat"))
    out["moisture_flux_conv"] = conv.rename("moisture_flux_conv")
    return out


def anomaly_features(ds: xr.Dataset, cfg: Config, vpd: xr.DataArray | None = None,
                     clim: "Climatology | None" = None) -> dict[str, xr.DataArray]:
    """Standardized calendar-day anomalies for the key predictors (Section 6.2).

    If a :class:`Climatology` is supplied (the memory-bounded path), anomalies are
    mapped from its per-day-of-year arrays; otherwise they are computed inline from
    the dataset's own baseline window (the simple in-memory path).
    """
    baseline = (int(cfg.time.baseline_start), int(cfg.time.baseline_end))
    window = int(cfg.features.anomaly_window_days)
    out: dict[str, xr.DataArray] = {}
    for v in ANOMALY_VARS:
        src = vpd if v == "vpd" and vpd is not None else ds[v]
        if clim is not None:
            out[f"{v}_anom"] = clim.anomaly(src, v)
        else:
            out[f"{v}_anom"] = climatology.standardized_anomaly(src, baseline, window)
    for v in PERCENTILE_VARS:
        if clim is not None:
            out[f"{v}_pct"] = clim.percentile(ds[v], v)
        else:
            out[f"{v}_pct"] = climatology.climatological_percentile(ds[v], baseline, window)
    return out


def antecedent_features(ds: xr.Dataset, cfg: Config,
                        vpd: xr.DataArray | None = None) -> dict[str, xr.DataArray]:
    """Trailing means, soil-moisture tendency and an antecedent precipitation index
    (Section 6.1). All windows are right-aligned (look strictly backward)."""
    windows = list(cfg.features.antecedent_windows)
    out: dict[str, xr.DataArray] = {}
    series = {"tp": ds["tp"], "swvl2": ds["swvl2"], "t2m_max": ds["t2m_max"]}
    if vpd is not None:
        series["vpd"] = vpd
    for name, da in series.items():
        for w in windows:
            out[f"{name}_mean{w}"] = (
                da.rolling(time=w, min_periods=max(1, w // 2)).mean().rename(f"{name}_mean{w}")
            )
    # 30-day soil-moisture tendency (change relative to 30 days ago).
    out["swvl2_tend30"] = (ds["swvl2"] - ds["swvl2"].shift(time=30)).rename("swvl2_tend30")
    # Antecedent precipitation index: exponentially-weighted trailing precip.
    decay = 0.9
    n = 30
    weights = decay ** np.arange(n)
    constructed = ds["tp"].rolling(time=n, min_periods=1).construct("window")
    w_da = xr.DataArray(weights[::-1], dims="window")
    out["api"] = (constructed * w_da).sum("window").rename("api")
    return out


def static_features(ds: xr.Dataset) -> dict[str, xr.DataArray]:
    """Static/positional predictors (Section 6.1)."""
    lat_grid = xr.ones_like(ds["orography"]) * ds["lat"]
    lon_grid = xr.ones_like(ds["orography"]) * ds["lon"]
    return {
        "elevation": ds["orography"],
        "slope": ds["slope"],
        "lat": lat_grid.rename("lat_feat"),
        "lon": lon_grid.rename("lon_feat"),
        "distance_to_coast": ds["distance_to_coast"],
    }


def seasonality_features(ds: xr.Dataset, cfg: Config) -> dict[str, xr.DataArray]:
    """sin/cos day-of-year harmonics (Section 6.1)."""
    doy = ds["time"].dt.dayofyear
    out: dict[str, xr.DataArray] = {}
    for h in range(1, int(cfg.features.seasonality_harmonics) + 1):
        ang = 2 * np.pi * h * doy / 365.25
        out[f"sin_doy{h}"] = np.sin(ang).rename(f"sin_doy{h}")
        out[f"cos_doy{h}"] = np.cos(ang).rename(f"cos_doy{h}")
    return out


def precompute_climatology(ds: xr.Dataset, cfg: Config,
                           vpd: xr.DataArray | None = None) -> Climatology:
    """Precompute the fixed-baseline calendar-day climatology as a compact
    :class:`Climatology` (per-day-of-year mean/std, a few MB total).

    Holding this fixed across feature builds is what makes the leakage firewall test
    exact (anomalies depend only on past weather, not future) and is what enables
    memory-bounded per-year feature assembly. Variables are loaded one at a time, so
    peak memory is one variable's array, not the whole dataset."""
    baseline = (int(cfg.time.baseline_start), int(cfg.time.baseline_end))
    window = int(cfg.features.anomaly_window_days)
    clim = Climatology()
    for v in ANOMALY_VARS:
        src = vpd if v == "vpd" and vpd is not None else ds[v]
        clim.add(v, *climatology.moments_by_doy(src, baseline, window))
    for v in PERCENTILE_VARS:
        clim.add(v, *climatology.moments_by_doy(ds[v], baseline, window))
    return clim
