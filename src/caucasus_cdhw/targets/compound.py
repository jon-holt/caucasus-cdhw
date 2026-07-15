"""Compound dry–hot day logic (Section 5.1).

Heat component: a day is *hot* if Tmax exceeds the calendar-day T90; a *heatwave
day* additionally requires membership in a run of ≥3 consecutive hot days. Dry
component: soil-moisture percentile below the 20th (primary) or SPEI-30 below
−0.8 (cross-check). A *compound day* is hot (with the heatwave run condition) AND
dry on the same day — the daily-scale compound identification of Shan et al. (2024).
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from caucasus_cdhw.config import Config
from caucasus_cdhw.targets import climatology


def maximal_run_membership(b: np.ndarray, min_len: int) -> np.ndarray:
    """For boolean array ``b`` with time on axis 0, return a boolean array that is
    True where the element belongs to a maximal run of consecutive True values of
    length ≥ ``min_len``. Vectorised across all trailing (cell) axes."""
    b = np.asarray(b, dtype=bool)
    T = b.shape[0]
    # Forward: length of the consecutive-True run ending at each position.
    length = np.zeros(b.shape, dtype=np.int32)
    if T:
        length[0] = b[0]
        for t in range(1, T):
            length[t] = (length[t - 1] + 1) * b[t]
    # Backward: propagate the run's end-length to every member of the run.
    run_len = length.copy()
    for t in range(T - 2, -1, -1):
        cont = b[t] & b[t + 1]
        run_len[t] = np.where(cont, run_len[t + 1], run_len[t])
    return run_len >= min_len


def hot_days(tmax: xr.DataArray, cfg: Config) -> tuple[xr.DataArray, xr.DataArray]:
    """Return (hot_day, t90_threshold). Hot if Tmax > calendar-day T90."""
    baseline = (int(cfg.time.baseline_start), int(cfg.time.baseline_end))
    t90 = climatology.calendar_day_threshold(
        tmax, baseline, int(cfg.target.heat_window_days), float(cfg.target.heat_percentile)
    )
    hot = tmax > t90
    hot.name = "hot_day"
    return hot, t90


def heatwave_days(hot: xr.DataArray, cfg: Config) -> xr.DataArray:
    """Hot days that belong to a run of ≥ ``spell_min_length`` consecutive hot days."""
    member = maximal_run_membership(hot.values, int(cfg.target.spell_min_length))
    out = xr.DataArray(member, dims=hot.dims, coords=hot.coords, name="heatwave_day")
    return out


def dry_days_soil(swvl2: xr.DataArray, cfg: Config) -> tuple[xr.DataArray, xr.DataArray]:
    """Return (dry_day, p20_threshold) from the soil-moisture percentile (primary)."""
    baseline = (int(cfg.time.baseline_start), int(cfg.time.baseline_end))
    p20 = climatology.calendar_day_threshold(
        swvl2, baseline, int(cfg.target.heat_window_days),
        float(cfg.target.soil_moisture_percentile),
    )
    dry = swvl2 < p20
    dry.name = "dry_day"
    return dry, p20


def dry_days_spei(spei30: xr.DataArray, cfg: Config) -> xr.DataArray:
    """Dry day from SPEI-30 < threshold (cross-check operationalization)."""
    dry = spei30 < float(cfg.target.spei_threshold)
    dry.name = "dry_day_spei"
    return dry


def compound_days(hot: xr.DataArray, dry: xr.DataArray, cfg: Config) -> xr.DataArray:
    """Compound day = heatwave-day (hot within a ≥3-day hot run) AND dry."""
    heatwave = heatwave_days(hot, cfg)
    comp = heatwave & dry
    comp.name = "compound_day"
    return comp


def build_components(ds: xr.Dataset, cfg: Config, dry_component: str | None = None,
                     spei30: xr.DataArray | None = None) -> xr.Dataset:
    """Assemble hot/dry/compound component fields for the whole record.

    ``dry_component`` overrides ``cfg.target.dry_component`` (``soil_moisture`` or
    ``spei``) for the sensitivity analyses.
    """
    dry_component = dry_component or cfg.target.dry_component
    hot, t90 = hot_days(ds["t2m_max"], cfg)

    if dry_component == "soil_moisture":
        dry, thr = dry_days_soil(ds["swvl2"], cfg)
    elif dry_component == "spei":
        if spei30 is None:
            raise ValueError("dry_component='spei' requires a precomputed spei30 field.")
        dry = dry_days_spei(spei30, cfg)
        thr = None
    else:  # pragma: no cover
        raise ValueError(f"Unknown dry_component {dry_component!r}")

    heatwave = heatwave_days(hot, cfg)
    comp = (heatwave & dry).rename("compound_day")

    out = xr.Dataset(
        {
            "hot_day": hot,
            "heatwave_day": heatwave,
            "dry_day": dry.rename("dry_day"),
            "compound_day": comp,
            "t90": t90,
        }
    )
    if thr is not None:
        out["sm_p20"] = thr
    out.attrs["dry_component"] = dry_component
    return out
