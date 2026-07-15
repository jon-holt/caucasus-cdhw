"""Compound-spell onset detection and lead-time label construction (Section 5.2).

A *compound spell* is a maximal run of ≥3 consecutive compound days. The *onset
day* t0 is the first day of a spell whose preceding day is not a compound day. The
binary label for lead L at base day t is 1 iff an onset falls in the forecast
window [t+1, t+L] — i.e. "will a compound dry–hot spell begin within the next L
days, given everything known up to and including day t".
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from caucasus_cdhw.config import Config
from caucasus_cdhw.targets.compound import maximal_run_membership


def compound_spells(compound_day: xr.DataArray, cfg: Config) -> xr.DataArray:
    """Boolean: day is part of a compound spell (run ≥ spell_min_length)."""
    member = maximal_run_membership(compound_day.values, int(cfg.target.spell_min_length))
    out = xr.DataArray(member, dims=compound_day.dims, coords=compound_day.coords,
                       name="compound_spell")
    return out


def onset_days(compound_day: xr.DataArray, cfg: Config) -> xr.DataArray:
    """Boolean onset field: first day of each compound spell."""
    spell = compound_spells(compound_day, cfg).values
    prev = np.zeros_like(spell)
    prev[1:] = spell[:-1]
    onset = spell & (~prev.astype(bool))
    out = xr.DataArray(onset, dims=compound_day.dims, coords=compound_day.coords,
                       name="onset")
    return out


def forward_window_any(onset: xr.DataArray, lead: int) -> xr.DataArray:
    """Label = 1 if any onset occurs in [t+1, t+lead]; aligned to base day t."""
    o = onset.values.astype(bool)
    label = np.zeros_like(o)
    T = o.shape[0]
    for shift in range(1, lead + 1):
        if shift < T:
            label[: T - shift] |= o[shift:]
    out = xr.DataArray(label.astype("int8"), dims=onset.dims, coords=onset.coords,
                       name=f"label_L{lead}")
    return out


def make_labels(compound_day: xr.DataArray, cfg: Config,
                lead_times: list[int] | None = None) -> xr.Dataset:
    """Build one binary label field per lead time plus the onset field."""
    lead_times = lead_times or list(cfg.project.lead_times)
    onset = onset_days(compound_day, cfg)
    data = {"onset": onset, "compound_spell": compound_spells(compound_day, cfg)}
    for L in lead_times:
        data[f"label_L{L}"] = forward_window_any(onset, L)
    return xr.Dataset(data)
