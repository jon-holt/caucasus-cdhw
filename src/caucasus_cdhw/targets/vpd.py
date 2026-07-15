"""Vapour pressure deficit (VPD) from temperature and dewpoint (Tetens formula).

VPD is a key heat/aridity predictor (Section 6.1). Saturation vapour pressure is
computed from temperature with the Tetens equation; actual vapour pressure from
the dewpoint. Inputs may be in kelvin or celsius (auto-detected).
"""

from __future__ import annotations

import numpy as np
import xarray as xr


def _to_celsius(t: xr.DataArray) -> xr.DataArray:
    # Auto-detect kelvin vs celsius from the magnitude of the data.
    return t - 273.15 if float(t.mean()) > 100 else t


def saturation_vapour_pressure(t_celsius) -> "xr.DataArray | np.ndarray":
    """Tetens saturation vapour pressure (kPa) for temperature in °C."""
    return 0.6108 * np.exp(17.27 * t_celsius / (t_celsius + 237.3))


def vapour_pressure_deficit(t: xr.DataArray, dewpoint: xr.DataArray) -> xr.DataArray:
    """VPD (kPa) = e_s(T) − e_s(T_dew). Negative values are clipped to zero."""
    tc = _to_celsius(t)
    dc = _to_celsius(dewpoint)
    es = saturation_vapour_pressure(tc)
    ea = saturation_vapour_pressure(dc)
    vpd = (es - ea).clip(min=0.0)
    vpd.name = "vpd"
    vpd.attrs.update(units="kPa", long_name="vapour pressure deficit")
    return vpd
