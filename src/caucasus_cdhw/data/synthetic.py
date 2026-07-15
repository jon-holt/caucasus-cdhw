"""Physically-structured synthetic data generator.

This module fabricates a small daily reanalysis-like dataset over the Caucasus
domain so the entire analysis runs without a Copernicus account or large
downloads. It is **not** a climate model — it is a deliberately simple stochastic
emulator whose only job is to embed *known, recoverable structure* so the
downstream code can be exercised and validated:

* a realistic orography (Greater + Lesser Caucasus, Kura–Aras lowland, two coasts);
* persistent synoptic anomalies (``z500``) that build ridges over several days;
* soil-moisture with multi-week memory driven by precipitation;
* a **land–atmosphere coupling signal**: dry soil amplifies heat in the warm
  season and in the lowlands, while 500 hPa ridging dominates heat at elevation.

Because the coupling is injected on purpose, the SHAP physical-validation tests
(Section 12.5) have a ground truth to recover — the soil-moisture × temperature
interaction should strengthen in summer and dominate in the lowlands, and the
500 hPa height signal should dominate at elevation. The variable names, units and
grid match what the real CDS path produces, so no downstream code changes between
synthetic and real mode.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from caucasus_cdhw.config import Config

# Approximate latitude of feature centres used to sculpt orography.
_GREATER_CAUCASUS_LAT = 43.3
_LESSER_CAUCASUS_LAT = 40.4


def _coords(cfg: Config) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    res = float(cfg.data.synthetic.grid_resolution_deg)
    d = cfg.domain
    lat = np.arange(d.lat_min, d.lat_max + 1e-6, res)
    lon = np.arange(d.lon_min, d.lon_max + 1e-6, res)
    start = f"{int(cfg.data.synthetic.start_year)}-01-01"
    end = f"{int(cfg.data.synthetic.end_year)}-12-31"
    time = pd.date_range(start, end, freq="D")
    return lat, lon, time


def _gaussian2d(lat2d, lon2d, lat0, lon0, slat, slon, amp):
    return amp * np.exp(-(((lat2d - lat0) / slat) ** 2 + ((lon2d - lon0) / slon) ** 2))


def build_static_fields(cfg: Config) -> xr.Dataset:
    """Build time-invariant fields: orography, land–sea water fraction, slope.

    Returned as an :class:`xarray.Dataset` with dims ``(lat, lon)``.
    """
    lat, lon, _ = _coords(cfg)
    lon2d, lat2d = np.meshgrid(lon, lat)

    # ---- orography (metres) --------------------------------------------------
    elev = np.full_like(lat2d, 150.0, dtype=float)
    # Greater Caucasus: high E–W ridge across the north.
    elev += _gaussian2d(lat2d, lon2d, _GREATER_CAUCASUS_LAT, 44.5, 0.7, 5.0, 3100)
    elev += _gaussian2d(lat2d, lon2d, _GREATER_CAUCASUS_LAT - 0.3, 47.5, 0.6, 3.0, 2200)
    # Lesser Caucasus: southern highland.
    elev += _gaussian2d(lat2d, lon2d, _LESSER_CAUCASUS_LAT, 44.0, 1.0, 4.0, 1900)
    # Kura–Aras lowland: pull a central/eastern basin back down.
    elev -= _gaussian2d(lat2d, lon2d, 40.6, 47.5, 0.8, 2.5, 900)
    # Colchis lowland (west) and Caspian margin (east): keep coasts low.
    elev -= _gaussian2d(lat2d, lon2d, 42.2, 41.8, 0.8, 1.2, 300)
    elev = np.clip(elev, 0.0, None)

    # ---- water fraction (Black Sea west, Caspian east) -----------------------
    water = np.zeros_like(lat2d)
    # Black Sea: western edge.
    water += np.clip((39.7 - lon2d) * 0.9, 0, 1) * ((lat2d > 41.0) & (lat2d < 44.2))
    # Caspian Sea: eastern edge.
    water += np.clip((lon2d - 49.8) * 0.8, 0, 1) * (lat2d < 43.5)
    water = np.clip(water, 0.0, 1.0)
    land_sea_mask = 1.0 - water  # ERA5 convention: 1 = land

    # ---- slope (deg) from the elevation gradient -----------------------------
    res_m = float(cfg.data.synthetic.grid_resolution_deg) * 111_000.0
    gy, gx = np.gradient(elev, res_m)
    slope = np.degrees(np.arctan(np.sqrt(gy**2 + gx**2)))

    ds = xr.Dataset(
        {
            "orography": (("lat", "lon"), elev.astype("float32")),
            "land_sea_mask": (("lat", "lon"), land_sea_mask.astype("float32")),
            "water_fraction": (("lat", "lon"), water.astype("float32")),
            "slope": (("lat", "lon"), slope.astype("float32")),
        },
        coords={"lat": lat, "lon": lon},
    )
    ds["orography"].attrs.update(units="m", long_name="surface elevation")
    ds["land_sea_mask"].attrs.update(long_name="land fraction (1=land)")
    return ds


def _ar1_field(rng, shape, phi, scale):
    """Generate a temporally AR(1) field of given shape (T, Y, X)."""
    T = shape[0]
    out = np.empty(shape, dtype=float)
    out[0] = rng.standard_normal(shape[1:]) * scale
    innov_scale = scale * np.sqrt(1 - phi**2)
    for t in range(1, T):
        out[t] = phi * out[t - 1] + rng.standard_normal(shape[1:]) * innov_scale
    return out


def _smooth_spatial(field, passes=2):
    """Cheap spatial smoothing via repeated 4-neighbour averaging (keeps anomalies
    spatially coherent, like a synoptic field)."""
    f = field.copy()
    for _ in range(passes):
        f = (
            f
            + np.roll(f, 1, axis=-1)
            + np.roll(f, -1, axis=-1)
            + np.roll(f, 1, axis=-2)
            + np.roll(f, -1, axis=-2)
        ) / 5.0
    return f


def generate_synthetic_dataset(cfg: Config) -> xr.Dataset:
    """Generate the full synthetic daily dataset on the synthetic grid.

    Returns an :class:`xarray.Dataset` with dims ``(time, lat, lon)`` for the
    time-varying variables plus the static fields, using the same internal
    variable names as the real CDS path (Section 4).
    """
    rng = np.random.default_rng(int(cfg.data.synthetic.seed))
    lat, lon, time = _coords(cfg)
    statics = build_static_fields(cfg)
    elev = statics["orography"].values
    lon2d, lat2d = np.meshgrid(lon, lat)
    T, Y, X = len(time), len(lat), len(lon)

    doy = time.dayofyear.values.astype(float)
    year = time.year.values.astype(float)
    # Two-harmonic seasonal phase (peak heat ~ DOY 200).
    season = np.cos(2 * np.pi * (doy - 200) / 365.25)  # (T,)
    # Warm-season weight (≈1 in JJA, ≈0 in DJF) used for coupling strength.
    warm = np.clip((season + 0.3) / 1.3, 0.0, 1.0)

    # ---- elevation / latitude controls (Y, X) --------------------------------
    elev_km = elev / 1000.0
    lowland = np.clip(1.0 - elev_km / 1.2, 0.0, 1.0)  # 1 in lowlands → 0 high up
    base_temp = 16.0 - 0.9 * (lat2d - 42.0) - 6.5 * elev_km  # mean annual Tmean (°C)
    seasonal_amp = 13.0 + 2.0 * (lat2d - 42.0)  # larger seasonal range inland/north

    # ---- persistent synoptic 500 hPa anomaly (T, Y, X) -----------------------
    z_index = _ar1_field(rng, (T, Y, X), phi=0.88, scale=1.0)
    z500_anom = _smooth_spatial(z_index, passes=3) * 55.0  # ~ ±55 m ridges/troughs

    # ---- precipitation & soil-moisture memory --------------------------------
    # Wetter west (Colchis), drier east; wet season in cool half-year.
    west_wet = np.clip((44.0 - lon2d) / 6.0, 0.2, 1.4)
    precip_clim = (1.6 + 1.8 * (1 - warm)[:, None, None]) * west_wet[None, :, :]
    precip_noise = rng.gamma(shape=0.6, scale=1.0, size=(T, Y, X))
    tp = np.clip(precip_clim * precip_noise, 0, None) * 0.001  # → m/day-ish

    precip_anom = (tp - tp.mean(axis=0, keepdims=True)) * 1000.0
    sm_anom = np.empty((T, Y, X))
    sm_anom[0] = rng.standard_normal((Y, X)) * 0.4
    phi_sm = 0.95
    for t in range(1, T):
        seasonal_dry = -0.015 * warm[t]  # summer drawdown
        sm_anom[t] = (
            phi_sm * sm_anom[t - 1]
            + 0.05 * precip_anom[t]
            + seasonal_dry
            + rng.standard_normal((Y, X)) * 0.06
        )
    # Standardise per cell so percentiles are well-behaved.
    sm_anom = (sm_anom - sm_anom.mean(axis=0, keepdims=True)) / (
        sm_anom.std(axis=0, keepdims=True) + 1e-6
    )

    # ---- temperature with the injected coupling ------------------------------
    # Tanom = synoptic ridging term + (dry-soil amplification, warm-season &
    # lowland weighted) + weather noise. The two terms' relative weight flips
    # with elevation: lowlands are soil-moisture-driven, highlands synoptic-driven.
    synoptic_weight = 0.6 + 0.5 * elev_km  # stronger aloft
    coupling_weight = (1.4 * lowland)[None, :, :] * warm[:, None, None]  # land-driven
    t_noise = _ar1_field(rng, (T, Y, X), phi=0.4, scale=1.0) * 1.4
    z_norm = z500_anom / 55.0
    Tanom = (
        synoptic_weight[None, :, :] * 2.6 * z_norm
        + coupling_weight * (-sm_anom) * 3.2
        + t_noise
    )

    seasonal_cycle = base_temp[None, :, :] + seasonal_amp[None, :, :] * season[:, None, None]
    warming = 0.04 * (year - year.mean())  # ~0.4 °C/decade trend
    tmean = seasonal_cycle + warming[:, None, None] + Tanom
    diurnal = 8.0 + 3.0 * warm[:, None, None] + 1.5 * (-sm_anom).clip(0, None)  # bigger DTR when dry
    tmax = tmean + 0.5 * diurnal

    # ---- soil moisture layers ------------------------------------------------
    sm2_clim = (0.30 - 0.10 * warm)[:, None, None] + 0.05 * west_wet[None, :, :]
    swvl2 = np.clip(sm2_clim + 0.06 * sm_anom, 0.03, 0.55)
    swvl1 = np.clip(swvl2 + 0.02 * _ar1_field(rng, (T, Y, X), 0.6, 1.0), 0.02, 0.6)
    swvl3 = np.clip(_smooth_spatial(swvl2, 1) + 0.01, 0.05, 0.55)

    # ---- humidity, VPD ingredients ------------------------------------------
    # Dewpoint depression grows when hot & dry → high VPD in compound conditions.
    dew_depression = np.clip(4.0 + 4.0 * warm[:, None, None] - 6.0 * sm_anom, 1.0, None)
    d2m = tmean - dew_depression

    # ---- fluxes & Bowen ratio ------------------------------------------------
    avail = (swvl2 - 0.05) / 0.5
    slhf = np.clip(40 + 90 * avail * (0.5 + 0.5 * warm[:, None, None]), 5, None)
    sshf = np.clip(30 + 70 * (1 - avail) * (0.4 + 0.6 * warm[:, None, None]), 5, None)
    ssr = np.clip(
        (120 + 130 * warm[:, None, None]) * (1.0 - 0.4 * (tp * 1000).clip(0, 1)), 10, None
    )
    skt_max = tmax + 2.0 + 3.0 * (1 - avail) * warm[:, None, None]

    # ---- potential & actual evaporation (for SPEI) ---------------------------
    pev = np.clip(0.5 + 0.06 * np.clip(tmax, 0, None) + 0.01 * ssr, 0, None) * 0.001
    evap = np.minimum(pev, pev * (0.2 + 0.8 * avail))

    # ---- winds ---------------------------------------------------------------
    u10 = 1.5 + 2.0 * _ar1_field(rng, (T, Y, X), 0.5, 1.0)
    v10 = 0.5 + 1.5 * _ar1_field(rng, (T, Y, X), 0.5, 1.0)

    # ---- pressure-level (synoptic) fields ------------------------------------
    z500 = 5600.0 - 30.0 * (lat2d - 42.0)[None, :, :] + z500_anom  # geopotential height (m)
    t850 = (base_temp + 6.0)[None, :, :] + seasonal_amp[None, :, :] * season[
        :, None, None
    ] * 0.8 + 0.8 * Tanom
    q850 = np.clip(0.006 + 0.004 * warm[:, None, None] - 0.002 * sm_anom, 0.0005, None)
    q700 = np.clip(q850 * 0.7, 0.0003, None)
    u250 = 18.0 + 8.0 * (-season)[:, None, None] + 3.0 * z_norm  # stronger jet in winter
    u850 = 2.0 + 3.0 * z_norm + 1.0 * _ar1_field(rng, (T, Y, X), 0.5, 1.0)
    v850 = 1.0 * z_norm + 1.0 * _ar1_field(rng, (T, Y, X), 0.5, 1.0)
    msl = 101325.0 - 8.0 * z500_anom + 200.0 * rng.standard_normal((T, Y, X))
    viwve = 50.0 * u850 * (q850 * 1000)
    viwvn = 50.0 * v850 * (q850 * 1000)

    def da(arr, units="", long_name=""):
        out = xr.DataArray(
            arr.astype("float32"), dims=("time", "lat", "lon"),
            coords={"time": time, "lat": lat, "lon": lon},
        )
        out.attrs.update(units=units, long_name=long_name)
        return out

    ds = xr.Dataset(
        {
            # ERA5-Land surface
            "t2m_max": da(tmax + 273.15, "K", "daily maximum 2m temperature"),
            "t2m_mean": da(tmean + 273.15, "K", "daily mean 2m temperature"),
            "d2m_mean": da(d2m + 273.15, "K", "daily mean 2m dewpoint"),
            "swvl1": da(swvl1, "m3 m-3", "volumetric soil water layer 1"),
            "swvl2": da(swvl2, "m3 m-3", "volumetric soil water layer 2"),
            "swvl3": da(swvl3, "m3 m-3", "volumetric soil water layer 3"),
            "pev": da(pev, "m", "potential evaporation"),
            "evap": da(evap, "m", "total evaporation"),
            "tp": da(tp, "m", "total precipitation"),
            "ssr": da(ssr, "W m-2", "surface net solar radiation"),
            "slhf": da(slhf, "W m-2", "surface latent heat flux (magnitude)"),
            "sshf": da(sshf, "W m-2", "surface sensible heat flux (magnitude)"),
            "skt_max": da(skt_max + 273.15, "K", "daily max skin temperature"),
            "u10": da(u10, "m s-1", "10m u wind"),
            "v10": da(v10, "m s-1", "10m v wind"),
            # ERA5 pressure levels
            "z500": da(z500, "m", "500 hPa geopotential height"),
            "t850": da(t850 + 273.15, "K", "850 hPa temperature"),
            "q700": da(q700, "kg kg-1", "700 hPa specific humidity"),
            "q850": da(q850, "kg kg-1", "850 hPa specific humidity"),
            "u250": da(u250, "m s-1", "250 hPa u wind (jet)"),
            "u850": da(u850, "m s-1", "850 hPa u wind"),
            "v850": da(v850, "m s-1", "850 hPa v wind"),
            # ERA5 single levels
            "msl": da(msl, "Pa", "mean sea level pressure"),
            "viwve": da(viwve, "kg m-1 s-1", "eastward vertical integral of water vapour flux"),
            "viwvn": da(viwvn, "kg m-1 s-1", "northward vertical integral of water vapour flux"),
        }
    )
    # Attach statics.
    for v in statics.data_vars:
        ds[v] = statics[v]

    ds.attrs.update(
        title="Synthetic Caucasus CDHW dataset",
        note=(
            "Stochastic emulator with an injected land-atmosphere coupling signal. "
            "Not a climate model; for code exercise and physical-validation testing."
        ),
        coupling=(
            "Tanom = synoptic_weight*z500_anom + lowland*warm*(-soil_moisture_anom); "
            "soil-driven in warm-season lowlands, synoptic-driven at elevation."
        ),
    )
    return ds
