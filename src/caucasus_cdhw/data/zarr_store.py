"""Canonical analysis Zarr store.

Both acquisition paths converge here: a single chunked Zarr store keyed by
``(time, lat, lon)`` holding every surface, synoptic and static variable on one
grid. Chunking follows Section 4.7 (``time≈365``, full lat/lon) which is optimal
for the per-cell, per-calendar-day climatology operations used by the targets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from caucasus_cdhw.config import Config
from caucasus_cdhw.utils.logging import get_logger

logger = get_logger(__name__)

ANALYSIS_STORE = "analysis.zarr"


def _to_daily_time(obj: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    """Collapse a daily field onto a canonical midnight (00:00) time axis.

    ERA5-Land surface statistics are stamped at 00:00 while the ERA5 synoptic
    requests land at 12:00. Merging the two on the *union* of their time
    coordinates therefore produces two interleaved timesteps per calendar day —
    each variable valid on only one of them and NaN on the other — which silently
    empties the heatwave/compound-spell target (no ≥3 *consecutive-day* run can
    form across the NaN gaps). Flooring every source to whole days before the
    merge aligns them to exactly one row per calendar day. If flooring collapses
    genuine sub-daily steps onto the same date, keep the first (defensive; the
    daily inputs have one step per day already)."""
    if "time" not in getattr(obj, "dims", ()):
        return obj
    out = obj.assign_coords(time=obj["time"].dt.floor("1D"))
    _, idx = np.unique(out["time"].values, return_index=True)
    if len(idx) != out.sizes["time"]:
        out = out.isel(time=np.sort(idx))
    return out


def _chunking(ds: xr.Dataset) -> dict:
    t = min(365, ds.sizes.get("time", 365))
    chunks = {}
    if "time" in ds.dims:
        chunks["time"] = t
    if "lat" in ds.dims:
        chunks["lat"] = ds.sizes["lat"]
    if "lon" in ds.dims:
        chunks["lon"] = ds.sizes["lon"]
    return chunks


def terrain_slope_deg(orography: xr.DataArray) -> xr.DataArray:
    """Terrain slope (degrees) from an elevation field on a lat/lon grid.

    The feature builder expects a static ``slope`` predictor. The synthetic
    generator builds it directly in the generator; the cds assembly must derive it
    from ``orography`` here. Uses the true metric grid spacing (longitude spacing
    shrinks with latitude) so the slopes are physical rather than per-degree."""
    lat = orography["lat"].values.astype("float64")
    lon = orography["lon"].values.astype("float64")
    dy_m = np.gradient(lat) * 111_320.0                                   # (nlat,)
    dx_m = np.gradient(lon)[None, :] * 111_320.0 * np.cos(np.radians(lat))[:, None]
    # ERA5-Land orography is NaN over sea; treat sea as 0 m so the gradient stays
    # defined at coastal land cells (otherwise NaN neighbours poison their slope).
    elev = np.nan_to_num(orography.values.astype("float64"), nan=0.0)
    gy, gx = np.gradient(elev)
    slope = np.degrees(np.arctan(np.hypot(gx / dx_m, gy / dy_m[:, None])))
    return xr.DataArray(
        slope.astype("float32"), dims=("lat", "lon"),
        coords={"lat": orography["lat"], "lon": orography["lon"]}, name="slope",
        attrs={"units": "degree", "long_name": "terrain slope"},
    )


def collapse_to_daily(ds: xr.Dataset) -> xr.Dataset:
    """Collapse a time axis that carries several sub-daily stamps per calendar day
    onto exactly one midnight row per day, merging values across the sub-daily
    rows NaN-aware.

    This is the in-store equivalent of :func:`_to_daily_time` applied at merge
    time: where an already-assembled store interleaves ERA5-Land (00:00) and ERA5
    (12:00) rows — each variable valid on only one stamp — it recombines them into
    one daily row (the ERA5-Land value from 00:00, the ERA5 value from 12:00).
    Vectorised and dask-friendly, so it repairs the full-grid store within a small
    memory budget, unlike a full regrid+merge rebuild."""
    if "time" not in ds.dims:
        return ds
    t = ds["time"]
    dates = t.dt.floor("1D").values
    if np.unique(dates, return_counts=True)[1].max() == 1:
        return ds  # already one row per day
    # Split the record by sub-daily offset (e.g. 00:00 and 12:00 — just a handful
    # of groups, unlike ~10^4 per-date groups), re-key each part to its calendar
    # date, then merge NaN-aware: a variable is non-null in exactly one part, so
    # chained ``combine_first`` recovers the single real value per day. Vectorised
    # and flox-free.
    offset = t.values - dates
    parts = []
    for off in np.unique(offset):
        sel = np.nonzero(offset == off)[0]
        parts.append(ds.isel(time=sel).assign_coords(time=dates[sel]).sortby("time"))
    merged = parts[0]
    for part in parts[1:]:
        merged = merged.combine_first(part)
    return merged.sortby("time")


def write_zarr(ds: xr.Dataset, path: Path | str, mode: str = "w") -> Path:
    """Write a dataset to a chunked Zarr store, rechunking per Section 4.7."""
    path = Path(path)
    chunks = _chunking(ds)
    ds = ds.chunk(chunks)
    # Drop any pre-existing chunk encoding that conflicts with the new chunking.
    for v in ds.variables:
        ds[v].encoding.pop("chunks", None)
    ds.to_zarr(path, mode=mode, consolidated=True)
    logger.info("Wrote Zarr store %s (%d variables)", path, len(ds.data_vars))
    return path


def open_store(cfg: Config, name: str = ANALYSIS_STORE) -> xr.Dataset:
    """Open the canonical analysis store as a (lazy, dask-backed) dataset."""
    path = cfg.data_path("zarr_dir") / name
    if not path.exists():
        raise FileNotFoundError(
            f"Analysis store not found at {path}. Run notebook 01/02 (or "
            f"build_analysis_store) first."
        )
    return xr.open_zarr(path, consolidated=True)


def build_analysis_store(cfg: Config) -> Path:
    """Construct the canonical analysis store according to ``data.mode``.

    * synthetic — generate the dataset in-memory and persist it.
    * cds — load the per-variable interim NetCDF, regrid synoptic fields to the
      ERA5-Land 0.1° grid, merge, and persist.

    Returns the path to the written store.
    """
    from caucasus_cdhw.data import regrid, subregions

    out = cfg.data_path("zarr_dir") / ANALYSIS_STORE

    if cfg.data.mode == "synthetic":
        from caucasus_cdhw.data.synthetic import generate_synthetic_dataset

        logger.info("Building analysis store in SYNTHETIC mode")
        ds = generate_synthetic_dataset(cfg)
    elif cfg.data.mode == "cds":
        logger.info("Building analysis store in CDS mode")
        ds = _assemble_cds_store(cfg, regrid)
    else:  # pragma: no cover
        raise ValueError(f"Unknown data.mode: {cfg.data.mode!r}")

    # Attach sub-region raster + land mask + distance-to-coast (shared by both modes).
    ds = subregions.attach_subregions(ds, cfg)
    write_zarr(ds, out, mode="w")
    return out


def _assemble_cds_store(cfg: Config, regrid) -> xr.Dataset:  # pragma: no cover - needs CDS data
    """Merge downloaded ERA5-Land surface, regridded synoptic and static NetCDF
    into one dataset on the 0.1° grid. Expects notebook 01 to have populated
    ``data/interim`` with one NetCDF per internal variable name."""
    interim = cfg.data_path("interim_dir")
    surface_vars = [v["name"] for v in cfg.variables.era5_land]
    synoptic_vars = (
        [v["name"] for v in cfg.variables.era5_pressure]
        + [v["name"] for v in cfg.variables.era5_single]
    )

    def _load(name: str) -> xr.DataArray:
        f = interim / f"{name}.nc"
        if not f.exists():
            raise FileNotFoundError(f"Expected interim file {f}; run notebook 01 first.")
        da = xr.open_dataarray(f)
        # ERA5 pressure-level fields carry a singleton level dim, but the level is
        # already encoded in the variable name (z500, t850, ...). Drop it so every
        # field shares (time, lat, lon); otherwise merging unions a spurious
        # pressure_level axis and each var becomes NaN off its own level.
        for lv in ("pressure_level", "level", "isobaricInhPa"):
            if lv in da.dims:
                da = da.isel({lv: 0}, drop=True)
            if lv in da.coords:
                da = da.drop_vars(lv, errors="ignore")
        return da

    surface = _to_daily_time(xr.Dataset({v: _load(v) for v in surface_vars}))
    target_lat, target_lon = surface["lat"], surface["lon"]
    synoptic = xr.Dataset({v: _load(v) for v in synoptic_vars})
    synoptic = regrid.regrid_to_grid(synoptic, target_lat.values, target_lon.values)
    synoptic = _to_daily_time(synoptic)

    statics = xr.Dataset()
    for v in cfg.variables.static:
        da = _load(v["name"])
        if "time" in da.dims:
            da = da.isel(time=0).drop_vars("time", errors="ignore")
        statics[v["name"]] = da
    if "orography" in statics:  # geopotential → metres
        statics["orography"] = statics["orography"] / 9.80665
    # Statics arrive on the coarse ERA5 (0.25°) grid; regrid them onto the same
    # ERA5-Land 0.1° target grid as surface/synoptic. Without this the merge unions
    # two grids and every field is stranded on its own sub-grid (NaN elsewhere),
    # collapsing usable coverage to the 0.5° intersection.
    statics = regrid.regrid_to_grid(statics, target_lat.values, target_lon.values)
    if "orography" in statics:  # slope from the regridded elevation
        statics["slope"] = terrain_slope_deg(statics["orography"])

    return xr.merge([surface, synoptic, statics])
