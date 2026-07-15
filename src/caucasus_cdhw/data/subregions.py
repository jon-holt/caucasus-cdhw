"""Land mask, sub-region assignment and distance-to-coast (Section 3).

The six physiographic sub-regions double as (a) leave-region-out CV blocks and
(b) the stratification axis for results. They are derived from orography plus
latitude/longitude rules (the recommended, reviewer-interpretable default), with
an optional data-driven k-means partition.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from caucasus_cdhw.config import Config
from caucasus_cdhw.utils.logging import get_logger

logger = get_logger(__name__)


def land_mask(ds: xr.Dataset, cfg: Config) -> xr.DataArray:
    """Boolean land mask: cells with water fraction below the configured cap.

    Uses ``water_fraction`` when present (synthetic), else ``1 - land_sea_mask``.
    """
    if "water_fraction" in ds:
        water = ds["water_fraction"]
    elif "land_sea_mask" in ds:
        water = 1.0 - ds["land_sea_mask"]
    else:  # pragma: no cover - defensive
        water = xr.zeros_like(ds["orography"])
    mask = water <= float(cfg.domain.land_water_fraction_max)
    mask.name = "land_mask"
    mask.attrs["long_name"] = "land cell (water fraction <= cap)"
    return mask


def distance_to_coast(ds: xr.Dataset, cfg: Config) -> xr.DataArray:
    """Approximate distance (km) from each cell centre to the nearest water cell."""
    water = (
        ds["water_fraction"].values > 0.5
        if "water_fraction" in ds
        else (ds["land_sea_mask"].values < 0.5)
    )
    lat = ds["lat"].values
    lon = ds["lon"].values
    lon2d, lat2d = np.meshgrid(lon, lat)
    if not water.any():  # pragma: no cover
        dist = np.full_like(lat2d, 999.0)
    else:
        wlat = lat2d[water]
        wlon = lon2d[water]
        # Euclidean in degrees scaled to km (adequate at this latitude/extent).
        dlat = (lat2d[..., None] - wlat[None, None, :]) * 111.0
        dlon = (lon2d[..., None] - wlon[None, None, :]) * 111.0 * np.cos(np.radians(lat2d[..., None]))
        dist = np.sqrt(dlat**2 + dlon**2).min(axis=-1)
    out = xr.DataArray(dist.astype("float32"), dims=("lat", "lon"),
                       coords={"lat": lat, "lon": lon}, name="distance_to_coast")
    out.attrs["units"] = "km"
    return out


def _physiographic_ids(elev, lat2d, lon2d, land, cfg) -> np.ndarray:
    names = list(cfg.subregions.names)
    idx = {n: i for i, n in enumerate(names)}
    gc_min = float(cfg.subregions.greater_caucasus_min_elev)
    lc_min = float(cfg.subregions.lesser_caucasus_min_elev)
    ids = np.full(elev.shape, -1, dtype=int)

    for j in range(elev.shape[0]):
        for i in range(elev.shape[1]):
            if not land[j, i]:
                continue
            e, la, lo = elev[j, i], lat2d[j, i], lon2d[j, i]
            if e > gc_min and la >= 42.3:
                r = "greater_caucasus_high"
            elif e > lc_min and la < 42.3:
                r = "lesser_caucasus_high"
            elif lo <= 42.8 and 41.0 <= la <= 44.5:
                r = "colchis_black_sea"
            elif lo >= 48.5 and la <= 43.5:
                r = "caspian_margin"
            elif la >= 44.0:
                r = "north_caucasus_steppe"
            elif la <= 42.2 and lo >= 44.0:
                r = "kura_aras_lowland"
            else:
                # Fallback: lowlands → basin; uplands → nearest range by latitude.
                if e < 800:
                    r = "kura_aras_lowland"
                else:
                    r = "greater_caucasus_high" if la >= 42.3 else "lesser_caucasus_high"
            ids[j, i] = idx[r]
    return ids


def _kmeans_ids(ds, land, cfg) -> np.ndarray:  # data-driven alternative
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    elev = ds["orography"].values
    tmean = ds["t2m_mean"].mean("time").values if "t2m_mean" in ds else np.zeros_like(elev)
    precip = ds["tp"].mean("time").values if "tp" in ds else np.zeros_like(elev)
    aridity = precip / (np.abs(tmean) + 1e-6)
    feats = np.stack([elev, tmean, precip, aridity], axis=-1)
    flat = feats[land]
    Xs = StandardScaler().fit_transform(flat)
    km = KMeans(n_clusters=int(cfg.subregions.kmeans_k), n_init=10,
                random_state=int(cfg.project.random_seed))
    labels = km.fit_predict(Xs)
    ids = np.full(elev.shape, -1, dtype=int)
    ids[land] = labels
    return ids


def assign_subregions(ds: xr.Dataset, cfg: Config) -> xr.DataArray:
    """Return an integer sub-region raster (``-1`` over water)."""
    elev = ds["orography"].values
    lat = ds["lat"].values
    lon = ds["lon"].values
    lon2d, lat2d = np.meshgrid(lon, lat)
    land = land_mask(ds, cfg).values

    if cfg.subregions.method == "kmeans":
        ids = _kmeans_ids(ds, land, cfg)
    else:
        ids = _physiographic_ids(elev, lat2d, lon2d, land, cfg)

    da = xr.DataArray(ids.astype("int16"), dims=("lat", "lon"),
                      coords={"lat": lat, "lon": lon}, name="subregion_id")
    da.attrs["names"] = ",".join(cfg.subregions.names)
    da.attrs["long_name"] = "physiographic sub-region id (-1 = water)"
    return da


def attach_subregions(ds: xr.Dataset, cfg: Config) -> xr.Dataset:
    """Attach land mask, sub-region id and distance-to-coast to the dataset."""
    ds = ds.copy()
    ds["land_mask"] = land_mask(ds, cfg)
    ds["subregion_id"] = assign_subregions(ds, cfg)
    ds["distance_to_coast"] = distance_to_coast(ds, cfg)
    n_land = int(ds["land_mask"].sum())
    counts = {
        name: int((ds["subregion_id"] == i).sum())
        for i, name in enumerate(cfg.subregions.names)
    }
    logger.info("Land cells: %d; sub-region counts: %s", n_land, counts)
    ds.attrs["n_land_cells"] = n_land
    return ds


def subregion_name(idx: int, cfg: Config) -> str:
    names = list(cfg.subregions.names)
    return names[idx] if 0 <= idx < len(names) else "water"
