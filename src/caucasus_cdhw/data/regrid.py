"""Regrid coarse synoptic fields onto the ERA5-Land 0.1° grid (Section 4.7).

Uses ``xesmf`` (conservative-quality bilinear) when available; otherwise falls
back to xarray/scipy linear interpolation, which is adequate for the smooth
pressure-level fields. In synthetic mode all fields already share one grid, so
regridding is a no-op pass-through.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from caucasus_cdhw.utils.io import optional_import
from caucasus_cdhw.utils.logging import get_logger

logger = get_logger(__name__)


def regrid_to_grid(ds: xr.Dataset, target_lat: np.ndarray, target_lon: np.ndarray,
                   method: str = "bilinear") -> xr.Dataset:
    """Regrid every variable in ``ds`` onto ``(target_lat, target_lon)``.

    Returns a dataset on the target grid. If the source already matches the
    target grid, returns it unchanged.
    """
    if (
        ds.sizes.get("lat") == len(target_lat)
        and ds.sizes.get("lon") == len(target_lon)
        and np.allclose(ds["lat"].values, target_lat)
        and np.allclose(ds["lon"].values, target_lon)
    ):
        return ds

    xesmf = optional_import("xesmf")
    if xesmf is not None:
        return _regrid_xesmf(ds, target_lat, target_lon, method, xesmf)

    logger.info("xesmf unavailable; using xarray linear interpolation for regridding")
    return ds.interp(lat=target_lat, lon=target_lon, method="linear",
                     kwargs={"fill_value": "extrapolate"})


def _regrid_xesmf(ds, target_lat, target_lon, method, xesmf):  # pragma: no cover - needs xesmf
    target = xr.Dataset({"lat": (["lat"], target_lat), "lon": (["lon"], target_lon)})
    regridder = xesmf.Regridder(ds, target, method=method, periodic=False)
    return regridder(ds, keep_attrs=True)
