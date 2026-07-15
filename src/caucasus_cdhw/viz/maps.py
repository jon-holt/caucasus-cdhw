"""Map plotting helper with a graceful Cartopy → matplotlib fallback."""

from __future__ import annotations

import numpy as np

from caucasus_cdhw.utils.io import optional_import


def _make_geo_axes(fig, position=111):
    """Return a Cartopy GeoAxes if available, else a plain Axes; plus a flag."""
    cartopy = optional_import("cartopy")
    if cartopy is not None:
        import cartopy.crs as ccrs

        ax = fig.add_subplot(position, projection=ccrs.PlateCarree())
        return ax, True
    return fig.add_subplot(position), False


def plot_map(da, fig, ax=None, cmap="viridis", vmin=None, vmax=None, title="",
             cbar_label="", coastlines=True):
    """Plot a (lat, lon) DataArray as a filled map.

    Uses Cartopy coastlines/borders when installed; otherwise plots on plain axes
    with latitude/longitude on the axes (so the figure still renders everywhere).
    """
    import matplotlib.pyplot as plt  # noqa: F401

    geo = False
    if ax is None:
        ax, geo = _make_geo_axes(fig)
    else:
        geo = hasattr(ax, "coastlines")

    lon = da["lon"].values
    lat = da["lat"].values
    data = da.values

    kw = {}
    if geo:
        import cartopy.crs as ccrs

        kw["transform"] = ccrs.PlateCarree()
    mesh = ax.pcolormesh(lon, lat, data, cmap=cmap, vmin=vmin, vmax=vmax,
                         shading="auto", **kw)
    if geo and coastlines:
        import cartopy.feature as cfeature

        ax.coastlines(resolution="50m", linewidth=0.6)
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="0.4")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
        gl.top_labels = False
        gl.right_labels = False
    else:
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
    cbar = ax.figure.colorbar(mesh, ax=ax, shrink=0.8, pad=0.03)
    if cbar_label:
        cbar.set_label(cbar_label)
    if title:
        ax.set_title(title)
    return ax, mesh


def add_subregion_overlay(ax, subregion_da, cfg, geo: bool | None = None):
    """Overlay sub-region boundaries as contour lines on a map axis."""
    if geo is None:
        geo = hasattr(ax, "coastlines")
    lon = subregion_da["lon"].values
    lat = subregion_da["lat"].values
    ids = subregion_da.values.astype(float)
    ids = np.where(ids < 0, np.nan, ids)
    kw = {}
    if geo:
        import cartopy.crs as ccrs

        kw["transform"] = ccrs.PlateCarree()
    ax.contour(lon, lat, ids, levels=np.arange(-0.5, len(cfg.subregions.names)),
               colors="k", linewidths=0.4, alpha=0.5, **kw)
    return ax
