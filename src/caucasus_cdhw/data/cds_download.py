"""Idempotent Copernicus Climate Data Store (CDS) downloaders (Section 4.8).

These functions reproduce the exact requests used for the manuscript. They are
only invoked when ``data.mode == "cds"`` and require a ``~/.cdsapirc`` with valid
credentials and the ``cdsapi`` package (``pip install -e ".[data]"``).

Every download is idempotent: if the target file already exists it is skipped,
so the notebook can be re-run safely and downloads resumed after interruption.
The per-variable/per-year NetCDF files land in ``data/raw``; notebook 02 converts
them to the canonical Zarr store and deletes the raw files if desired.

ERA5-Land: streamed from an ARCO Zarr store, not the derived-statistics API
---------------------------------------------------------------------------
ERA5-Land daily statistics (``derived-era5-land-daily-statistics``) is a
*derived* product: every request triggers an on-demand server-side aggregation
job that sits in a per-user queue for **hours** (the observed ~4.5 h/file is
queue wait — the actual compute + transfer is ~25 s).  It also enforces a hard
**400-field (= ~1 year) per-request cap**, so neither batching nor extra
concurrency can raise throughput; the per-user running-slot limit is the ceiling.

We sidestep the queue entirely by reading **hourly ERA5-Land** from an
Analysis-Ready Cloud-Optimised (ARCO) **Zarr** store — DestinE's Earth Data Hub
(``reanalysis-era5-land-no-antartica-v0.zarr``) — and computing the daily
statistic locally.  Opening the store is a lazy ``xr.open_dataset(..,
engine="zarr")``; only the bytes for the Caucasus box and requested years are
ever transferred.

* **Instantaneous** fields (t2m, d2m, skt, soil water, winds) use a plain daily
  resample of the config ``stat`` (``daily_maximum`` -> ``.max()`` etc.).
* **Accumulated** fields (tp, ssr, pev, e, slhf, sshf, ...) are de-accumulated:
  ERA5-Land accumulations reset at 00 UTC, so the sample at the *next* day's
  00:00 holds that day's complete total (a naive ``.max()`` would instead grab
  the within-day 00:00 carryover = the *previous* day's total).  We read that
  daily total directly; ``daily_mean`` converts it to a mean rate (J m-2 ->
  W m-2).  This is the physically-correct daily total and supersedes the old
  ``daily_maximum``/``daily_minimum`` sign trick the derived app required.

Finally, outputs are normalised to the **pipeline contract** (the sign/unit
conventions in ``synthetic.py`` that ``features/`` and ``targets/`` assume):
``pev``/``e``/``slhf``/``sshf`` are sign-flipped to positive (so SPEI's
``D = tp - pev`` and the Bowen ratio are correct), and ``ssr`` is delivered as a
mean ``W m-2`` rather than an accumulated daily ``J m-2``.

The non-Land collections (ERA5 pressure / single levels, statics) are *not*
derived and are not in this store, so they keep the concurrent CDS path below.

Requirements (``pip install -e ".[data]"``): ``aiohttp`` (fsspec HTTPS backend)
and a **DestinE Earth Data Hub** access token, supplied via the ``DESTINE_API_TOKEN``
environment variable (or a ``~/.netrc`` entry for ``api.earthdatahub.destine.eu``).
The store is read with the project's pinned ``zarr<3`` (consolidated v2 metadata).

Why concurrency for the remaining CDS jobs
------------------------------------------
For the non-Land collections we still submit many one-year jobs asynchronously
(``cdsapi.Client(wait_until_complete=False)``), keep up to ``cds_max_concurrent``
in flight, and download each as soon as it is ready, so the per-job queue waits
overlap instead of summing.
"""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path

import xarray as xr

from caucasus_cdhw.config import Config
from caucasus_cdhw.utils.io import optional_import
from caucasus_cdhw.utils.logging import get_logger

logger = get_logger(__name__)

_MONTHS = [f"{m:02d}" for m in range(1, 13)]
_DAYS = [f"{d:02d}" for d in range(1, 32)]

# --------------------------------------------------------------------------- #
# DestinE Earth Data Hub ARCO ERA5-Land Zarr store (hourly, 0.1 deg, 1950->).  #
# --------------------------------------------------------------------------- #
_EDH_DEFAULT_URL = (
    "https://api.earthdatahub.destine.eu/era5/reanalysis-era5-land-no-antartica-v0.zarr"
)

# CDS long variable name -> ECMWF GRIB short name used inside the Zarr store.
# Extend as needed, or set an explicit ``short`` key on a config variable to override.
_EDH_SHORTNAME = {
    "2m_temperature": "t2m",
    "2m_dewpoint_temperature": "d2m",
    "skin_temperature": "skt",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "volumetric_soil_water_layer_1": "swvl1",
    "volumetric_soil_water_layer_2": "swvl2",
    "volumetric_soil_water_layer_3": "swvl3",
    "volumetric_soil_water_layer_4": "swvl4",
    "soil_temperature_level_1": "stl1",
    "soil_temperature_level_2": "stl2",
    "soil_temperature_level_3": "stl3",
    "soil_temperature_level_4": "stl4",
    "potential_evaporation": "pev",
    "total_evaporation": "e",
    "total_precipitation": "tp",
    "surface_net_solar_radiation": "ssr",
    "surface_solar_radiation_downwards": "ssrd",
    "surface_net_thermal_radiation": "str",
    "surface_thermal_radiation_downwards": "strd",
    "surface_latent_heat_flux": "slhf",
    "surface_sensible_heat_flux": "sshf",
    "surface_pressure": "sp",
    "snow_cover": "snowc",
    "snow_depth": "sde",
}

# config ``stat`` -> xarray resample reduction, for INSTANTANEOUS fields only.
_STAT_TO_REDUCE = {
    "daily_maximum": "max",
    "daily_minimum": "min",
    "daily_mean": "mean",
}

# ERA5-Land accumulated (flux/total) short names. These accumulate since 00 UTC and
# reset each day, so they need de-accumulation, NOT a naive daily max/min/mean (which
# would grab the 00:00 carryover spike = the *previous* day's total). For these we read
# the true daily total directly (see _daily_total_accumulated). The config ``stat`` only
# selects total vs mean: daily_maximum/daily_minimum -> daily total in native units;
# daily_mean -> mean rate (total / 86400 s, e.g. accumulated J m-2 -> mean W m-2).
_ACCUMULATED = {
    "tp", "ssr", "ssrd", "str", "strd", "slhf", "sshf", "pev", "e",
    "ro", "sro", "ssro", "sf", "es", "smlt",
}
_SECONDS_PER_DAY = 86400.0

# Convention normalisation so cds-mode ERA5-Land matches the pipeline contract
# (defined by synthetic.py and assumed throughout features/ and targets/):
#   * SPEI uses D = tp - pev, so PET must be POSITIVE; the turbulent fluxes are
#     used as positive magnitudes (bowen = sshf/slhf, raw features). ERA5-Land
#     reports these downward-negative, so we flip their sign.
#   * Radiation/flux features are expected as mean W m-2, not an accumulated daily
#     total in J m-2, so ssr is divided to a mean rate. (slhf/sshf already become
#     W m-2 via their daily_mean stat in _daily_total_accumulated, so they only
#     need the sign flip — these two sets are deliberately disjoint.)
_SIGN_FLIP_TO_POSITIVE = {"pev", "e", "slhf", "sshf"}
_ACCUM_TO_MEAN_FLUX = {"ssr", "ssrd", "str", "strd"}

# Submission rejections we should treat as "queue full / rate limited" and retry,
# rather than fatal request errors.
_RETRYABLE_SUBMIT = ("too many", "rate limit", "429", "limit exceeded for queue", "permission")

# Job-level rejection messages that are transient queue-limit errors (re-queue, don't fail).
_RETRYABLE_JOB = ("temporarily limited", "number queued", "queue", "rate limit", "too many")


def _client(wait: bool):  # pragma: no cover - needs cdsapi + credentials
    cdsapi = optional_import("cdsapi")
    if cdsapi is None:
        raise ImportError(
            "cdsapi is required for data.mode == 'cds'. Install with "
            "`pip install -e \".[data]\"` and configure ~/.cdsapirc."
        )
    return cdsapi.Client(wait_until_complete=wait)


# --------------------------------------------------------------------------- #
# Job construction: one (collection, request, target) tuple per variable-year. #
# --------------------------------------------------------------------------- #
def _era5_land_jobs(cfg: Config, raw: Path, area: list[float]) -> list[tuple]:
    jobs = []
    for var in cfg.variables.era5_land:
        for year in range(int(cfg.time.start_year), int(cfg.time.end_year) + 1):
            dst = raw / f"era5land_{var['name']}_{year}.nc"
            req = {
                "variable": var["cds"],
                "year": str(year),
                "month": _MONTHS,
                "day": _DAYS,
                "daily_statistic": var["stat"],
                "time_zone": "utc+00:00",
                "frequency": "1_hourly",
                "area": area,
                "data_format": "netcdf",
            }
            jobs.append(("derived-era5-land-daily-statistics", req, dst))
    return jobs


def _era5_pressure_jobs(cfg: Config, raw: Path, area: list[float]) -> list[tuple]:
    jobs = []
    for var in cfg.variables.era5_pressure:
        for year in range(int(cfg.time.start_year), int(cfg.time.end_year) + 1):
            dst = raw / f"era5pl_{var['name']}_{year}.nc"
            req = {
                "product_type": "reanalysis",
                "variable": var["cds"],
                "pressure_level": str(var["level"]),
                "year": str(year),
                "month": _MONTHS,
                "day": _DAYS,
                "time": "12:00",
                "area": area,
                "data_format": "netcdf",
            }
            jobs.append(("reanalysis-era5-pressure-levels", req, dst))
    return jobs


def _era5_single_jobs(cfg: Config, raw: Path, area: list[float]) -> list[tuple]:
    jobs = []
    for var in cfg.variables.era5_single:
        for year in range(int(cfg.time.start_year), int(cfg.time.end_year) + 1):
            dst = raw / f"era5sl_{var['name']}_{year}.nc"
            req = {
                "product_type": "reanalysis",
                "variable": var["cds"],
                "year": str(year),
                "month": _MONTHS,
                "day": _DAYS,
                "time": "12:00",
                "area": area,
                "data_format": "netcdf",
            }
            jobs.append(("reanalysis-era5-single-levels", req, dst))
    return jobs


def _static_jobs(cfg: Config, raw: Path, area: list[float]) -> list[tuple]:
    jobs = []
    for var in cfg.variables.static:
        dst = raw / f"static_{var['name']}.nc"
        req = {
            "product_type": "reanalysis",
            "variable": var["cds"],
            "year": "2000",
            "month": "01",
            "day": "01",
            "time": "00:00",
            "area": area,
            "data_format": "netcdf",
        }
        jobs.append(("reanalysis-era5-single-levels", req, dst))
    return jobs


# --------------------------------------------------------------------------- #
# ARCO ERA5-Land: stream hourly Zarr, aggregate to daily locally.              #
# --------------------------------------------------------------------------- #
def _open_edh_store(cfg: Config):  # pragma: no cover - needs network + token
    """Lazily open the DestinE Earth Data Hub ERA5-Land ARCO Zarr store.

    Auth: a token in ``DESTINE_API_TOKEN`` (env) or ``data.destine_token`` (config)
    is injected as URL basic-auth userinfo; otherwise we fall back to ``~/.netrc``
    via fsspec's ``trust_env``. Raises a clear error if neither is configured.
    """
    url = str(cfg.data.get("destine_zarr_url", _EDH_DEFAULT_URL))
    token = os.environ.get("DESTINE_API_TOKEN") or cfg.data.get("destine_token")
    if token:
        url = url.replace("https://", f"https://edh:{token}@", 1)
    try:
        return xr.open_dataset(
            url,
            engine="zarr",
            chunks={},
            storage_options={"client_kwargs": {"trust_env": True}},
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Could not open the DestinE ERA5-Land ARCO Zarr store. Check that "
            "(1) `aiohttp` is installed (`pip install -e \".[data]\"`), (2) a "
            "DestinE token is set via the DESTINE_API_TOKEN env var or a ~/.netrc "
            "entry for api.earthdatahub.destine.eu, and (3) your `zarr` can read "
            "the store (a zarr v3 store needs zarr>=3). "
            f"Underlying error: {str(exc)[:300]}"
        ) from exc


def _daily_total_accumulated(da, timen: str, year: int, stat: str):
    """Daily total of an accumulated ERA5-Land field via de-accumulation.

    ERA5-Land accumulations reset at 00 UTC, so the sample at day *D+1* 00:00 holds
    the complete total for day *D* (the within-day 00:00 sample is the *previous*
    day's carryover, which is why a naive ``.max()`` is wrong). We therefore take the
    midnight samples, drop the leading carryover, and relabel each to the day it
    represents. ``stat == "daily_mean"`` converts the accumulated total to a mean rate
    (e.g. J m-2 day-1 -> W m-2). The window runs to the *following* year's first
    midnight so 31 Dec's total (parked at 1 Jan 00:00) is captured.
    """
    import numpy as np

    sl = da.sel({timen: slice(f"{year}-01-01T00:00", f"{year + 1}-01-01T00:00")})
    is_midnight = sl[timen].dt.hour.values == 0
    mids = sl.isel({timen: np.flatnonzero(is_midnight)})
    totals = mids.isel({timen: slice(1, None)})  # drop the year-01-01 carryover sample
    totals = totals.assign_coords(
        {timen: totals[timen].values - np.timedelta64(1, "D")}  # relabel to the day it totals
    )
    if stat == "daily_mean":
        totals = totals / _SECONDS_PER_DAY
    return totals


def _coord_name(ds, options: tuple[str, ...]) -> str:
    for o in options:
        if o in ds.coords or o in ds.dims:
            return o
    raise KeyError(f"none of {options} found in store coords {tuple(ds.coords)}")


def _ascending_slice(values, lo: float, hi: float, pad: float = 1e-4) -> slice:
    """Return a slice ordered to match the coordinate's storage order (ERA5
    latitude is typically descending, so the slice must be reversed). ``pad``
    (< half a grid cell) widens the bounds so the intended grid endpoints survive
    floating-point noise without pulling in the neighbouring cell."""
    lo, hi = lo - pad, hi + pad
    return slice(hi, lo) if float(values[0]) > float(values[-1]) else slice(lo, hi)


def _snap_to_grid(ds, latn: str, lonn: str):
    """Snap ARCO lat/lon onto the exact 0.1-degree grid (the store carries
    float noise, e.g. 46.0 stored as 46.0000001). This makes ``.sel`` endpoints
    reliable AND makes the output coords byte-identical to the former derived
    files, so ``raw_to_interim`` concatenates old + new years cleanly."""
    import numpy as np

    return ds.assign_coords(
        {
            latn: np.round(ds[latn].values, 5),
            lonn: np.round(ds[lonn].values, 5),
        }
    )


def download_era5_land(cfg: Config) -> list[Path]:  # pragma: no cover - needs network
    """ERA5-Land daily statistics via the DestinE ARCO Zarr store.

    Streams hourly data for the Caucasus box, applies the per-variable ``stat`` as
    a daily resample, and writes one ``era5land_<name>_<year>.nc`` per variable-year
    (idempotent / resumable). Output schema matches the former derived-product files
    (one data variable named with the ECMWF short name), so ``raw_to_interim`` is
    unchanged. Set ``data.era5_land_source: cds`` to fall back to the old derived path.
    """
    if str(cfg.data.get("era5_land_source", "destine")).lower() == "cds":
        raw = cfg.data_path("raw_dir")
        return _run_jobs(cfg, _era5_land_jobs(cfg, raw, list(cfg.domain.cds_area)))
    return _download_era5_land_arco(cfg)


def _download_era5_land_arco(cfg: Config) -> list[Path]:  # pragma: no cover - network
    raw = cfg.data_path("raw_dir")
    dom = cfg.domain
    years = range(int(cfg.time.start_year), int(cfg.time.end_year) + 1)

    # Plan targets first so a fully-cached run never opens the remote store.
    plan: list[tuple] = []  # (var, short, reduce, year, dst)
    for var in cfg.variables.era5_land:
        short = var.get("short") or _EDH_SHORTNAME.get(var["cds"])
        if not short:
            raise KeyError(
                f"No ARCO short name for CDS variable {var['cds']!r}; add it to "
                "_EDH_SHORTNAME or set a `short:` key on this config variable."
            )
        reduce = _STAT_TO_REDUCE[var["stat"]]
        for year in years:
            plan.append((var, short, reduce, year, raw / f"era5land_{var['name']}_{year}.nc"))

    pending = [p for p in plan if not p[4].exists()]
    present = len(plan) - len(pending)
    if present:
        logger.info("%d/%d ERA5-Land targets already present, skipping.", present, len(plan))
    if not pending:
        logger.info("All %d ERA5-Land targets present; not opening ARCO store.", len(plan))
        return [p[4] for p in plan]

    logger.info(
        "Streaming %d ERA5-Land variable-years from DestinE ARCO Zarr (box "
        "lat %.1f..%.1f, lon %.1f..%.1f).",
        len(pending), dom.lat_min, dom.lat_max, dom.lon_min, dom.lon_max,
    )
    ds = _open_edh_store(cfg)
    latn = _coord_name(ds, ("latitude", "lat"))
    lonn = _coord_name(ds, ("longitude", "lon"))
    timen = _coord_name(ds, ("valid_time", "time"))
    ds = _snap_to_grid(ds, latn, lonn)
    lat_sl = _ascending_slice(ds[latn].values, dom.lat_min, dom.lat_max)
    lon_sl = _ascending_slice(ds[lonn].values, dom.lon_min, dom.lon_max)
    box = ds.sel({latn: lat_sl, lonn: lon_sl})

    failed: list[str] = []
    done = 0
    for var, short, reduce, year, dst in pending:
        if short not in box:
            logger.error("Variable %s (%s) not in ARCO store; skipping.", var["name"], short)
            failed.append(dst.name)
            continue
        try:
            if short in _ACCUMULATED:
                daily = _daily_total_accumulated(box[short], timen, year, var["stat"])
            else:
                da = box[short].sel({timen: slice(f"{year}-01-01", f"{year}-12-31T23:00")})
                daily = getattr(da.resample({timen: "1D"}), reduce)()
            # normalise ERA5-Land conventions to the pipeline contract (see constants)
            if short in _SIGN_FLIP_TO_POSITIVE:
                daily = -daily
            if short in _ACCUM_TO_MEAN_FLUX:
                daily = daily / _SECONDS_PER_DAY
            daily.name = short
            daily = daily.reset_coords(drop=True)  # drop stray scalar coords (surface, number, ...)
            daily.load()  # transfer just this box-year slice
            tmp = dst.with_suffix(".nc.part")
            daily.to_netcdf(tmp)
            tmp.replace(dst)  # atomic: a partial file never looks "present"
            done += 1
            logger.info("Downloaded %d/%d: %s (%s daily %s)",
                        done, len(pending), dst.name, short, reduce)
        except Exception as exc:  # noqa: BLE001
            logger.error("ARCO read failed for %s: %s", dst.name, str(exc)[:200])
            failed.append(dst.name)

    logger.info("ERA5-Land ARCO download finished: %d succeeded, %d failed.", done, len(failed))
    if failed:
        raise RuntimeError(
            f"{len(failed)} ERA5-Land variable-year(s) failed; see logs. Re-run to "
            "retry (completed files are skipped)."
        )
    return [p[4] for p in plan]


# --------------------------------------------------------------------------- #
# Concurrent submit / poll / download engine.                                  #
# --------------------------------------------------------------------------- #
def _run_jobs(cfg: Config, jobs: list[tuple]) -> list[Path]:  # pragma: no cover - needs network
    """Submit jobs asynchronously, keep ``cds_max_concurrent`` in flight, and
    download each result as soon as it is ready.

    ``jobs`` is a list of ``(collection_id, request, dst_path)``.  Jobs whose
    target file already exists are skipped (idempotent / resumable).
    """
    max_inflight = int(cfg.data.get("cds_max_concurrent", 12))
    poll = float(cfg.data.get("cds_poll_seconds", 20))

    pending = [(c, r, d) for (c, r, d) in jobs if not d.exists()]
    done = [d for (_, _, d) in jobs if d.exists()]
    if done:
        logger.info("%d/%d targets already present, skipping.", len(done), len(jobs))
    if not pending:
        logger.info("Nothing to download; all %d targets present.", len(jobs))
        return [d for (_, _, d) in jobs]

    client = _client(wait=False)
    inflight: list = []  # list of (Remote, dst, coll, req) — Remote is unhashable, can't be a dict key
    total = len(pending)
    submitted = 0
    completed = 0
    failed: list[tuple] = []
    retried: set = set()  # dst names retried at least once (for logging)
    retry_counts: dict[str, int] = {}  # how many times each job has been re-queued
    _MAX_JOB_RETRIES = 2          # give up after this many re-queue attempts per job
    consecutive_rejections = 0    # circuit-breaker: abort if service is persistently down

    logger.info(
        "Starting concurrent CDS download: %d jobs, max %d in flight, poll %.0fs.",
        total,
        max_inflight,
        poll,
    )

    while pending or inflight:
        # ---- fill the in-flight pool ----
        while pending and len(inflight) < max_inflight:
            coll, req, dst = pending[0]
            try:
                remote = client.retrieve(coll, req)  # async: returns a Remote handle
            except Exception as exc:  # noqa: BLE001
                msg = str(exc).lower()
                if any(k in msg for k in _RETRYABLE_SUBMIT):
                    # Queue/rate limit: stop filling, let in-flight drain, retry later.
                    logger.info("Submit throttled (%s); will retry after poll.", type(exc).__name__)
                    break
                # Non-retryable bad request for this job: log and drop it.
                logger.error("Submit failed for %s -> %s: %s", coll, dst.name, str(exc)[:200])
                pending.pop(0)
                failed.append((coll, dst))
                continue
            pending.pop(0)
            inflight.append((remote, dst, coll, req))
            submitted += 1
            logger.info("Submitted %d/%d: %s (%s)", submitted, total, dst.name, getattr(remote, "request_id", "?"))

        # ---- poll in-flight jobs ----
        ready_any = False
        still: list = []
        for remote, dst, coll, req in inflight:
            try:
                status = str(remote.status)
            except Exception as exc:  # noqa: BLE001 - transient API hiccup; retry next loop
                logger.debug("status() hiccup for %s: %s", dst.name, str(exc)[:120])
                still.append((remote, dst, coll, req))
                continue
            if status in ("successful", "completed"):
                try:
                    remote.download(str(dst))
                    completed += 1
                    ready_any = True
                    logger.info("Downloaded %d/%d: %s", completed, total, dst.name)
                except Exception as exc:  # noqa: BLE001
                    logger.error("Download failed for %s: %s", dst.name, str(exc)[:200])
                    failed.append((coll, dst))
            elif status in ("failed", "rejected", "dismissed", "deleted"):
                err = ""
                try:
                    err = str(remote.error() or "")[:400]
                except Exception:  # noqa: BLE001
                    pass
                if not err:
                    # remote.error() is empty — fetch the /results endpoint for the real reason.
                    try:
                        import json as _json
                        job_url = getattr(remote, "url", "").rstrip("/") + "/results"
                        headers = getattr(remote, "headers", {})
                        req_obj = urllib.request.Request(job_url, headers=headers)
                        try:
                            with urllib.request.urlopen(req_obj, timeout=10) as resp:
                                body = _json.loads(resp.read())
                            err_val = (body.get("error") or body.get("message")
                                       or body.get("detail") or body.get("log") or body)
                            err = str(err_val)[:400]
                        except Exception as http_exc:  # noqa: BLE001 — 4xx carries the message
                            # urllib.error.HTTPError has a .read() with the JSON body.
                            read_fn = getattr(http_exc, "read", None)
                            if callable(read_fn):
                                try:
                                    body = _json.loads(read_fn())
                                    err_val = (body.get("error") or body.get("message")
                                               or body.get("detail") or body.get("log") or body)
                                    err = str(err_val)[:400]
                                except Exception:  # noqa: BLE001
                                    err = str(http_exc)[:400]
                            else:
                                err = str(http_exc)[:400]
                    except Exception as _e:  # noqa: BLE001
                        err = f"(could not fetch results: {_e})"
                err_lower = err.lower()
                if any(k in err_lower for k in _RETRYABLE_JOB):
                    # Transient queue-limit rejection — re-queue if under retry cap.
                    n = retry_counts.get(dst.name, 0) + 1
                    retry_counts[dst.name] = n
                    consecutive_rejections += 1
                    if n > _MAX_JOB_RETRIES:
                        logger.error(
                            "Max retries (%d) exceeded for %s — dataset may be temporarily "
                            "unavailable. Marking as failed.", _MAX_JOB_RETRIES, dst.name,
                        )
                        failed.append((coll, dst))
                    elif consecutive_rejections >= max_inflight * 3:
                        raise RuntimeError(
                            f"{consecutive_rejections} consecutive queue-limit rejections. "
                            "The derived-era5-land-daily-statistics service appears to be "
                            "temporarily unavailable. Stop here and retry later — all "
                            "completed files will be skipped on the next run."
                        )
                    else:
                        if dst.name not in retried:
                            retried.add(dst.name)
                            logger.warning(
                                "Queue-limit rejection for %s; re-queuing (attempt %d/%d, "
                                "backoff %.0fs). Reason: %s",
                                dst.name, n, _MAX_JOB_RETRIES, poll * 3, err[:120],
                            )
                        pending.append((coll, req, dst))  # push to back of queue
                        time.sleep(poll * 3)  # back off before next submission attempt
                else:
                    consecutive_rejections = 0  # non-queue-limit failure; reset circuit-breaker
                    logger.error("Job %s for %s: %s", status, dst.name, err)
                    failed.append((coll, dst))
            else:
                still.append((remote, dst, coll, req))
        inflight = still

        # ---- wait before next poll unless we just freed slots and have work ----
        if inflight and not (ready_any and pending):
            time.sleep(poll)

    logger.info("Concurrent download finished: %d succeeded, %d failed.", completed, len(failed))
    if failed:
        for coll, dst in failed:
            logger.warning("FAILED: %s -> %s", coll, dst.name)
        raise RuntimeError(
            f"{len(failed)} CDS job(s) failed; see logs. Re-run notebook 01 to retry "
            "(completed files are skipped)."
        )
    return [d for (_, _, d) in jobs]


# --------------------------------------------------------------------------- #
# Public dataset-level entry points (kept for API compatibility).              #
# --------------------------------------------------------------------------- #
def download_era5_pressure(cfg: Config) -> list[Path]:  # pragma: no cover - needs network
    """ERA5 pressure-level daily-mean synoptic fields, one async job per variable-year."""
    raw = cfg.data_path("raw_dir")
    return _run_jobs(cfg, _era5_pressure_jobs(cfg, raw, list(cfg.domain.cds_area)))


def download_era5_single(cfg: Config) -> list[Path]:  # pragma: no cover - needs network
    """ERA5 single-level synoptic context fields, one async job per variable-year."""
    raw = cfg.data_path("raw_dir")
    return _run_jobs(cfg, _era5_single_jobs(cfg, raw, list(cfg.domain.cds_area)))


def download_statics(cfg: Config) -> list[Path]:  # pragma: no cover - needs network
    """Time-invariant ERA5 statics: surface geopotency (orography) + land-sea mask."""
    raw = cfg.data_path("raw_dir")
    return _run_jobs(cfg, _static_jobs(cfg, raw, list(cfg.domain.cds_area)))


def download_all(cfg: Config) -> None:  # pragma: no cover - needs network
    """Acquire all reanalysis inputs.

    ERA5-Land is streamed from the DestinE ARCO Zarr store (no CDS queue). The
    non-derived ERA5 pressure/single/static collections are pooled into one
    concurrent CDS run so their server-side queue waits overlap."""
    raw = cfg.data_path("raw_dir")
    area = list(cfg.domain.cds_area)
    download_era5_land(cfg)  # ARCO Zarr (or CDS derived if data.era5_land_source == 'cds')
    jobs = (
        _era5_pressure_jobs(cfg, raw, area)
        + _era5_single_jobs(cfg, raw, area)
        + _static_jobs(cfg, raw, area)
    )
    _run_jobs(cfg, jobs)
    logger.info("All CDS downloads complete.")


def raw_to_interim(cfg: Config) -> None:  # pragma: no cover - needs raw files
    """Concatenate per-year raw NetCDF into one interim NetCDF per internal name,
    standardising coordinate names to (time, lat, lon)."""
    raw = cfg.data_path("raw_dir")
    interim = cfg.data_path("interim_dir")

    def _concat(prefix: str, name: str):
        files = sorted(raw.glob(f"{prefix}_{name}_*.nc"))
        if not files:
            logger.warning("No raw files found for %s %s", prefix, name)
            return
        da = xr.open_mfdataset(files, combine="by_coords")
        da = _standardise_coords(da)
        da.to_netcdf(interim / f"{name}.nc")

    for var in cfg.variables.era5_land:
        _concat("era5land", var["name"])
    for var in cfg.variables.era5_pressure:
        _concat("era5pl", var["name"])
    for var in cfg.variables.era5_single:
        _concat("era5sl", var["name"])
    for var in cfg.variables.static:
        f = raw / f"static_{var['name']}.nc"
        if f.exists():
            _standardise_coords(xr.open_dataset(f)).to_netcdf(interim / f"{var['name']}.nc")


def _standardise_coords(ds):  # pragma: no cover
    rename = {}
    if "latitude" in ds.coords:
        rename["latitude"] = "lat"
    if "longitude" in ds.coords:
        rename["longitude"] = "lon"
    if "valid_time" in ds.coords:
        rename["valid_time"] = "time"
    return ds.rename(rename)
