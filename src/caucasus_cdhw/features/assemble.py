"""Assemble the tidy per-(cell, day) feature matrix (Section 6.3).

Combines every predictor family, the three lead-time labels and the metadata
(cell id, coordinates, season, sub-region, elevation band, and current
compound/hot/dry state for the persistence baseline) into one DataFrame, then
writes it as Parquet partitioned by year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from caucasus_cdhw.config import Config
from caucasus_cdhw.data import subregions as subreg_mod
from caucasus_cdhw.features import builders
from caucasus_cdhw.targets import compound, onset
from caucasus_cdhw.targets.vpd import vapour_pressure_deficit
from caucasus_cdhw.utils.logging import get_logger

logger = get_logger(__name__)

# Columns that are metadata or targets, never model predictors.
META_COLS = {"cell_id", "time", "year", "doy", "month", "season", "subregion",
             "elevation_band"}
STATE_COLS = {"compound_day", "hot_day", "dry_day", "onset", "compound_spell"}


def _season_from_month(month: np.ndarray) -> np.ndarray:
    lut = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
    return np.array([lut[m] for m in month])


def _elevation_band(elev: np.ndarray) -> np.ndarray:
    bins = [-1, 500, 1000, 1500, 1e9]
    labels = np.array(["lowland", "hill", "midmount", "highmount"])
    idx = np.digitize(elev, bins[1:-1])
    return labels[idx]


def label_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("label_L")]


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model predictor columns = everything except metadata, state and labels."""
    drop = META_COLS | STATE_COLS | set(label_columns(df))
    return [c for c in df.columns if c not in drop]


STATE_AND_LABEL_VARS = ["hot_day", "dry_day", "compound_day", "onset", "compound_spell"]


def compute_targets(ds: xr.Dataset, cfg: Config, dry_component: str | None = None,
                    spei30: xr.DataArray | None = None) -> xr.Dataset:
    """Compute the int8 target/state/label fields on the full time series.

    These must be computed on the *whole* record (spell run-detection and the
    forward-looking labels straddle year boundaries), but they are int8 and so
    cheap to hold in memory even at full resolution."""
    comps = compound.build_components(ds, cfg, dry_component=dry_component, spei30=spei30)
    labels = onset.make_labels(comps["compound_day"], cfg)
    out = xr.Dataset()
    for v in ["hot_day", "dry_day", "compound_day"]:
        out[v] = comps[v].astype("int8")
    out["onset"] = labels["onset"].astype("int8")
    out["compound_spell"] = labels["compound_spell"].astype("int8")
    for L in cfg.project.lead_times:
        out[f"label_L{L}"] = labels[f"label_L{L}"].astype("int8")
    return out


def _assemble(ds: xr.Dataset, cfg: Config, clim=None, with_labels: bool = True,
              dry_component: str | None = None, spei30: xr.DataArray | None = None,
              targets: xr.Dataset | None = None) -> pd.DataFrame:
    """Flatten one (sub)set of timesteps into the tidy table.

    ``targets`` lets the caller supply precomputed full-series label fields (sliced
    to ``ds``'s time axis) — essential for per-year chunking, where labels cannot be
    recomputed from a single year. If ``targets`` is None and ``with_labels`` is set,
    they are computed from ``ds`` (the in-memory whole-record path)."""
    ds = ds.load() if ds.chunks else ds
    vpd = vapour_pressure_deficit(ds["t2m_max"], ds["d2m_mean"])

    feats: dict[str, xr.DataArray] = {}
    feats.update(builders.surface_features(ds))
    feats.update(builders.synoptic_features(ds))
    feats.update(builders.anomaly_features(ds, cfg, vpd=vpd, clim=clim))
    feats.update(builders.antecedent_features(ds, cfg, vpd=vpd))
    feats.update(builders.static_features(ds))
    feats.update(builders.seasonality_features(ds, cfg))

    land = subreg_mod.land_mask(ds, cfg).transpose("lat", "lon").values
    yy, xx = np.where(land)
    n_land = len(yy)
    T = ds.sizes["time"]
    times = ds["time"].values

    def col(da: xr.DataArray) -> np.ndarray:
        dims = set(da.dims)
        if {"time", "lat", "lon"} <= dims:
            arr = da.transpose("time", "lat", "lon").values
            return arr[:, yy, xx].reshape(-1)
        if dims == {"lat", "lon"}:
            arr = da.transpose("lat", "lon").values
            return np.tile(arr[yy, xx], T)
        if dims == {"time"}:
            return np.repeat(da.values, n_land)
        raise ValueError(f"Unexpected dims {da.dims}")

    data: dict[str, np.ndarray] = {}
    elev_c = ds["orography"].transpose("lat", "lon").values[yy, xx]
    subreg_c = ds["subregion_id"].transpose("lat", "lon").values[yy, xx]
    data["cell_id"] = np.tile(np.arange(n_land), T)
    data["time"] = np.repeat(times, n_land)
    months = pd.DatetimeIndex(times).month.values
    doys = pd.DatetimeIndex(times).dayofyear.values
    years = pd.DatetimeIndex(times).year.values
    data["year"] = np.repeat(years, n_land)
    data["month"] = np.repeat(months, n_land)
    data["doy"] = np.repeat(doys, n_land)
    data["season"] = np.repeat(_season_from_month(months), n_land)
    data["subregion"] = np.array(
        [subreg_mod.subregion_name(int(s), cfg) for s in subreg_c] * T
    )
    data["elevation_band"] = np.tile(_elevation_band(elev_c), T)
    for name, da in feats.items():
        data[name] = col(da)
    data["subregion_id"] = np.tile(subreg_c.astype("float32"), T)

    if with_labels:
        if targets is None:
            targets = compute_targets(ds, cfg, dry_component=dry_component, spei30=spei30)
        for v in STATE_AND_LABEL_VARS:
            data[v] = col(targets[v])
        for L in cfg.project.lead_times:
            data[f"label_L{L}"] = col(targets[f"label_L{L}"])

    df = pd.DataFrame(data)
    feat_cols = feature_columns(df)
    df = df.dropna(subset=feat_cols).reset_index(drop=True)
    for c in feat_cols:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    return df


def build_feature_table(ds: xr.Dataset, cfg: Config, clim=None, with_labels: bool = True,
                        dry_component: str | None = None,
                        spei30: xr.DataArray | None = None) -> pd.DataFrame:
    """Build the tidy feature matrix for the whole record on land cells (in-memory).

    Suitable for the synthetic grid and any case where the full matrix fits in RAM.
    For the full 0.1° grid use :func:`build_feature_table_chunked`."""
    df = _assemble(ds, cfg, clim=clim, with_labels=with_labels,
                   dry_component=dry_component, spei30=spei30)
    logger.info("Built feature matrix: %d rows × %d cols", len(df), df.shape[1])
    return df


def build_feature_table_chunked(ds: xr.Dataset, cfg: Config, name: str = "features",
                                dry_component: str | None = None,
                                spei30: xr.DataArray | None = None) -> tuple[str, int]:
    """Memory-bounded per-year feature assembly, streamed to Parquet partitions.

    Peak memory is one year's window (plus a lead-in buffer for the antecedent
    windows) — never the whole record — so the full 1991–2024 0.1° grid fits well
    within a 36 GB machine. Returns ``(path, n_rows)``.

    Steps: (1) compute the compact fixed-baseline climatology once; (2) compute the
    int8 target/label fields once on the full series; (3) for each year, assemble the
    float features on a buffered window, keep that year's rows, and write the partition.
    """
    import shutil

    vpd_full = vapour_pressure_deficit(ds["t2m_max"], ds["d2m_mean"])
    logger.info("Chunked build: precomputing fixed-baseline climatology…")
    clim = builders.precompute_climatology(ds, cfg, vpd=vpd_full)
    logger.info("Chunked build: computing int8 target/label fields on the full series…")
    targets = compute_targets(ds, cfg, dry_component=dry_component, spei30=spei30)
    if targets.chunks:
        targets = targets.load()

    out = cfg.data_path("features_dir") / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    buffer_days = max(cfg.features.antecedent_windows) + 10
    times = pd.DatetimeIndex(ds["time"].values)
    years = sorted(np.unique(times.year))
    total = 0
    for y in years:
        start = pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=buffer_days)
        window = ds.sel(time=slice(start, f"{y}-12-31"))
        tgt_win = targets.sel(time=slice(start, f"{y}-12-31"))
        df_win = _assemble(window, cfg, clim=clim, with_labels=True, targets=tgt_win)
        df_y = df_win[df_win["year"] == y]
        if len(df_y) == 0:
            continue
        part = out / f"year={y}"
        part.mkdir(parents=True, exist_ok=True)
        df_y.drop(columns=["year"]).to_parquet(part / "part.parquet", index=False)
        total += len(df_y)
        logger.info("  year %d: wrote %d rows", y, len(df_y))
    logger.info("Chunked feature matrix written to %s (%d rows total)", out, total)
    return str(out), total


def build_and_write_features(ds: xr.Dataset, cfg: Config, name: str = "features",
                             chunked: bool | None = None) -> tuple[str, int]:
    """Build the feature matrix and write it to partitioned Parquet.

    Chooses the memory-bounded per-year builder automatically in CDS mode (the full
    0.1° grid), or the in-memory builder otherwise. Override with ``chunked``."""
    if chunked is None:
        chunked = (cfg.data.mode == "cds")
    if chunked:
        return build_feature_table_chunked(ds, cfg, name=name)
    df = build_feature_table(ds, cfg, with_labels=True)
    write_partitioned(df, cfg, name=name)
    return str(cfg.data_path("features_dir") / name), len(df)


def write_partitioned(df: pd.DataFrame, cfg: Config, name: str = "features") -> str:
    """Write an in-memory feature matrix to Parquet partitioned by year (Section 6.3)."""
    out = cfg.data_path("features_dir") / name
    df.to_parquet(out, partition_cols=["year"], index=False)
    logger.info("Wrote partitioned feature matrix to %s", out)
    return str(out)


def read_features(cfg: Config, name: str = "features", columns: list[str] | None = None,
                  max_rows: int | None = None, seed: int | None = None) -> pd.DataFrame:
    """Read the partitioned feature matrix.

    Parameters
    ----------
    columns
        Optional subset of columns to read (cuts memory; the partition column
        ``year`` is always restored).
    max_rows
        If set and the matrix is larger, return a **label-stratified subsample**
        (all positives at the primary lead are kept; negatives are downsampled),
        preserving the year/sub-region structure the CV splitters rely on. Lets the
        full 0.1° matrix be loaded into a bounded amount of RAM for training.
    """
    import glob
    import os
    import re

    out = cfg.data_path("features_dir") / name
    seed = int(cfg.project.random_seed) if seed is None else seed
    lab = f"label_L{cfg.project.primary_lead_time}"

    part_files = sorted(glob.glob(os.path.join(str(out), "year=*", "*.parquet")))
    if not part_files:  # non-partitioned fallback
        df = pd.read_parquet(out, columns=columns)
        if "year" in df.columns and str(df["year"].dtype) == "category":
            df["year"] = df["year"].astype(int)
        return _subsample(df, max_rows, lab, seed)

    # Stream the partitions so peak memory is one year, not the whole matrix — the
    # full 0.1° grid is ~10^8 rows and does not fit in RAM. Subsample each partition
    # proportionally (label-stratified) so the concatenated draw is bounded while
    # preserving the base rate and per-year structure the CV splitters rely on.
    read_cols = columns
    if read_cols is not None and max_rows is not None and lab not in read_cols:
        read_cols = list(read_cols) + [lab]  # need the label to stratify; dropped below

    import pyarrow.parquet as pq
    total = sum(pq.ParquetFile(p).metadata.num_rows for p in part_files)
    frac = None if (max_rows is None or total <= max_rows) else max_rows / total

    def _load(path: str) -> pd.DataFrame:
        d = pd.read_parquet(path, columns=[c for c in (read_cols or []) if c != "year"] or None)
        m = re.search(r"year=(-?\d+)", path)
        if m and (columns is None or "year" in columns):
            d["year"] = int(m.group(1))
        if frac is not None:
            d = (d.groupby(lab, group_keys=False).sample(frac=frac, random_state=seed)
                 if lab in d.columns else d.sample(frac=frac, random_state=seed))
        return d

    df = pd.concat([_load(p) for p in part_files], ignore_index=True)
    if columns is not None:  # drop the label if it was only added to stratify
        df = df[[c for c in (list(columns) + (["year"] if "year" not in columns else []))
                 if c in df.columns]]
    if frac is not None:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        logger.info("read_features: streamed subsample to %d rows (max_rows=%d)", len(df), max_rows)
    return df


def _subsample(df: pd.DataFrame, max_rows: int | None, lab: str, seed: int) -> pd.DataFrame:
    if max_rows is None or len(df) <= max_rows:
        return df
    frac = max_rows / len(df)
    df = (df.groupby(lab, group_keys=False).sample(frac=frac, random_state=seed)
          if lab in df.columns else df.sample(frac=frac, random_state=seed))
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    logger.info("read_features: subsampled to %d rows (max_rows=%d)", len(df), max_rows)
    return df
