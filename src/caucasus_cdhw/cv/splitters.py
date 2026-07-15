"""The four cross-validation splitters (Section 7.1–7.4)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from caucasus_cdhw.config import Config


@dataclass
class Fold:
    """One train/test partition.

    ``drop_features`` lists positional columns to remove from the model under
    spatial schemes (Section 7.3). ``test_region``/``test_years`` document what is
    held out.
    """

    scheme: str
    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    drop_features: list[str] = field(default_factory=list)
    test_region: str | None = None
    test_years: tuple[int, ...] | None = None


def _embargo_days(cfg: Config, lead: int | None) -> int:
    lead = lead if lead is not None else max(cfg.project.lead_times)
    return int(lead) + int(cfg.cv.temporal_embargo_extra_days)


def random_kfold(df: pd.DataFrame, cfg: Config, seed: int | None = None) -> list[Fold]:
    """Splitter A — naive random k-fold (deliberately leaks; quantifies inflation).

    ``seed`` overrides ``cfg.project.random_seed`` (used by the multi-seed
    robustness run so different seeds produce genuinely different fold splits).
    """
    from sklearn.model_selection import KFold

    n = int(cfg.cv.n_folds_random)
    resolved = int(cfg.project.random_seed) if seed is None else int(seed)
    kf = KFold(n_splits=n, shuffle=True, random_state=resolved)
    idx = np.arange(len(df))
    folds = []
    for i, (tr, te) in enumerate(kf.split(idx)):
        folds.append(Fold("random", f"random_fold{i}", tr, te))
    return folds


def temporal_blocked(df: pd.DataFrame, cfg: Config, lead: int | None = None) -> list[Fold]:
    """Splitter B — forward-chaining temporal blocks with an embargo gap
    (Section 7.2). Train on earlier years, test on a later year-block; remove
    train rows within ``lead + 30`` days of the test block start."""
    years = np.sort(df["year"].unique())
    n = min(int(cfg.cv.n_folds_temporal), len(years))
    blocks = np.array_split(years, n)
    embargo = pd.Timedelta(days=_embargo_days(cfg, lead))
    times = pd.DatetimeIndex(df["time"].values)
    folds = []
    for i in range(1, len(blocks)):
        test_years = set(blocks[i].tolist())
        train_years = set(np.concatenate(blocks[:i]).tolist())
        test_mask = df["year"].isin(test_years).to_numpy()
        test_start = times[test_mask].min()
        train_mask = df["year"].isin(train_years).to_numpy() & (times < (test_start - embargo))
        folds.append(
            Fold("temporal", f"temporal_fold{i}", np.where(train_mask)[0],
                 np.where(test_mask)[0], test_years=tuple(sorted(test_years)))
        )
    return folds


def spatial_blocked(df: pd.DataFrame, cfg: Config) -> list[Fold]:
    """Splitter C — leave-region-out (Section 7.3). Positional features dropped."""
    drop = list(cfg.features.positional_features)
    folds = []
    for region in cfg.subregions.names:
        test_mask = (df["subregion"] == region).to_numpy()
        if test_mask.sum() == 0:
            continue
        train_mask = ~test_mask
        folds.append(
            Fold("spatial", f"spatial_{region}", np.where(train_mask)[0],
                 np.where(test_mask)[0], drop_features=drop, test_region=region)
        )
    return folds


def combined_blocked(df: pd.DataFrame, cfg: Config, lead: int | None = None,
                     year_block_fraction: float = 0.3) -> list[Fold]:
    """Combined spatiotemporal block (Section 7.4) — the conservative headline.

    Hold out one sub-region AND the most recent year-block simultaneously; train on
    the other regions in the earlier years (both dimensions excluded), with a
    temporal embargo. One fold per sub-region."""
    drop = list(cfg.features.positional_features)
    years = np.sort(df["year"].unique())
    n_hold = max(1, int(round(len(years) * year_block_fraction)))
    test_years = set(years[-n_hold:].tolist())
    train_years = set(years[:-n_hold].tolist())
    embargo = pd.Timedelta(days=_embargo_days(cfg, lead))
    times = pd.DatetimeIndex(df["time"].values)
    test_start = times[df["year"].isin(test_years).to_numpy()].min()

    folds = []
    for region in cfg.subregions.names:
        in_region = (df["subregion"] == region).to_numpy()
        test_mask = in_region & df["year"].isin(test_years).to_numpy()
        if test_mask.sum() == 0:
            continue
        train_mask = (
            (~in_region)
            & df["year"].isin(train_years).to_numpy()
            & (times < (test_start - embargo))
        )
        folds.append(
            Fold("combined", f"combined_{region}", np.where(train_mask)[0],
                 np.where(test_mask)[0], drop_features=drop, test_region=region,
                 test_years=tuple(sorted(test_years)))
        )
    return folds


def get_splits(df: pd.DataFrame, scheme: str, cfg: Config, lead: int | None = None,
               seed: int | None = None) -> list[Fold]:
    """Dispatch to the requested splitter by name.

    ``seed`` is only consumed by the random splitter — the blocked splitters are
    deterministic given the data and lead, and MUST stay that way so different
    seeds compare like-for-like.
    """
    if scheme == "random":
        return random_kfold(df, cfg, seed=seed)
    if scheme == "temporal":
        return temporal_blocked(df, cfg, lead=lead)
    if scheme == "spatial":
        return spatial_blocked(df, cfg)
    if scheme == "combined":
        return combined_blocked(df, cfg, lead=lead)
    raise ValueError(f"Unknown CV scheme: {scheme!r}")


def subsample_negatives(df: pd.DataFrame, label_col: str, cfg: Config,
                        seed: int | None = None) -> pd.DataFrame:
    """Subsample negatives to the configured positive:negative ratio (Section 7.5).

    Applied to *training* rows only — never across the train/test boundary."""
    ratio = float(cfg.cv.negative_to_positive_ratio)
    seed = int(cfg.project.random_seed) if seed is None else seed
    pos = df[df[label_col] == 1]
    neg = df[df[label_col] == 0]
    n_keep = min(len(neg), int(len(pos) * ratio))
    if n_keep < len(neg) and len(pos) > 0:
        neg = neg.sample(n=n_keep, random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
