"""Fold-wise training orchestration (Section 8).

For each CV fold the training pipeline:

1. subsamples negatives on the *training* rows only (Section 7.5) and caps the row
   count for tractable compute;
2. carves a held-out calibration slice from the training fold (Section 9);
3. fits each learner on the calibration-core, predicts the test fold (raw probs),
   and fits isotonic + sigmoid calibrators on the calibration slice;
4. records, per test row, the true label, raw and calibrated probabilities, the
   stack's base-learner probabilities (for ensemble spread) and metadata.

The mandatory baselines (climatology, persistence) are fit on the full training
fold and predicted on the test fold alongside the learners.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from caucasus_cdhw.calibration.calibrators import fit_calibrator
from caucasus_cdhw.config import Config
from caucasus_cdhw.cv import splitters
from caucasus_cdhw.cv.splitters import Fold
from caucasus_cdhw.models import baselines, learners
from caucasus_cdhw.models.stack import StackingEnsemble
from caucasus_cdhw.utils.logging import get_logger

logger = get_logger(__name__)

_META_OUT = ["cell_id", "time", "year", "subregion", "season", "elevation_band", "lat", "lon"]


def _cap_rows(df: pd.DataFrame, label_col: str, cap: int, seed: int) -> pd.DataFrame:
    """Cap the row count while preserving the positive:negative ratio.

    Negatives have already been subsampled to the configured ratio upstream, so a
    proportional (stratified) draw keeps both classes present and the ratio intact.
    """
    if len(df) <= cap:
        return df
    frac = cap / len(df)
    capped = df.groupby(label_col, group_keys=False).sample(frac=frac, random_state=seed)
    return capped.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def prepare_fold(df: pd.DataFrame, fold: Fold, label_col: str, feat_cols: list[str],
                 cfg: Config, seed: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Return (train_df, test_df, fold_feature_cols) with subsampling, row cap and
    the spatial positional-feature drop applied."""
    train_df = df.iloc[fold.train_idx]
    test_df = df.iloc[fold.test_idx]
    resolved_seed = int(cfg.project.random_seed) if seed is None else int(seed)
    train_df = splitters.subsample_negatives(train_df, label_col, cfg, seed=resolved_seed)
    train_df = _cap_rows(train_df, label_col, int(cfg.models.max_train_rows), resolved_seed)
    # Random (unbiased) test-row cap: preserves the base rate, bounds compute/IO.
    # NOTE: the test cap uses the base config seed so the same test rows are scored
    # across every multi-seed replicate — otherwise per-seed skill differences
    # would confound seed variance with test-sample variance.
    cap = int(cfg.cv.get("test_sample_cap", 0) or 0)
    if cap and len(test_df) > cap:
        test_df = test_df.sample(n=cap, random_state=int(cfg.project.random_seed))
    fold_feats = [c for c in feat_cols if c not in set(fold.drop_features)]
    return train_df, test_df, fold_feats


def _fit_predict_learner(name, train_df, test_df, feat_cols, label_col, cfg,
                         seed: int | None = None):
    """Fit one learner with an in-fold calibration split; return prob dict."""
    resolved_seed = int(cfg.project.random_seed) if seed is None else int(seed)
    y = train_df[label_col].to_numpy()
    stratify = y if len(np.unique(y)) > 1 else None
    core, calib = train_test_split(
        train_df, test_size=float(cfg.cv.calibration_fraction),
        random_state=resolved_seed, stratify=stratify,
    )
    estimator = learners.make(name, cfg, seed=resolved_seed)
    estimator.fit(core[feat_cols].to_numpy(), core[label_col].to_numpy())

    raw_test = estimator.predict_proba(test_df[feat_cols].to_numpy())[:, 1]
    raw_calib = estimator.predict_proba(calib[feat_cols].to_numpy())[:, 1]
    y_calib = calib[label_col].to_numpy()

    out = {"y_prob": raw_test}
    if len(np.unique(y_calib)) > 1:
        iso = fit_calibrator(raw_calib, y_calib, "isotonic")
        sig = fit_calibrator(raw_calib, y_calib, "sigmoid")
        out["y_prob_iso"] = iso.transform(raw_test)
        out["y_prob_sig"] = sig.transform(raw_test)
    else:
        out["y_prob_iso"] = raw_test
        out["y_prob_sig"] = raw_test

    if isinstance(estimator, StackingEnsemble):
        base = estimator.base_predictions(test_df[feat_cols].to_numpy())
        for j, bn in enumerate(estimator.base_names_):
            out[f"base_{bn}"] = base[:, j]
    return out, estimator


def run_fold(df, fold, lead, label_col, feat_cols, model_names, cfg,
             seed: int | None = None) -> pd.DataFrame:
    """Train every model on one fold and return a tidy predictions table."""
    train_df, test_df, fold_feats = prepare_fold(df, fold, label_col, feat_cols, cfg,
                                                 seed=seed)
    n_pos = int(test_df[label_col].sum())
    logger.info("  fold %-22s train=%d test=%d test_pos=%d feats=%d",
                fold.name, len(train_df), len(test_df), n_pos, len(fold_feats))

    base = {c: test_df[c].to_numpy() for c in _META_OUT if c in test_df}
    base["y_true"] = test_df[label_col].to_numpy()
    frames = []

    for name in model_names:
        rec = dict(base)
        rec.update({"scheme": fold.scheme, "lead": lead, "model": name, "fold": fold.name})
        if name == "climatology":
            bl = baselines.ClimatologyBaseline().fit(train_df, label_col)
            p = bl.predict_proba(test_df)
            rec.update({"y_prob": p, "y_prob_iso": p, "y_prob_sig": p})
        elif name == "persistence":
            bl = baselines.PersistenceBaseline().fit(train_df, label_col)
            p = bl.predict_proba(test_df)
            rec.update({"y_prob": p, "y_prob_iso": p, "y_prob_sig": p})
        else:
            if train_df[label_col].nunique() < 2:
                logger.warning("  skipping %s on %s: training fold has a single class",
                               name, fold.name)
                continue
            try:
                probs, _ = _fit_predict_learner(name, train_df, test_df, fold_feats,
                                                label_col, cfg, seed=seed)
            except Exception as exc:  # pragma: no cover - keep the matrix running
                logger.warning("  model %s failed on %s: %s", name, fold.name, exc)
                continue
            rec.update(probs)
        frames.append(pd.DataFrame(rec))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_scheme(df, scheme, lead, cfg, model_names=None, seed: int | None = None) -> pd.DataFrame:
    """Run all folds of one CV scheme at one lead time."""
    label_col = f"label_L{lead}"
    from caucasus_cdhw.features.assemble import feature_columns

    feat_cols = feature_columns(df)
    model_names = model_names or (["climatology", "persistence"] + list(cfg.models.active))
    folds = splitters.get_splits(df, scheme, cfg, lead=lead, seed=seed)
    logger.info("Scheme=%s lead=%d: %d folds, models=%s", scheme, lead, len(folds), model_names)
    out = [run_fold(df, f, lead, label_col, feat_cols, model_names, cfg, seed=seed)
           for f in folds]
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def run_experiment(df, schemes, leads, cfg, model_names=None,
                   seed: int | None = None) -> pd.DataFrame:
    """Run the full experiment matrix (schemes × leads); concatenate predictions."""
    frames = []
    for scheme in schemes:
        for lead in leads:
            frames.append(run_scheme(df, scheme, lead, cfg, model_names=model_names, seed=seed))
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_multi_seed_experiment(df, schemes, leads, cfg, seeds, model_names=None,
                              checkpoint_dir: str | Path | None = None) -> pd.DataFrame:
    """Run :func:`run_experiment` once per seed; tag each row with its ``seed``.

    The returned frame is the concatenation of every per-seed experiment matrix
    with an added ``seed`` column, so per-seed metrics can be computed by simply
    grouping on ``seed`` and aggregated to a mean ± seed-SD summary via
    :func:`caucasus_cdhw.eval.reporting.multi_seed_summary`.

    This is the algorithmic-robustness check requested by both peer reviewers
    (§5.5 limitation): a single seed leaves close comparisons — notably ensemble
    vs. persistence under combined blocking — unguarded, and the block bootstrap
    reported alongside it bounds sampling but NOT initialisation variance.

    If ``checkpoint_dir`` is given, each seed's predictions are written to
    ``{checkpoint_dir}/seed_{seed}.parquet`` immediately after that seed
    completes, and any seed whose file already exists is loaded from disk
    instead of re-run. This lets the multi-seed matrix resume after a crash
    without redoing seeds that already finished.
    """
    ckpt = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt is not None:
        ckpt.mkdir(parents=True, exist_ok=True)

    frames = []
    for s in seeds:
        s = int(s)
        seed_path = ckpt / f"seed_{s}.parquet" if ckpt is not None else None
        if seed_path is not None and seed_path.exists():
            logger.info("Multi-seed run: seed=%d already checkpointed, loading %s",
                        s, seed_path)
            frames.append(pd.read_parquet(seed_path))
            continue
        logger.info("Multi-seed run: seed=%d (schemes=%s leads=%s models=%s)",
                    s, schemes, leads, model_names)
        preds = run_experiment(df, schemes, leads, cfg, model_names=model_names, seed=s)
        if len(preds):
            preds = preds.assign(seed=s)
            if seed_path is not None:
                preds.to_parquet(seed_path, index=False)
                logger.info("Multi-seed run: seed=%d checkpointed to %s", s, seed_path)
            frames.append(preds)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fit_single(name: str, train_df: pd.DataFrame, feat_cols: list[str], label_col: str,
               cfg: Config, subsample: bool = True, seed: int | None = None):
    """Fit one learner on a (optionally subsampled, capped) training set — used by the
    SHAP/interpretability notebooks to obtain a single fitted model."""
    resolved_seed = int(cfg.project.random_seed) if seed is None else int(seed)
    if subsample:
        train_df = splitters.subsample_negatives(train_df, label_col, cfg, seed=resolved_seed)
    train_df = _cap_rows(train_df, label_col, int(cfg.models.max_train_rows), resolved_seed)
    estimator = learners.make(name, cfg, seed=resolved_seed)
    estimator.fit(train_df[feat_cols].to_numpy(), train_df[label_col].to_numpy())
    return estimator
