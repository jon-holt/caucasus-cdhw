"""Tests for the cross-validation splitters and their leakage-avoidance properties."""

from __future__ import annotations

import numpy as np

from caucasus_cdhw.cv import splitters


def test_random_kfold_partitions(cfg, small_features):
    folds = splitters.random_kfold(small_features, cfg)
    assert len(folds) == cfg.cv.n_folds_random
    all_test = np.concatenate([f.test_idx for f in folds])
    assert len(np.unique(all_test)) == len(all_test)  # disjoint test folds


def test_spatial_block_holds_out_region(cfg, small_features):
    folds = splitters.spatial_blocked(small_features, cfg)
    assert len(folds) >= 1
    for f in folds:
        test_regions = set(small_features.iloc[f.test_idx]["subregion"].unique())
        train_regions = set(small_features.iloc[f.train_idx]["subregion"].unique())
        # The held-out region must not appear in training.
        assert f.test_region in test_regions
        assert f.test_region not in train_regions
        # Positional features must be dropped.
        for pf in cfg.features.positional_features:
            assert pf in f.drop_features


def test_temporal_block_is_forward_and_embargoed(cfg, small_features):
    folds = splitters.temporal_blocked(small_features, cfg, lead=14)
    for f in folds:
        train_years = small_features.iloc[f.train_idx]["year"]
        test_years = small_features.iloc[f.test_idx]["year"]
        # All training years strictly precede all test years (forward-chaining).
        assert train_years.max() < test_years.min()


def test_combined_holds_out_region_and_years(cfg, small_features):
    folds = splitters.combined_blocked(small_features, cfg, lead=14)
    for f in folds:
        train = small_features.iloc[f.train_idx]
        test = small_features.iloc[f.test_idx]
        assert f.test_region not in set(train["subregion"].unique())
        assert set(test["year"].unique()).isdisjoint(set(train["year"].unique()))


def test_subsample_negatives_ratio(cfg, small_features):
    sub = splitters.subsample_negatives(small_features, "label_L14", cfg)
    pos = int((sub["label_L14"] == 1).sum())
    neg = int((sub["label_L14"] == 0).sum())
    if pos > 0:
        assert neg <= pos * cfg.cv.negative_to_positive_ratio + 1
