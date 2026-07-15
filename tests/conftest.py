"""Shared pytest fixtures.

A deliberately tiny synthetic dataset (coarse grid, short record) keeps the test
suite fast while exercising the full code path.
"""

from __future__ import annotations

import pytest

from caucasus_cdhw.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def small_dataset(cfg):
    """Small synthetic dataset with sub-regions attached."""
    from caucasus_cdhw.data import subregions
    from caucasus_cdhw.data.synthetic import generate_synthetic_dataset

    ds = generate_synthetic_dataset(cfg)
    # Trim to a few years to keep tests fast.
    ds = ds.isel(time=slice(0, 365 * 4))
    return subregions.attach_subregions(ds, cfg)


@pytest.fixture(scope="session")
def small_features(cfg, small_dataset):
    from caucasus_cdhw.features import assemble

    return assemble.build_feature_table(small_dataset, cfg, with_labels=True)
