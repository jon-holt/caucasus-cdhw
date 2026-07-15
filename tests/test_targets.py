"""Tests for target construction: run logic, onset and labels."""

from __future__ import annotations

import numpy as np
import xarray as xr

from caucasus_cdhw.targets.compound import maximal_run_membership
from caucasus_cdhw.targets import onset


def test_maximal_run_membership_basic():
    b = np.array([0, 1, 1, 1, 0, 1, 1, 0, 1], dtype=bool).reshape(-1, 1)
    # runs: len-3 (idx1-3), len-2 (idx5-6), len-1 (idx8)
    out = maximal_run_membership(b, 3).ravel()
    expected = np.array([0, 1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    assert np.array_equal(out, expected)


def test_maximal_run_membership_all_true():
    b = np.ones((5, 2), dtype=bool)
    assert maximal_run_membership(b, 3).all()


def _toy_compound(seq):
    arr = np.array(seq, dtype="int8").reshape(-1, 1, 1)
    time = np.arange(len(seq))
    return xr.DataArray(arr, dims=("time", "lat", "lon"),
                        coords={"time": time, "lat": [0.0], "lon": [0.0]})


def test_onset_detection(cfg):
    # compound days: a spell of 4 starting at index 2.
    comp = _toy_compound([0, 0, 1, 1, 1, 1, 0, 0])
    ons = onset.onset_days(comp, cfg).values.ravel()
    assert ons[2] and ons.sum() == 1


def test_forward_window_label(cfg):
    comp = _toy_compound([0, 0, 1, 1, 1, 0, 0, 0])
    ons = onset.onset_days(comp, cfg)
    label = onset.forward_window_any(ons, lead=3).values.ravel()
    # onset at index 2 → base days t in [-1..1] i.e. indices where t+1..t+3 covers 2.
    # base day 0 (covers 1..3) and base day 1 (covers 2..4) → label 1; base day 2 onward 0.
    assert label[0] == 1 and label[1] == 1 and label[2] == 0


def test_climatology_threshold_shape(cfg, small_dataset):
    from caucasus_cdhw.targets import climatology

    t90 = climatology.calendar_day_threshold(
        small_dataset["t2m_max"], (cfg.time.baseline_start, cfg.time.baseline_end), 15, 90)
    assert t90.shape == small_dataset["t2m_max"].shape
    # T90 should be below the maximum and generally above the mean.
    assert float(t90.mean()) < float(small_dataset["t2m_max"].max())
