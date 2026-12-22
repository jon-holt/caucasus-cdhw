"""Multi-seed algorithmic-robustness plumbing (reviewer response).

Both peer reviewers required a multi-seed robustness check so that headline
BSS/PR-AUC values are reported as mean ± seed-SD rather than resting on a
single, potentially unlucky initialisation. These tests confirm that:

1. the seed override actually flows through the training pipeline (different
   seeds produce different stack predictions on the SAME test rows);
2. deterministic baselines (climatology, persistence) are seed-invariant on
   the deterministic (non-random) CV schemes — a sanity check that we are not
   accidentally reshuffling the test set;
3. :func:`multi_seed_summary` returns the expected mean/std columns.
"""

from __future__ import annotations

import numpy as np
import pytest

from caucasus_cdhw.eval.reporting import multi_seed_summary, skill_by_seed
from caucasus_cdhw.models import train


@pytest.fixture(scope="module")
def multi_seed_predictions(cfg, small_features):
    # Two seeds are enough to verify the plumbing; the notebook uses five.
    seeds = [123, 987]
    preds = train.run_multi_seed_experiment(
        small_features, schemes=["spatial"], leads=[cfg.project.primary_lead_time],
        cfg=cfg, seeds=seeds,
        model_names=["climatology", "persistence", "xgboost"],
    )
    return preds


def test_run_multi_seed_experiment_tags_seed(multi_seed_predictions):
    preds = multi_seed_predictions
    assert "seed" in preds.columns
    assert set(preds["seed"].unique()) == {123, 987}


def test_seed_changes_stochastic_learner_predictions(multi_seed_predictions):
    preds = multi_seed_predictions
    # Align rows across seeds by (fold, cell_id, time), then compare xgboost probs.
    key = ["fold", "cell_id", "time"]
    xgb = preds[preds["model"] == "xgboost"]
    if xgb.empty:  # xgboost may be unavailable on some envs; skip cleanly.
        pytest.skip("xgboost not available in this environment")
    a = xgb[xgb["seed"] == 123].set_index(key)["y_prob"]
    b = xgb[xgb["seed"] == 987].set_index(key)["y_prob"]
    common = a.index.intersection(b.index)
    assert len(common) > 0
    # Different seeds ⇒ at least some predictions must differ; otherwise the
    # seed did not reach the model and the whole robustness check is a no-op.
    assert not np.allclose(a.loc[common].to_numpy(), b.loc[common].to_numpy())


def test_deterministic_baselines_are_seed_invariant(multi_seed_predictions):
    preds = multi_seed_predictions
    # The DETERMINISTIC pieces of the pipeline (fold assignment for non-random
    # schemes and the test rows themselves) must not shift with seed — otherwise
    # per-seed skill differences would confound seed variance with test-sample
    # variance. The baselines' *fitted* predictions must not shift either: they
    # are fitted on the natural (unsubsampled) training rows, so the seed-controlled
    # negative subsampling never reaches them.
    key = ["fold", "cell_id", "time"]
    for model in ("climatology", "persistence"):
        sub = preds[preds["model"] == model]
        for col in ("y_true", "y_prob"):
            a = sub[sub["seed"] == 123].set_index(key)[col]
            b = sub[sub["seed"] == 987].set_index(key)[col]
            common = a.index.intersection(b.index)
            assert len(common) == len(a) == len(b), \
                f"{model}: test rows differ across seeds (leaks into seed variance)"
            np.testing.assert_array_equal(a.loc[common].to_numpy(),
                                          b.loc[common].to_numpy())


def test_multi_seed_summary_columns(multi_seed_predictions):
    per_seed = skill_by_seed(multi_seed_predictions)
    assert "seed" in per_seed.columns
    summary = multi_seed_summary(multi_seed_predictions,
                                 metrics=("bss", "pr_auc"))
    for col in ("bss_mean", "bss_std", "pr_auc_mean", "pr_auc_std", "n_seeds"):
        assert col in summary.columns
    assert (summary["n_seeds"] >= 1).all()
