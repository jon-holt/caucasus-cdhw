"""The explicit leakage-firewall test (Section 16).

This is the most important test in the suite: it fails if any feature column
references a date in the forecast window [t+1, t+L], or if any predictor is
derived from the event's own label/intensity/duration. Encoding the firewall as
a test is what makes the leakage guard discipline-independent.
"""

from __future__ import annotations

from caucasus_cdhw.features.assemble import feature_columns
from caucasus_cdhw.targets.leakage import (
    check_columns_not_target_derived,
    run_firewall_checks,
)


def test_no_target_derived_feature_names(cfg, small_features):
    """No predictor name may contain a target-derived token."""
    offenders = check_columns_not_target_derived(feature_columns(small_features))
    assert offenders == [], f"Target-derived feature columns detected: {offenders}"


def test_features_invariant_to_future(cfg, small_dataset):
    """Perturbing all weather after a cutoff must not change any feature at base
    days ≤ cutoff (firewall), while it must change at least one label."""
    report = run_firewall_checks(cfg, ds=small_dataset, tol=1e-5)
    assert report.structural_offenders == []
    assert report.max_feature_drift <= 1e-5, (
        f"Feature drift {report.max_feature_drift:.2e} indicates future leakage"
    )
    assert report.n_labels_changed > 0, "Labels did not respond to the future — bad test setup"
    assert report.passed


def test_label_is_strictly_future(cfg, small_dataset):
    """A current compound day must not force the label; the label depends on a
    future onset within the window, not the present state."""
    from caucasus_cdhw.features import assemble

    df = assemble.build_feature_table(small_dataset, cfg, with_labels=True)
    # There must exist base days that are currently in a compound state yet have a
    # zero label (no *new* onset in the forecast window), proving the label is not
    # a relabelling of the current state.
    currently_compound = df[df["compound_day"] == 1]
    assert (currently_compound["label_L14"] == 0).any()
