"""Feature engineering (Section 6).

Predictor families — surface state, antecedent/memory, synoptic, anomalies,
static/positional and seasonality — are built on the gridded dataset
(:mod:`builders`) and flattened into a tidy, leakage-audited, per-(cell, day)
feature table (:mod:`assemble`). Every predictor is evaluated at or before the
base day ``t``; nothing reads the forecast window ``[t+1, t+L]``.
"""

from caucasus_cdhw.features import builders, assemble

__all__ = ["builders", "assemble"]
