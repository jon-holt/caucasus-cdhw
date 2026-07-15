"""Cross-validation design (Section 7).

Four splitters run on the *same* feature matrix so the skill gap between them is a
primary result (RQ2): naive random k-fold (A), blocked temporal with embargo (B),
spatial leave-region-out (C), and the combined spatiotemporal block. The spatial
schemes drop positional features so the model must learn transferable physics.
"""

from caucasus_cdhw.cv.splitters import (
    Fold,
    get_splits,
    random_kfold,
    temporal_blocked,
    spatial_blocked,
    combined_blocked,
    subsample_negatives,
)

__all__ = [
    "Fold",
    "get_splits",
    "random_kfold",
    "temporal_blocked",
    "spatial_blocked",
    "combined_blocked",
    "subsample_negatives",
]
