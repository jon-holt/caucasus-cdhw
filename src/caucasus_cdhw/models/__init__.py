"""Models and the training pipeline (Section 8).

Baselines (climatology, persistence, penalized logistic, single XGBoost), core
learners (RF, XGB, LightGBM, MLP), and a stacking ensemble with a logistic
meta-learner. :mod:`train` orchestrates fold-wise fitting, negative subsampling,
in-fold calibration and prediction collection.
"""

from caucasus_cdhw.models import baselines, learners, stack, train, hp_search

__all__ = ["baselines", "learners", "stack", "train", "hp_search"]
