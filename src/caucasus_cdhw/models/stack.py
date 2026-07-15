"""Stacking ensemble (Section 8.3).

Base learners (RF, XGB, LightGBM, MLP — whichever are installed) produce
out-of-fold probabilities via internal cross-validation; a logistic-regression
meta-learner combines them. The fitted base learners are retained so their
prediction disagreement can serve as an epistemic-uncertainty proxy (Section 10.2).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from caucasus_cdhw.config import Config

_BASE_LEARNERS = ["random_forest", "xgboost", "lightgbm", "mlp"]


class StackingEnsemble:
    """Out-of-fold stacking with a logistic meta-learner. sklearn-style API."""

    def __init__(self, cfg: Config, base_names: list[str] | None = None,
                 seed: int | None = None):
        self.cfg = cfg
        self.seed = int(cfg.project.random_seed) if seed is None else int(seed)
        self.classes_ = np.array([0, 1])
        from caucasus_cdhw.models.learners import make

        if base_names is None:
            base_names = list(cfg.models.get("stack_base", _BASE_LEARNERS))
        names = base_names
        self.base_names_: list[str] = []
        self.base_models_ = []
        for n in names:
            try:
                self.base_models_.append(make(n, cfg, seed=self.seed))
                self.base_names_.append(n)
            except ImportError:
                continue
        self.meta_ = LogisticRegression(max_iter=2000, random_state=self.seed)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        want = int(self.cfg.models.get("stack_cv_folds", 2))
        n_splits = max(2, min(want, int(np.bincount(y).min())))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                             random_state=self.seed)
        oof = np.zeros((len(y), len(self.base_models_)))
        for j, model in enumerate(self.base_models_):
            oof[:, j] = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
            model.fit(X, y)  # refit on full training data for inference
        self.meta_.fit(oof, y)
        return self

    def base_predictions(self, X) -> np.ndarray:
        """(n_samples, n_base) matrix of base-learner positive-class probabilities."""
        X = np.asarray(X)
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.base_models_])

    def predict_proba(self, X):
        meta_features = self.base_predictions(X)
        p = self.meta_.predict_proba(meta_features)[:, 1]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
