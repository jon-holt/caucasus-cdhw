"""Nested hyperparameter search (Section 8.4).

A small randomized search inside the training fold using the fold's own internal
CV — never tuning on the test region/years. Kept deliberately modest (the M4
budget). Used to produce the per-scheme hyperparameter table (Table S2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from caucasus_cdhw.config import Config
from caucasus_cdhw.models import learners


def search_space(name: str) -> dict:
    """Randomized-search distributions for the tunable learners (pipeline-prefixed)."""
    spaces = {
        "random_forest": {
            "clf__n_estimators": randint(150, 500),
            "clf__max_depth": randint(6, 24),
            "clf__min_samples_leaf": randint(5, 50),
        },
        "xgboost": {
            "clf__n_estimators": randint(150, 600),
            "clf__max_depth": randint(3, 9),
            "clf__learning_rate": uniform(0.01, 0.2),
            "clf__subsample": uniform(0.6, 0.4),
            "clf__colsample_bytree": uniform(0.6, 0.4),
        },
        "lightgbm": {
            "clf__n_estimators": randint(150, 600),
            "clf__num_leaves": randint(15, 127),
            "clf__learning_rate": uniform(0.01, 0.2),
        },
        "logistic": {"clf__C": uniform(0.01, 10.0)},
    }
    return spaces.get(name, {})


def tune(name: str, X: np.ndarray, y: np.ndarray, cfg: Config) -> dict:
    """Run the randomized search; return best params + CV score (PR-AUC)."""
    space = search_space(name)
    estimator = learners.make(name, cfg)
    if not space:
        return {"model": name, "best_params": {}, "best_score": float("nan")}
    n_splits = max(2, min(int(cfg.models.hp_search.inner_cv_folds), int(np.bincount(y).min())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                         random_state=int(cfg.project.random_seed))
    search = RandomizedSearchCV(
        estimator, space, n_iter=int(cfg.models.hp_search.n_iter), scoring="average_precision",
        cv=cv, random_state=int(cfg.project.random_seed), n_jobs=-1, refit=False,
    )
    search.fit(X, y)
    return {"model": name, "best_params": search.best_params_,
            "best_score": float(search.best_score_)}


def tune_table(model_names, X, y, cfg) -> pd.DataFrame:
    """Tune several learners and return a tidy table (Table S2)."""
    rows = [tune(n, X, y, cfg) for n in model_names if search_space(n)]
    return pd.DataFrame(rows)
