"""Core-learner factory (Section 8.1–8.2).

Returns scikit-learn-compatible estimators/pipelines for the penalized logistic
regression, random forest, XGBoost, LightGBM and MLP. Linear/neural models get
imputation + standardization; tree models get imputation only. XGBoost and
LightGBM are imported lazily so the package still imports if they are absent
(the training loop then skips them with a warning).
"""

from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from caucasus_cdhw.config import Config
from caucasus_cdhw.models.mlp import make_mlp
from caucasus_cdhw.utils.io import optional_import

# Learner names that are tree ensembles (no scaling; native SHAP TreeExplainer).
TREE_MODELS = {"random_forest", "xgboost", "lightgbm", "single_xgboost"}


def _resolve_seed(cfg: Config, seed: int | None) -> int:
    return int(cfg.project.random_seed) if seed is None else int(seed)


def _logistic(cfg: Config, seed: int | None = None):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="l2", C=1.0, class_weight="balanced", max_iter=2000,
            random_state=_resolve_seed(cfg, seed))),
    ])


def _random_forest(cfg: Config, seed: int | None = None):
    from sklearn.ensemble import RandomForestClassifier

    p = cfg.models.random_forest
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=int(p.n_estimators), max_depth=int(p.max_depth),
            min_samples_leaf=int(p.min_samples_leaf), class_weight="balanced_subsample",
            n_jobs=int(p.n_jobs), random_state=_resolve_seed(cfg, seed))),
    ])


def _xgboost(cfg: Config, n_estimators: int | None = None, seed: int | None = None):
    xgb = optional_import("xgboost")
    if xgb is None:
        raise ImportError("xgboost not installed")
    p = cfg.models.xgboost
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", xgb.XGBClassifier(
            n_estimators=int(n_estimators or p.n_estimators), max_depth=int(p.max_depth),
            learning_rate=float(p.learning_rate), subsample=float(p.subsample),
            colsample_bytree=float(p.colsample_bytree), tree_method="hist",
            eval_metric="logloss", n_jobs=-1, random_state=_resolve_seed(cfg, seed))),
    ])


def _lightgbm(cfg: Config, seed: int | None = None):
    lgb = optional_import("lightgbm")
    if lgb is None:
        raise ImportError("lightgbm not installed")
    p = cfg.models.lightgbm
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", lgb.LGBMClassifier(
            n_estimators=int(p.n_estimators), num_leaves=int(p.num_leaves),
            learning_rate=float(p.learning_rate), subsample=float(p.subsample),
            colsample_bytree=float(p.colsample_bytree), class_weight="balanced",
            n_jobs=-1, verbose=-1, random_state=_resolve_seed(cfg, seed))),
    ])


def _mlp(cfg: Config, seed: int | None = None):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", make_mlp(cfg, seed=seed)),
    ])


_FACTORY = {
    "logistic": _logistic,
    "random_forest": _random_forest,
    "xgboost": _xgboost,
    "lightgbm": _lightgbm,
    "mlp": _mlp,
    # single-XGBoost baseline (smaller; isolates the value of ensembling).
    "single_xgboost": lambda cfg, seed=None: _xgboost(cfg, n_estimators=150, seed=seed),
}


def available_models(cfg: Config) -> list[str]:
    """Subset of configured models whose dependencies are importable."""
    out = []
    for name in cfg.models.active:
        if name == "stack":
            out.append(name)
            continue
        try:
            make(name, cfg)
            out.append(name)
        except ImportError:
            pass
    return out


def make(name: str, cfg: Config, seed: int | None = None):
    """Instantiate a learner by name (``stack`` is built in :mod:`stack`).

    ``seed`` overrides the global ``project.random_seed`` for every stochastic
    component of the learner (initialisation, subsampling, column sampling).
    """
    if name == "stack":
        from caucasus_cdhw.models.stack import StackingEnsemble

        return StackingEnsemble(cfg, seed=seed)
    if name not in _FACTORY:
        raise ValueError(f"Unknown model {name!r}")
    return _FACTORY[name](cfg, seed=seed)


def extract_classifier(estimator):
    """Return the final classifier from a pipeline (for SHAP on the tree step)."""
    if isinstance(estimator, Pipeline):
        return estimator.named_steps.get("clf", estimator)
    return estimator
