"""SHAP value computation for tree ensembles (Section 12.1).

Wraps ``shap.TreeExplainer`` (exact for RF/XGB/LightGBM) and normalises its output
across the several shapes different model versions return, always returning the
positive-class SHAP contributions. Handles scikit-learn pipelines by pushing the
feature matrix through the non-classifier steps first.
"""

from __future__ import annotations

import numpy as np

from caucasus_cdhw.models.learners import extract_classifier
from caucasus_cdhw.utils.io import optional_import


def transform_features(estimator, X: np.ndarray) -> np.ndarray:
    """Apply every pipeline step except the final classifier to ``X``."""
    from sklearn.pipeline import Pipeline

    if isinstance(estimator, Pipeline):
        Xt = X
        for _, step in estimator.steps[:-1]:
            Xt = step.transform(Xt)
        return np.asarray(Xt)
    return np.asarray(X)


def _to_positive_class(sv) -> np.ndarray:
    """Normalise TreeExplainer output to a 2-D (n, features) positive-class array."""
    if isinstance(sv, list):  # RF: [class0, class1]
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    if sv.ndim == 3:  # (n, features, classes)
        return sv[:, :, 1]
    return sv


def tree_shap_values(estimator, X: np.ndarray):
    """Return ``(shap_values, base_value, X_transformed)`` for a tree estimator."""
    shap = optional_import("shap")
    if shap is None:  # pragma: no cover
        raise ImportError("shap is required for the interpretability analysis.")
    clf = extract_classifier(estimator)
    Xt = transform_features(estimator, X)
    explainer = shap.TreeExplainer(clf)
    sv = _to_positive_class(explainer.shap_values(Xt, check_additivity=False))
    base = explainer.expected_value
    base = base[1] if isinstance(base, (list, np.ndarray)) and np.ndim(base) > 0 else base
    return sv, float(np.ravel(base)[-1]) if np.ndim(base) else float(base), Xt


def tree_shap_interactions(estimator, X: np.ndarray) -> np.ndarray:
    """Return SHAP interaction values (n, features, features) for the positive class."""
    shap = optional_import("shap")
    if shap is None:  # pragma: no cover
        raise ImportError("shap is required for interaction analysis.")
    clf = extract_classifier(estimator)
    Xt = transform_features(estimator, X)
    explainer = shap.TreeExplainer(clf)
    iv = explainer.shap_interaction_values(Xt)
    if isinstance(iv, list):
        iv = iv[1]
    iv = np.asarray(iv)
    if iv.ndim == 4:  # (n, features, features, classes)
        iv = iv[..., 1]
    return iv
