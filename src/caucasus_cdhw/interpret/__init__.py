"""Interpretability analysis (Section 12).

TreeExplainer-based global, spatial main-effect and spatial interaction SHAP;
driver-regime clustering; SHAP-as-leakage-diagnostic; and the three physical-
validation tests against the land–atmosphere coupling literature.
"""

from caucasus_cdhw.interpret.explainer import (
    transform_features,
    tree_shap_values,
    tree_shap_interactions,
)
from caucasus_cdhw.interpret.shap_global import global_importance
from caucasus_cdhw.interpret.shap_spatial import per_cell_shap, spatial_shap_grid
from caucasus_cdhw.interpret.shap_interaction import (
    interaction_per_cell,
    dependence_data,
)
from caucasus_cdhw.interpret.clustering import cluster_driver_regimes
from caucasus_cdhw.interpret.physical_tests import (
    seasonal_coupling_test,
    ridging_test,
    regime_dominance_test,
    leakage_shap_comparison,
)

__all__ = [
    "transform_features",
    "tree_shap_values",
    "tree_shap_interactions",
    "global_importance",
    "per_cell_shap",
    "spatial_shap_grid",
    "interaction_per_cell",
    "dependence_data",
    "cluster_driver_regimes",
    "seasonal_coupling_test",
    "ridging_test",
    "regime_dominance_test",
    "leakage_shap_comparison",
]
