"""Caucasus CDHW — compound heat-drought onset prediction.

Interpretable, calibrated, spatially cross-validated machine-learning prediction
of compound dry-hot extreme onset across the Caucasus, with a quantified leakage
audit and physically-validated SHAP attributions.

The public API is intentionally small; import sub-packages directly, e.g.::

    from caucasus_cdhw.config import load_config
    from caucasus_cdhw.targets import onset
    from caucasus_cdhw.cv import splitters
"""

from __future__ import annotations

__version__ = "1.0.0"

from caucasus_cdhw.config import Config, load_config  # noqa: E402

__all__ = ["Config", "load_config", "__version__"]
