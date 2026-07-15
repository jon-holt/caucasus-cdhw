"""Logging helpers and an environment/version logger for reproducibility."""

from __future__ import annotations

import json
import logging
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

_CONFIGURED = False


def get_logger(name: str = "caucasus_cdhw") -> logging.Logger:
    """Return a module logger with a single stream handler (configured once)."""
    global _CONFIGURED
    logger = logging.getLogger(name)
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        logging.getLogger("caucasus_cdhw").addHandler(handler)
        logging.getLogger("caucasus_cdhw").setLevel(logging.INFO)
        _CONFIGURED = True
    return logger


def log_environment(out_dir: Path | str, packages: list[str] | None = None) -> Path:
    """Write a JSON record of the Python/library versions for the code-availability
    statement and bit-level reproducibility. Returns the file path."""
    packages = packages or [
        "numpy", "pandas", "scipy", "scikit-learn", "xarray", "zarr", "netCDF4",
        "dask", "pyarrow", "xgboost", "lightgbm", "shap", "matplotlib", "seaborn",
        "torch", "cartopy", "mapie", "cdsapi", "xesmf",
    ]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not installed"

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": versions,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "environment.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path
