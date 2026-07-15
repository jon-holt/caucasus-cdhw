"""Small IO helpers used across the pipeline."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def optional_import(name: str):
    """Import ``name`` and return the module, or ``None`` if it is not installed.

    Used so that optional heavy dependencies (torch, cartopy, xesmf, mapie, cdsapi)
    degrade gracefully instead of breaking imports.
    """
    try:
        return importlib.import_module(name)
    except Exception:  # pragma: no cover - depends on environment
        return None


def save_parquet(df: pd.DataFrame, path: Path | str, partition_cols: list[str] | None = None) -> Path:
    """Write a DataFrame to Parquet, optionally partitioned (e.g. by year)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if partition_cols:
        df.to_parquet(path, partition_cols=partition_cols, index=False)
    else:
        df.to_parquet(path, index=False)
    return path


def load_parquet(path: Path | str, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a Parquet file or partitioned dataset."""
    return pd.read_parquet(path, columns=columns)


def save_json(obj: Any, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
