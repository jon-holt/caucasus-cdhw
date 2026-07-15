"""Typed configuration loader.

A single YAML file (``configs/default.yaml``) is the source of truth for the whole
study. This module loads it, resolves all paths relative to the repository root,
and exposes the result through a small attribute-accessible wrapper so that code
reads ``cfg.domain.lat_min`` rather than ``cfg["domain"]["lat_min"]``.

Nothing here hard-codes a path or a scientific constant; every such value lives in
the YAML and is surfaced through :class:`Config`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml


def find_repo_root(start: Path | None = None) -> Path:
    """Walk upward from ``start`` until a directory containing ``configs/default.yaml``
    (or a ``pyproject.toml``) is found. Falls back to the current working directory."""
    start = (start or Path(__file__)).resolve()
    for parent in [start, *start.parents]:
        if (parent / "configs" / "default.yaml").exists():
            return parent
        if (parent / "pyproject.toml").exists() and (parent / "configs").exists():
            return parent
    return Path.cwd()


class Config(Mapping):
    """Read-only, attribute-accessible view over the nested config dictionary.

    Supports both ``cfg.section.key`` and ``cfg["section"]["key"]`` access, and
    behaves as a mapping so it can be ``**``-splatted or iterated.
    """

    def __init__(self, data: Mapping[str, Any], repo_root: Path):
        object.__setattr__(self, "_data", dict(data))
        object.__setattr__(self, "_repo_root", Path(repo_root))

    # ----- mapping protocol -------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        value = self._data[key]
        if isinstance(value, Mapping):
            return Config(value, self._repo_root)
        return value

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    # ----- attribute access -------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:  # pragma: no cover
        raise AttributeError("Config is read-only; edit configs/default.yaml instead.")

    # ----- convenience ------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self._data else default

    def to_dict(self) -> dict[str, Any]:
        """Deep-copy back to plain dictionaries (handy for logging / serialisation)."""

        def _plain(value: Any) -> Any:
            if isinstance(value, Config):
                return value.to_dict()
            if isinstance(value, Mapping):
                return {k: _plain(v) for k, v in value.items()}
            return value

        return {k: _plain(v) for k, v in self._data.items()}

    @property
    def repo_root(self) -> Path:
        return self._repo_root

    # ----- path resolution --------------------------------------------------
    def path(self, *parts: str | os.PathLike) -> Path:
        """Resolve a path relative to the repository root, creating nothing."""
        return self._repo_root.joinpath(*[str(p) for p in parts])

    def data_path(self, key: str) -> Path:
        """Resolve and create one of the configured data directories.

        ``key`` is one of ``raw_dir``, ``interim_dir``, ``zarr_dir``,
        ``features_dir``, ``synthetic_dir``.
        """
        rel = self._data["data"][key]
        p = self.path(rel)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def output_path(self, kind: str, *parts: str) -> Path:
        """Resolve and create an output sub-directory (figures, tables, models, ...)."""
        base = self.path("outputs", kind)
        base.mkdir(parents=True, exist_ok=True)
        return base.joinpath(*parts) if parts else base

    def __repr__(self) -> str:  # pragma: no cover
        return f"Config(root={self._repo_root}, sections={list(self._data)})"


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load the master configuration.

    Parameters
    ----------
    path
        Path to a YAML config. If ``None`` (default), uses
        ``<repo_root>/configs/default.yaml``.
    """
    repo_root = find_repo_root()
    cfg_path = Path(path) if path is not None else repo_root / "configs" / "default.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    # Re-anchor the repo root to the config file's parent's parent when given an
    # explicit path, so a config copied elsewhere still resolves sensibly.
    if path is not None:
        repo_root = cfg_path.resolve().parent.parent
    return Config(data, repo_root)
