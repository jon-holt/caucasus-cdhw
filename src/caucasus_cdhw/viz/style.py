"""Matplotlib style and figure-saving helpers (≥300 dpi, manuscript quality)."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from caucasus_cdhw.config import Config

# Stable, colour-blind-friendly palette for the six sub-regions.
SUBREGION_COLORS = {
    "greater_caucasus_high": "#4C72B0",
    "lesser_caucasus_high": "#55A868",
    "kura_aras_lowland": "#C44E52",
    "colchis_black_sea": "#8172B3",
    "caspian_margin": "#CCB974",
    "north_caucasus_steppe": "#64B5CD",
}

SCHEME_COLORS = {
    "random": "#d62728",
    "temporal": "#ff7f0e",
    "spatial": "#1f77b4",
    "combined": "#2ca02c",
}

SCHEME_LABELS = {
    "random": "A · random",
    "temporal": "B · temporal block",
    "spatial": "C · spatial block",
    "combined": "D · spatiotemporal",
}


def set_style() -> None:
    """Apply the manuscript-wide matplotlib rcParams."""
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "figure.autolayout": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,   # editable text in vector PDFs
        "ps.fonttype": 42,
    })


def save_figure(fig, name: str, cfg: Config, dpi: int | None = None,
                also_pdf: bool | None = None) -> Path:
    """Save a figure as PNG (≥300 dpi) and, by default, a vector PDF.

    Returns the PNG path. The figure is closed afterwards to free memory.
    """
    dpi = int(dpi or cfg.figures.dpi)
    also_pdf = cfg.figures.also_save_pdf if also_pdf is None else also_pdf
    out_dir = cfg.path(cfg.figures.figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    fig.savefig(png, dpi=max(dpi, 300), bbox_inches="tight")
    if also_pdf:
        fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    return png
