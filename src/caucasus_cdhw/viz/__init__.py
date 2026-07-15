"""Publication figures (Section 14).

A consistent matplotlib style, a map helper that uses Cartopy when available (and
falls back to plain axes otherwise), and a :func:`save_figure` helper that always
writes ≥300 dpi PNG plus a vector PDF. Higher-level builders for the recurring
manuscript figures live in :mod:`figures`.
"""

from caucasus_cdhw.viz.style import set_style, save_figure, SUBREGION_COLORS
from caucasus_cdhw.viz.maps import plot_map, add_subregion_overlay
from caucasus_cdhw.viz import figures

__all__ = ["set_style", "save_figure", "SUBREGION_COLORS", "plot_map",
           "add_subregion_overlay", "figures"]
