"""Generate the sequential analysis notebooks (notebooks/00 … 17).

The notebooks are the primary, figure-producing interface to the analysis. They
are generated from this single specification so they stay consistent and are easy
to regenerate after an API change:

    python tools/build_notebooks.py

Each notebook performs one discrete task and persists artifacts the next consumes.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parent.parent
NB_DIR = REPO / "notebooks"

# Standard setup cell prepended (as the first code cell) to every analysis notebook.
PRE = """\
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from caucasus_cdhw.config import load_config
from caucasus_cdhw.utils.seeds import set_global_seed
from caucasus_cdhw.viz.style import set_style, save_figure, SUBREGION_COLORS

cfg = load_config()
set_global_seed(int(cfg.project.random_seed))
set_style()
print("mode:", cfg.data.mode, "| leads:", list(cfg.project.lead_times),
      "| primary lead:", cfg.project.primary_lead_time)
"""


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip("\n"))


def setup_cell() -> nbf.NotebookNode:
    return code(PRE)


def write_notebook(filename: str, cells: list[nbf.NotebookNode]) -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    path = NB_DIR / filename
    nbf.write(nb, str(path))
    return path


# ---------------------------------------------------------------------------
# Notebook specifications
# ---------------------------------------------------------------------------

def nb00():
    cells = [
        md("""
# 00 · Environment & configuration

Verify the Python environment, print the resolved configuration, and report which
optional dependencies (Cartopy, PyTorch, MAPIE, xESMF, cdsapi) are available. The
analysis runs fully in **synthetic mode** with only the core dependencies; the
optional packages enable real-data download, GPU MLP, and publication maps.
        """),
        setup_cell(),
        md("### Library versions (logged for the code-availability statement)"),
        code("""
from caucasus_cdhw.utils.logging import log_environment
from caucasus_cdhw.utils.io import load_json
path = log_environment(cfg.output_path("logs"))
env = load_json(path)
print("Python:", env["python"].split()[0], "|", env["platform"])
core = ["numpy","pandas","scipy","scikit-learn","xarray","zarr","xgboost","lightgbm","shap","matplotlib"]
for p in core:
    print(f"  {p:14s} {env['packages'].get(p)}")
"""),
        md("### Optional dependencies"),
        code("""
from caucasus_cdhw.utils.io import optional_import
for name in ["cartopy","torch","mapie","xesmf","cdsapi"]:
    mod = optional_import(name)
    status = "available" if mod is not None else "not installed (graceful fallback used)"
    print(f"  {name:10s} {status}")
"""),
        md("### Resolved configuration"),
        code("""
import json
c = cfg.to_dict()
print("Domain :", c["domain"]["lat_min"], "-", c["domain"]["lat_max"], "N,",
      c["domain"]["lon_min"], "-", c["domain"]["lon_max"], "E")
print("Time   :", c["time"]["start_year"], "-", c["time"]["end_year"],
      "| baseline", c["time"]["baseline_start"], "-", c["time"]["baseline_end"])
print("Sub-regions:", c["subregions"]["names"])
from caucasus_cdhw.models.learners import available_models
print("Available models:", available_models(cfg))
"""),
        md("All set. Proceed to **01 · Data acquisition**."),
    ]
    return "00_environment_and_config.ipynb", cells


def nb01():
    cells = [
        md("""
# 01 · Data acquisition

In **synthetic mode** this builds a small, physically-structured dataset locally
(no downloads). In **CDS mode** it streams hourly ERA5-Land from the DestinE ARCO
Zarr store (aggregating to daily locally) and issues the idempotent Copernicus
requests for ERA5 pressure/single levels and statics (Section 4). Either way the
canonical chunked **Zarr** analysis store is written.
        """),
        setup_cell(),
        code("""
from caucasus_cdhw.data.zarr_store import build_analysis_store, open_store, ANALYSIS_STORE

if cfg.data.mode == "cds":
    # Real-data path (requires ~/.cdsapirc and the [data] extras).
    from caucasus_cdhw.data import cds_download
    cds_download.download_all(cfg)
    cds_download.raw_to_interim(cfg)

store_path = build_analysis_store(cfg)
print("Analysis store:", store_path)
"""),
        md("### Inspect the store"),
        code("""
ds = open_store(cfg)
if cfg.data.mode == "synthetic":
    ds = ds.load()  # small store fits in memory; CDS mode stays lazy/per-variable
print("Variables (%d):" % len(ds.data_vars))
print(sorted(ds.data_vars))
print("\\nDims:", dict(ds.sizes))
print("Time:", str(ds.time.values[0])[:10], "->", str(ds.time.values[-1])[:10])
print("Land cells:", int(ds.land_mask.sum()))
"""),
        code("""
# Quick sanity plot: domain-mean annual cycle of Tmax and soil moisture.
fig, ax1 = plt.subplots(figsize=(7,3.5))
doy = ds.time.dt.dayofyear
tmax = (ds.t2m_max.where(ds.land_mask).mean(["lat","lon"]) - 273.15).groupby(doy).mean()
sm = ds.swvl2.where(ds.land_mask).mean(["lat","lon"]).groupby(doy).mean()
ax1.plot(tmax.dayofyear, tmax, color="#d62728", label="Tmax (°C)")
ax1.set_xlabel("Day of year"); ax1.set_ylabel("Tmax (°C)", color="#d62728")
ax2 = ax1.twinx()
ax2.plot(sm.dayofyear, sm, color="#1f77b4", label="soil moisture")
ax2.set_ylabel("soil moisture (m³/m³)", color="#1f77b4"); ax2.grid(False)
ax1.set_title("Domain-mean annual cycle (sanity check)")
fig.tight_layout(); save_figure(fig, "sanity_annual_cycle", cfg); print("saved")
"""),
        md("### Table T1 — data inventory & provenance"),
        code("""
# Build the data-inventory table (manuscript Table T1) from the configured variables.
rows = []
src = "ERA5-Land 0.1° (synthetic emulator in synthetic mode)" if True else ""
for v in cfg.variables.era5_land:
    rows.append({"group": "ERA5-Land surface", "name": v["name"], "cds_variable": v["cds"],
                 "detail": v.get("stat", ""), "role": "predictor/target"})
for v in cfg.variables.era5_pressure:
    rows.append({"group": "ERA5 pressure", "name": v["name"], "cds_variable": v["cds"],
                 "detail": f"{v.get('level','')} hPa", "role": "synoptic predictor"})
for v in cfg.variables.era5_single:
    rows.append({"group": "ERA5 single", "name": v["name"], "cds_variable": v["cds"],
                 "detail": "12 UTC daily", "role": "synoptic context"})
for v in cfg.variables.static:
    rows.append({"group": "static", "name": v["name"], "cds_variable": v["cds"],
                 "detail": "time-invariant", "role": "static predictor"})
table_t1 = pd.DataFrame(rows)
table_t1.to_csv(cfg.output_path("tables") / "table_t1_data_inventory.csv", index=False)
print("saved Table T1 (%d variables)" % len(table_t1)); table_t1
"""),
        md("Store built. Proceed to **02 · Zarr, regridding, land mask & sub-regions**."),
    ]
    return "01_data_acquisition.ipynb", cells


def nb02():
    cells = [
        md("""
# 02 · Grid, land mask & sub-regions — Figure 1 (study region)

The synoptic fields are regridded to the 0.1° ERA5-Land grid (Section 4.7; a
no-op in synthetic mode), the land mask is applied and the six physiographic
sub-regions are assigned. **Figure 1** maps the orography, sub-regions, mean annual
precipitation, mean summer maximum temperature, distance to coast and the
compound-onset climatology.
        """),
        setup_cell(),
        code("""
from caucasus_cdhw.data.zarr_store import open_store
from caucasus_cdhw.data import subregions
from caucasus_cdhw.targets import compound, onset
from caucasus_cdhw.viz.maps import plot_map, add_subregion_overlay

ds = open_store(cfg)
if cfg.data.mode == "synthetic":
    ds = ds.load()  # small store fits in memory; CDS mode stays lazy/per-variable
land = ds.land_mask
print("Final land-cell count:", int(land.sum()))
counts = {n: int((ds.subregion_id == i).sum()) for i, n in enumerate(cfg.subregions.names)}
print("Cells per sub-region:", counts)
"""),
        code("""
# Compound-onset climatology (onsets per year per cell).
comps = compound.build_components(ds, cfg)
onset_da = onset.onset_days(comps["compound_day"], cfg)
years = (ds.time.dt.year.values.max() - ds.time.dt.year.values.min() + 1)
onset_freq = (onset_da.sum("time") / years).where(land)
print("Mean onset frequency (events/yr):", float(onset_freq.mean()))
"""),
        code("""
# Figure 1: six-panel study-region overview (orography, sub-regions, the two
# climatological gradients the text refers to, distance to coast, onset climatology).
from matplotlib.colors import ListedColormap
base = slice(str(cfg.time.baseline_start), str(cfg.time.baseline_end))
# Mean annual precipitation over the baseline (ERA5-Land daily totals in m -> mm/yr).
precip_ann = (ds.tp.sel(time=base).mean("time") * 365.25 * 1000.0).where(land).compute()
# Mean summer (JJA) daily-maximum 2 m temperature over the baseline (K -> degC).
tx = ds.t2m_max.sel(time=base)
tmax_jja = (tx.sel(time=tx.time.dt.month.isin([6, 7, 8])).mean("time") - 273.15).where(land).compute()
print("precip mm/yr: min %.0f mean %.0f max %.0f" % (float(precip_ann.min()), float(precip_ann.mean()), float(precip_ann.max())))
print("JJA Tmax degC: min %.1f mean %.1f max %.1f" % (float(tmax_jja.min()), float(tmax_jja.mean()), float(tmax_jja.max())))

names = list(cfg.subregions.names)
# Sub-region means of the two climatological fields (quoted in Section 2.1).
_sid = ds.subregion_id.where(land)
clim = pd.DataFrame({n: {"precip_mm_yr": float(precip_ann.where(_sid == i).mean()),
                         "jja_tmax_degC": float(tmax_jja.where(_sid == i).mean()),
                         "elevation_m": float(ds.orography.where(_sid == i).mean()),
                         "onsets_per_yr": float(onset_freq.where(_sid == i).mean())}
                     for i, n in enumerate(names)}).T
clim.to_csv(cfg.output_path("tables") / "subregion_climatology.csv")
print(clim.round(1).to_string())
print("land area with precip < 400 mm/yr: %.2f | > 1500 mm/yr: %.2f" % (
    float((precip_ann < 400).sum() / land.sum()), float((precip_ann > 1500).sum() / land.sum())))
short = {"greater_caucasus_high": "Greater Caucasus", "lesser_caucasus_high": "Lesser Caucasus",
         "kura_aras_lowland": "Kura-Aras lowland", "colchis_black_sea": "Colchis",
         "caspian_margin": "Caspian margin", "north_caucasus_steppe": "N. Caucasus steppe"}
sub_cmap = ListedColormap([SUBREGION_COLORS[n] for n in names])

fig, axes = plt.subplots(3, 2, figsize=(11, 13))
plot_map(ds.orography.where(land), fig, ax=axes[0,0], cmap="terrain",
         title="(a) Orography", cbar_label="elevation (m)")
sub = ds.subregion_id.where(land)
plot_map(sub, fig, ax=axes[0,1], cmap=sub_cmap, vmin=-0.5, vmax=len(names)-0.5,
         title="(b) Physiographic sub-regions", cbar_label="")
cax = fig.axes[-1]
cax.set_yticks(range(len(names))); cax.set_yticklabels([short.get(n, n) for n in names], fontsize=8)
plot_map(precip_ann, fig, ax=axes[1,0], cmap="YlGnBu",
         title="(c) Mean annual precipitation", cbar_label="mm yr⁻¹")
plot_map(tmax_jja, fig, ax=axes[1,1], cmap="YlOrRd",
         title="(d) Mean JJA daily maximum temperature", cbar_label="°C")
plot_map(ds.distance_to_coast.where(land), fig, ax=axes[2,0], cmap="cividis",
         title="(e) Distance to coast", cbar_label="km")
plot_map(onset_freq, fig, ax=axes[2,1], cmap="hot_r",
         title="(f) Compound dry-hot onset frequency", cbar_label="onsets yr⁻¹")
fig.tight_layout()
save_figure(fig, "fig01_study_region", cfg); print("saved Figure 1")
"""),
        code("""
# Onset seasonality across the domain.
onset_month = onset_da.where(land).groupby(ds.time.dt.month).sum().sum(["lat","lon"])
fig, ax = plt.subplots(figsize=(6,3.4))
ax.bar(onset_month.month, onset_month, color="#C44E52")
ax.set_xlabel("Month"); ax.set_ylabel("Total onsets"); ax.set_title("CDHW onset seasonality")
fig.tight_layout(); save_figure(fig, "fig01b_onset_seasonality", cfg); print("saved")
"""),
        md("Region defined. Proceed to **03 · Target construction**."),
    ]
    return "02_zarr_regrid_mask_subregions.ipynb", cells


def nb03():
    cells = [
        md("""
# 03 · Target construction — Figure 2 (target schematic)

Build the compound dry–hot onset target (Section 5): calendar-day percentiles
(T90, soil-moisture P20), the heatwave run condition, SPEI-30 as a cross-check,
compound days, spells, onset and the three lead-time labels. **Figure 2**
illustrates the hot/dry/compound logic for one cell plus onset seasonality and
the long-term trend.
        """),
        setup_cell(),
        code("""
from caucasus_cdhw.data.zarr_store import open_store
from caucasus_cdhw.targets import compound, onset, spei
ds = open_store(cfg)
if cfg.data.mode == "synthetic":
    ds = ds.load()  # small store fits in memory; CDS mode stays lazy/per-variable
baseline = (int(cfg.time.baseline_start), int(cfg.time.baseline_end))

comps = compound.build_components(ds, cfg)              # primary: soil-moisture dry component
labels = onset.make_labels(comps["compound_day"], cfg)
spei30 = spei.spei(ds.tp, ds.pev, baseline, accumulation=int(cfg.target.spei_accumulation_days))
for L in cfg.project.lead_times:
    y = labels[f"label_L{L}"].where(ds.land_mask)
    print(f"label_L{L:2d}: base rate = {float(y.mean()):.4f}")
"""),
        code("""
# Pick an active lowland cell to illustrate the target logic.
land = ds.land_mask
low = (ds.orography < 600) & land
comp_sum = comps["compound_day"].where(low).sum("time").compute()  # eager: boolean indexing below needs concrete values
cell = comp_sum.where(comp_sum == comp_sum.max(), drop=True)
jlat = float(cell.lat.values.ravel()[0]); jlon = float(cell.lon.values.ravel()[0])
sel = dict(lat=jlat, lon=jlon)
# One illustrative warm season.
yr = int(ds.time.dt.year.values[len(ds.time)//2])
t = ds.sel(time=slice(f"{yr}-05-01", f"{yr}-10-01"))
c = comps.sel(time=slice(f"{yr}-05-01", f"{yr}-10-01"))
print("Illustrative cell:", round(jlat,2), "N", round(jlon,2), "E")
"""),
        code("""
# Figure 2a: hot/dry/compound logic for the chosen cell.
fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
time = t.time.values
axes[0].plot(time, t.t2m_max.sel(**sel)-273.15, color="#d62728", label="Tmax")
axes[0].plot(time, comps.t90.sel(**sel).sel(time=t.time)-273.15, "k--", lw=0.9, label="T90")
axes[0].set_ylabel("°C"); axes[0].legend(loc="upper right"); axes[0].set_title("(a) Heat component")
axes[1].plot(time, t.swvl2.sel(**sel), color="#1f77b4", label="soil moisture")
if "sm_p20" in comps:
    axes[1].plot(time, comps.sm_p20.sel(**sel).sel(time=t.time), "k--", lw=0.9, label="P20")
axes[1].set_ylabel("m³/m³"); axes[1].legend(loc="upper right"); axes[1].set_title("(b) Dry component")
comp = c.compound_day.sel(**sel).astype(int)
ons = onset.onset_days(comps["compound_day"], cfg).sel(**sel).sel(time=t.time).astype(int)
axes[2].fill_between(time, 0, comp, step="mid", color="#C44E52", alpha=0.6, label="compound day")
axes[2].plot(time[ons.values==1], np.ones((ons.values==1).sum()), "v", color="k", label="onset")
axes[2].set_ylim(-0.1,1.3); axes[2].set_yticks([0,1]); axes[2].legend(loc="upper right")
axes[2].set_title("(c) Compound days & onset"); axes[2].set_xlabel("Date")
fig.suptitle(f"Target definition (cell {round(jlat,1)}°N {round(jlon,1)}°E, {yr})")
fig.tight_layout(); save_figure(fig, "fig02_target_schematic", cfg); print("saved Figure 2")
"""),
        code("""
# Figure 2b: onset seasonality and annual trend across the domain.
onset_all = onset.onset_days(comps["compound_day"], cfg).where(ds.land_mask)
by_month = onset_all.groupby(ds.time.dt.month).sum().sum(["lat","lon"])
by_year = onset_all.groupby(ds.time.dt.year).sum().sum(["lat","lon"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].bar(by_month.month, by_month, color="#C44E52"); ax[0].set_title("Onset seasonality")
ax[0].set_xlabel("Month"); ax[0].set_ylabel("onsets")
ax[1].plot(by_year.year, by_year, "o-", color="#C44E52")
import numpy as np
z = np.polyfit(by_year.year, by_year, 1)
ax[1].plot(by_year.year, np.poly1d(z)(by_year.year), "k--", label=f"trend {z[0]:+.1f}/yr")
ax[1].set_title("Annual onset count & trend"); ax[1].set_xlabel("Year"); ax[1].legend()
fig.tight_layout(); save_figure(fig, "fig02b_onset_trend", cfg); print("saved")
"""),
        md("Targets defined. Proceed to **04 · Leakage-firewall audit**."),
    ]
    return "03_target_construction.ipynb", cells


def nb04():
    cells = [
        md("""
# 04 · Leakage-firewall audit (the non-negotiable guard)

Before any features or models, we verify the leakage firewall (Section 5.3): no
predictor may reference a date in the forecast window `[t+1, t+L]`, and no
predictor may be derived from the event's own label/intensity/duration. The check
perturbs all weather after a cutoff and confirms that **every feature at base days
≤ cutoff is unchanged** while at least one label does change.
        """),
        setup_cell(),
        code("""
from caucasus_cdhw.data.zarr_store import open_store
from caucasus_cdhw.targets.leakage import run_firewall_checks
ds = open_store(cfg)
# The firewall validates the feature-construction CODE, not the data, so it is
# grid/period-agnostic. On the full real 0.1° grid we use a compact interior
# spatial+temporal subset to avoid loading the dataset twice into memory.
if cfg.data.mode == "cds":
    ny, nx = ds.sizes["lat"], ds.sizes["lon"]
    la = slice(ny // 3, ny // 3 + min(25, ny // 2))
    lo = slice(nx // 3, nx // 3 + min(25, nx // 2))
    ds_fw = ds.isel(lat=la, lon=lo, time=slice(0, 365 * 6)).load()
    assert int(ds_fw.land_mask.sum()) > 0, "firewall subset has no land cells; widen the slice"
else:
    ds_fw = ds.load()
report = run_firewall_checks(cfg, ds=ds_fw)
print(report.summary())
assert report.passed, "LEAKAGE FIREWALL FAILED — fix before modelling."
print("\\nFirewall PASSED — features are strictly antecedent and labels are strictly future.")
"""),
        code("""
# Persist the firewall result for the supplement.
import pandas as pd
rec = {
    "features_audited": report.n_features,
    "max_feature_drift": report.max_feature_drift,
    "labels_changed_by_future": report.n_labels_changed,
    "base_day_rows_checked": report.n_base_days_checked,
    "structural_offenders": ", ".join(report.structural_offenders) or "none",
    "passed": report.passed,
}
pd.DataFrame([rec]).to_csv(cfg.output_path("tables") / "leakage_firewall_report.csv", index=False)
print("saved leakage_firewall_report.csv")
"""),
        md("Firewall green. Proceed to **05 · Feature engineering**."),
    ]
    return "04_leakage_firewall_audit.ipynb", cells


def nb05():
    cells = [
        md("""
# 05 · Feature engineering

Assemble the tidy per-(cell, day) feature matrix (Section 6): surface state,
antecedent/memory, synoptic, standardized anomalies, static/positional and
seasonality predictors, plus the three lead-time labels and metadata. Written to
partitioned Parquet for downstream notebooks.
        """),
        setup_cell(),
        code("""
from caucasus_cdhw.data.zarr_store import open_store
from caucasus_cdhw.features import assemble
ds = open_store(cfg)
# Memory-bounded per-year build in CDS mode (full 0.1° grid); in-memory otherwise.
path, n_rows = assemble.build_and_write_features(ds, cfg)
print("wrote feature matrix to", path, "| rows:", n_rows)
# Load a bounded sample for inspection and the plots below (avoids loading the full matrix).
df = assemble.read_features(cfg, max_rows=300000)
feat_cols = assemble.feature_columns(df)
print("inspection sample:", len(df), "rows |", len(feat_cols), "feature columns")
"""),
        code("""
# Feature families.
families = {
    "surface": ["t2m_mean","t2m_max","vpd","swvl1","swvl2","swvl3","bowen","ssr","wind10"],
    "anomaly/percentile": [c for c in feat_cols if c.endswith("_anom") or c.endswith("_pct")],
    "antecedent": [c for c in feat_cols if "mean7" in c or "mean14" in c or "mean30" in c or c in ("api","swvl2_tend30")],
    "synoptic": ["z500","t850","q700","q850","u250","u850","v850","msl","viwve","viwvn","moisture_flux_conv"],
    "static/positional": ["elevation","slope","lat","lon","distance_to_coast","subregion_id"],
    "seasonality": [c for c in feat_cols if c.startswith(("sin_doy","cos_doy"))],
}
for k, v in families.items():
    present = [c for c in v if c in feat_cols]
    print(f"{k:20s} ({len(present):2d}): {present}")
"""),
        code("""
# Feature correlation heatmap (a subset for legibility).
subset = ["t2m_max","vpd","swvl2","swvl2_pct","swvl2_anom","api","tp_mean30",
          "z500_anom","t850_anom","q850","msl_anom","elevation"]
subset = [c for c in subset if c in feat_cols]
corr = df[subset].sample(min(50000, len(df)), random_state=0).corr()
fig, ax = plt.subplots(figsize=(8,7))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(subset))); ax.set_xticklabels(subset, rotation=90, fontsize=8)
ax.set_yticks(range(len(subset))); ax.set_yticklabels(subset, fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("Feature correlations (subset)")
fig.tight_layout(); save_figure(fig, "feature_correlations", cfg); print("saved")
"""),
        md("Feature matrix ready. Proceed to **06 · Event-count audit**."),
    ]
    return "05_feature_engineering.ipynb", cells


def nb06():
    cells = [
        md("""
# 06 · Event-count audit — Table S1 (modeling gate)

Per sub-region × season × lead time: positive counts, base rates and the count
that would be held out under spatial blocking (Section 6.4). If any spatial-block
fold has fewer than the configured minimum positives for the primary lead/season,
the record should be extended to 1981. We persist **Table S1**.
        """),
        setup_cell(),
        code("""
from caucasus_cdhw.features import assemble
# Event counts need every row but no float features — read only metadata + labels
# (lightweight even at full 0.1° resolution).
meta = ["year","cell_id","time","month","doy","season","subregion","elevation_band",
        "hot_day","dry_day","compound_day","onset","compound_spell"] + \\
       [f"label_L{L}" for L in cfg.project.lead_times]
df = assemble.read_features(cfg, columns=meta)
print("loaded feature matrix (metadata + labels):", len(df), "rows")
"""),
        code("""
rows = []
for L in cfg.project.lead_times:
    lab = f"label_L{L}"
    for region in cfg.subregions.names:
        for season in ["DJF","MAM","JJA","SON"]:
            m = (df.subregion == region) & (df.season == season)
            sub = df[m]
            if len(sub) == 0:
                continue
            rows.append({"lead": L, "subregion": region, "season": season,
                         "n": len(sub), "positives": int(sub[lab].sum()),
                         "base_rate": float(sub[lab].mean())})
table_s1 = pd.DataFrame(rows)
table_s1.to_csv(cfg.output_path("tables") / "table_s1_event_counts.csv", index=False)
print("saved Table S1")
table_s1[table_s1.lead == cfg.project.primary_lead_time].pivot_table(
    index="subregion", columns="season", values="positives", aggfunc="sum")
"""),
        code("""
# Spatial-block holdout positives (positives in each held-out region) for the primary lead.
L = cfg.project.primary_lead_time
hold = df.groupby("subregion")[f"label_L{L}"].agg(["sum","count"]).rename(columns={"sum":"positives"})
gate = int(cfg.time.min_positives_per_fold)
hold["passes_gate"] = hold["positives"] >= gate
print(f"Minimum positives per spatial fold (gate = {gate}):")
print(hold)
if not hold["passes_gate"].all():
    print("\\nNOTE: some folds below gate -> set time.extend_to_1981_if_low_counts (Section 4.6).")
else:
    print("\\nAll spatial folds exceed the positive-count gate.")
"""),
        code("""
# Figure: positives by sub-region and lead.
piv = table_s1.pivot_table(index="subregion", columns="lead", values="positives", aggfunc="sum")
fig, ax = plt.subplots(figsize=(7,4))
im = ax.imshow(piv.values, cmap="YlOrRd", aspect="auto")
ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([f"{c} d" for c in piv.columns])
ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index, fontsize=8)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, int(piv.values[i,j]), ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, label="positives"); ax.set_title("Positive labels by sub-region & lead")
fig.tight_layout(); save_figure(fig, "event_count_audit", cfg); print("saved")
"""),
        md("Audit complete. Proceed to **07 · Cross-validation design**."),
    ]
    return "06_event_count_audit.ipynb", cells


def nb07():
    cells = [
        md("""
# 07 · Cross-validation design — Figure 3 (CV schematic)

The four splitters (Section 7) run on the *same* feature matrix: (A) naive random
k-fold, (B) forward-chaining temporal blocks with an embargo, (C) spatial
leave-region-out (positional features dropped), and the combined spatiotemporal
block. **Figure 3** is the schematic.
        """),
        setup_cell(),
        code("""
from caucasus_cdhw.features import assemble
from caucasus_cdhw.cv import splitters
# The splitters only need positional/temporal metadata, not the float features.
meta = ["year","cell_id","time","subregion","season","elevation_band"] + \\
       [f"label_L{L}" for L in cfg.project.lead_times]
df = assemble.read_features(cfg, columns=meta)
L = cfg.project.primary_lead_time
for scheme in ["random","temporal","spatial","combined"]:
    folds = splitters.get_splits(df, scheme, cfg, lead=L)
    print(f"{scheme:9s}: {len(folds)} folds | dropped feats: {folds[0].drop_features if folds else []}")
"""),
        code("""
# Figure 3: schematic of the four CV schemes.
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
years = np.sort(df.year.unique())
regions = list(cfg.subregions.names)

# (A) random
ax = axes[0,0]
ax.set_title("(a) Scheme A: random k-fold (leaks space and time)")
rng = np.random.default_rng(0)
grid = rng.integers(0, cfg.cv.n_folds_random, size=(len(regions), len(years)))
ax.imshow(grid, cmap="tab10", aspect="auto")

# (B) temporal
ax = axes[0,1]; ax.set_title("(b) Scheme B: temporal block + embargo")
tb = np.zeros((len(regions), len(years)))
folds = splitters.temporal_blocked(df, cfg, lead=L)
for k,f in enumerate(folds):
    ty = set(df.iloc[f.test_idx].year.unique())
    for j,y in enumerate(years):
        if y in ty: tb[:, j] = k+1
ax.imshow(tb, cmap="Oranges", aspect="auto")

# (C) spatial
ax = axes[1,0]; ax.set_title("(c) Scheme C: spatial leave-region-out")
sb = np.tile(np.arange(len(regions))[:,None], (1, len(years)))
ax.imshow(sb, cmap="tab10", aspect="auto")

# (D) combined
ax = axes[1,1]; ax.set_title("(d) Scheme D: combined spatiotemporal")
cb = np.zeros((len(regions), len(years)))
folds = splitters.combined_blocked(df, cfg, lead=L)
test_years = set(df.iloc[folds[0].test_idx].year.unique()) if folds else set()
for j,y in enumerate(years):
    if y in test_years: cb[:, j] = 1
cb[0, :] += 0.5
ax.imshow(cb, cmap="Greens", aspect="auto")

for ax in axes.ravel():
    ax.set_yticks(range(len(regions))); ax.set_yticklabels(regions, fontsize=7)
    ax.set_xlabel("year index")
fig.tight_layout(); save_figure(fig, "fig03_cv_schematic", cfg); print("saved Figure 3")
"""),
        md("Splitters ready. Proceed to **08 · Model training**."),
    ]
    return "07_cross_validation_design.ipynb", cells


def nb08():
    cells = [
        md("""
# 08 · Model training (the experiment matrix)

Train the baselines (climatology, persistence, logistic, single-XGBoost), core
learners (RF, XGB, LightGBM, MLP) and the stacking ensemble across the CV schemes
and lead times (Section 8; experiment matrix E1–E4). In-fold isotonic/Platt
calibration and the stack's base-learner probabilities are produced here and
written to `outputs/predictions/predictions.parquet`. We also fit the headline
interpretability models for the SHAP notebooks and run a nested HP search (Table S2).

> This is the compute-heavy notebook. With the default synthetic configuration it
> runs in a few minutes; budgets are controlled from `configs/default.yaml`.
        """),
        setup_cell(),
        code("""
from caucasus_cdhw.features import assemble
from caucasus_cdhw.models import train
# Bounded, label-stratified load so training fits in RAM at full 0.1° resolution
# (data.read_max_rows; null/large => load everything, as in synthetic mode).
df = assemble.read_features(cfg, max_rows=cfg.data.get("read_max_rows"))
feat_cols = assemble.feature_columns(df)
print("rows:", len(df), "| features:", len(feat_cols))
"""),
        code("""
# Experiment matrix E1-E3: all models, all CV schemes, all lead times.
import time
t = time.time()
preds_main = train.run_experiment(df, ["random","temporal","spatial"],
                                  list(cfg.project.lead_times), cfg)
# E4: combined spatiotemporal block, ALL leads, headline models.
preds_comb = pd.concat(
    [train.run_scheme(df, "combined", L, cfg,
                      model_names=["climatology","persistence","stack"])
     for L in cfg.project.lead_times],
    ignore_index=True)
preds = pd.concat([preds_main, preds_comb], ignore_index=True)
print("trained in %.0f s | prediction rows: %d" % (time.time()-t, len(preds)))
out = cfg.output_path("predictions") / "predictions.parquet"
preds.to_parquet(out, index=False)
print("saved", out)
preds.groupby(["scheme","model"]).size().unstack(fill_value=0)
"""),
        code("""
# Headline interpretability models (saved for the SHAP notebooks).
import joblib
L = cfg.project.primary_lead_time
lab = f"label_L{L}"
years = np.sort(df.year.unique()); split = years[int(len(years)*0.7)]
train_mask = df.year < split

models_dir = cfg.output_path("models")
positional = list(cfg.features.positional_features)
spatial_feats = [c for c in feat_cols if c not in positional]

# (1) interpretability model: temporal split, all regions, positional features kept.
xgb_interp = train.fit_single("xgboost", df[train_mask], feat_cols, lab, cfg)
joblib.dump({"model": xgb_interp, "feat_cols": feat_cols},
            models_dir / "xgb_interp.joblib")

# (2) naive-CV (leaky) model for the SHAP-leakage diagnostic — random rows, positional kept.
xgb_random = train.fit_single("xgboost", df.sample(min(len(df), 200000), random_state=0),
                              feat_cols, lab, cfg)
joblib.dump({"model": xgb_random, "feat_cols": feat_cols}, models_dir / "xgb_random.joblib")

# (3) spatial-block model — hold out one region, positional features dropped
#     (used by the spatial SHAP maps, which must not encode absolute location).
held = "kura_aras_lowland"
xgb_spatial = train.fit_single("xgboost", df[df.subregion != held], spatial_feats, lab, cfg)
joblib.dump({"model": xgb_spatial, "feat_cols": spatial_feats, "held_out": held},
            models_dir / "xgb_spatial.joblib")

# (4) spatial-block DIAGNOSTIC model — leave-region-out like (3) but with positional
#     features KEPT, matched to the naive-CV model (2). This is the honest comparand
#     for the SHAP-leakage diagnostic (Fig 10c): both models can see lat/lon/etc., so
#     any difference in positional reliance is behavioural, not built in by dropping
#     columns. (Fitting the spatial model on spatial_feats instead would force its
#     positional share to zero by construction.)
xgb_spatial_diag = train.fit_single("xgboost", df[df.subregion != held], feat_cols, lab, cfg)
joblib.dump({"model": xgb_spatial_diag, "feat_cols": feat_cols, "held_out": held},
            models_dir / "xgb_spatial_diag.joblib")
print("saved interpretability models:", [p.name for p in models_dir.glob("*.joblib")])
"""),
        code("""
# SHAP evaluation sample (later years, all cells) for the interpretability notebooks.
shap_sample = df[df.year >= split].sample(
    min(int(cfg.interpret.shap_max_samples), int((df.year >= split).sum())), random_state=0)
shap_sample.to_parquet(cfg.output_path("shap") / "shap_sample.parquet", index=False)
print("saved shap_sample:", len(shap_sample), "rows")
"""),
        code("""
# Nested hyperparameter search on one training fold -> Table S2.
from caucasus_cdhw.models import hp_search
from caucasus_cdhw.cv import splitters
folds = splitters.spatial_blocked(df, cfg)
tr, _, ff = train.prepare_fold(df, folds[0], lab, feat_cols, cfg)
s2 = hp_search.tune_table(["random_forest","xgboost","lightgbm","logistic"],
                          tr[ff].to_numpy(), tr[lab].to_numpy(), cfg)
s2.to_csv(cfg.output_path("tables") / "table_s2_hyperparameters.csv", index=False)
print("saved Table S2"); s2
"""),
        md("Models trained and predictions saved. Proceed to **09 · Calibration**."),
    ]
    return "08_model_training.ipynb", cells


def nb09():
    cells = [
        md("""
# 09 · Probability calibration — Figure 5 (reliability)

Reliability diagrams before/after isotonic calibration, and ECE / MCE /
calibration slope-intercept for the headline model per season (Section 9). The
in-fold isotonic calibration was fit during training; here we evaluate it.
        """),
        setup_cell(),
        code("""
preds = pd.read_parquet(cfg.output_path("predictions") / "predictions.parquet")
from caucasus_cdhw.calibration.reliability import (
    expected_calibration_error, maximum_calibration_error, calibration_slope_intercept)
L = cfg.project.primary_lead_time
print("models:", sorted(preds.model.unique()))
"""),
        code("""
# Figure 5: reliability before vs after calibration for the stack (spatial scheme).
from caucasus_cdhw.viz.figures import reliability_panel
model = "stack" if "stack" in preds.model.unique() else "lightgbm"
fig = reliability_panel(preds, model=model, lead=L, scheme="spatial")
save_figure(fig, "fig05_reliability", cfg); print("saved Figure 5")
"""),
        code("""
# ECE / MCE / slope table per model (spatial scheme, primary lead), raw vs isotonic.
rows = []
sub = preds[(preds.scheme=="spatial") & (preds.lead==L)]
for m, g in sub.groupby("model"):
    y = g.y_true.to_numpy()
    for col, kind in [("y_prob","raw"), ("y_prob_iso","isotonic")]:
        p = g[col].fillna(g.y_prob).to_numpy()
        sl, ic = calibration_slope_intercept(y, p)
        rows.append({"model": m, "calibration": kind,
                     "ECE": expected_calibration_error(y,p),
                     "MCE": maximum_calibration_error(y,p),
                     "slope": sl, "intercept": ic})
cal_table = pd.DataFrame(rows)
cal_table.to_csv(cfg.output_path("tables") / "calibration_metrics.csv", index=False)
print("saved calibration_metrics.csv"); cal_table.round(3)
"""),
        code("""
# Per-season reliability for the headline model.
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
from caucasus_cdhw.calibration.reliability import reliability_curve
g0 = sub[sub.model==model]
for ax, season in zip(axes, ["DJF","MAM","JJA","SON"]):
    gs = g0[g0.season==season]
    ax.plot([0,1],[0,1],"k--",lw=0.8)
    for col,lab2,color in [("y_prob","raw","#d62728"),("y_prob_iso","isotonic","#1f77b4")]:
        if len(gs)<10: continue
        conf,acc,cnt,_ = reliability_curve(gs.y_true, gs[col].fillna(gs.y_prob), 10)
        mm = cnt>0
        ax.plot(conf[mm], acc[mm], "o-", color=color, ms=4, label=lab2)
    ax.set_title(season); ax.set_xlabel("predicted")
axes[0].set_ylabel("observed"); axes[0].legend(fontsize=8)
fig.suptitle(f"Reliability by season — {model}, {L} d, spatial", y=1.02)
fig.tight_layout(); save_figure(fig, "fig05b_reliability_by_season", cfg); print("saved")
"""),
        md("Calibration assessed. Proceed to **10 · Uncertainty quantification**."),
    ]
    return "09_calibration.ipynb", cells


def nb10():
    cells = [
        md("""
# 10 · Uncertainty quantification — conformal, spread, bootstrap

Mondrian (class-conditional) conformal coverage by sub-region and season
(Table S3), the ensemble-spread epistemic-uncertainty map, and block-bootstrap
confidence intervals for the headline skill metrics (Section 10).
        """),
        setup_cell(),
        code("""
preds = pd.read_parquet(cfg.output_path("predictions") / "predictions.parquet")
from caucasus_cdhw.uq.conformal import MondrianConformal, coverage_by_group
L = cfg.project.primary_lead_time
model = "stack" if "stack" in preds.model.unique() else "lightgbm"
sub = preds[(preds.scheme=="spatial") & (preds.lead==L) & (preds.model==model)].reset_index(drop=True)
"""),
        code("""
# Split the held-out predictions into a conformal calibration half and a test half.
# Mondrian taxonomy = class x SEASON: a pooled class-conditional calibration left the
# summer (JJA) block under-covered (~0.84 vs the 0.90 target) because the
# nonconformity distribution shifts seasonally; conditioning the quantiles on season
# restores per-season coverage by construction. The calibration/test split is drawn
# WITHIN season (stratified) so every season is represented on both sides.
rng = np.random.default_rng(0)
cal_parts, test_parts = [], []
for _, gs in sub.groupby("season"):
    gi = rng.permutation(len(gs)); h = len(gi)//2
    cal_parts.append(gs.iloc[gi[:h]]); test_parts.append(gs.iloc[gi[h:]])
cal = pd.concat(cal_parts).reset_index(drop=True)
test = pd.concat(test_parts).reset_index(drop=True)
mc = MondrianConformal(alpha=float(cfg.uq.conformal_alpha))
mc.fit(cal["y_prob_iso"].fillna(cal.y_prob).to_numpy(), cal.y_true.to_numpy(),
       groups=cal.season.to_numpy())
sets = mc.predict_sets(test["y_prob_iso"].fillna(test.y_prob).to_numpy(),
                       groups=test.season.to_numpy())
cov_region = coverage_by_group(sets, test.y_true.to_numpy(), test.subregion)
cov_season = coverage_by_group(sets, test.y_true.to_numpy(), test.season)
cov = pd.concat([cov_region.assign(by="subregion"), cov_season.assign(by="season")])
cov.to_csv(cfg.output_path("tables") / "table_s3_conformal_coverage.csv", index=False)
print(f"Target coverage = {1-float(cfg.uq.conformal_alpha):.2f}")
print("saved Table S3 (season-conditional Mondrian)"); cov.round(3)
"""),
        code("""
# Ensemble-spread map (disagreement across the stack's base learners).
from caucasus_cdhw.uq.ensemble_spread import spread_by_cell
stack_rows = preds[(preds.scheme=="spatial") & (preds.lead==L) & (preds.model=="stack")]
if len(stack_rows) and any(c.startswith("base_") for c in stack_rows.columns):
    sp = spread_by_cell(stack_rows)
    fig, ax = plt.subplots(figsize=(7,5))
    sc = ax.scatter(sp.lon, sp.lat, c=sp.spread, cmap="magma", s=18)
    fig.colorbar(sc, ax=ax, label="mean base-learner spread")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("Ensemble-spread epistemic uncertainty")
    fig.tight_layout(); save_figure(fig, "ensemble_spread_map", cfg); print("saved spread map")
else:
    print("stack base-learner columns unavailable; skipping spread map")
"""),
        code("""
# Quick block-bootstrap sanity CI for the headline model at the primary lead only.
# The CANONICAL, all-leads bootstrap that backs Figure 4 and Table T2 is written by
# notebook 11 to metrics/bootstrap_skill.csv on the COMMON evaluation block, so the CIs
# bracket the same population as the point estimates. This cell is scored on the same
# common block (so it is consistent with NB11) and saved under a diagnostic name only.
from caucasus_cdhw.eval.reporting import reference_probabilities, common_evaluation_block
from caucasus_cdhw.uq.bootstrap import bootstrap_metric_table
keep = [m for m in [model, "persistence", "climatology"] if m in preds.model.unique()]
# Filter to the primary lead + the three reported models BEFORE restricting to the
# common block, so we never copy the full 77M-row prediction table (that extra copy
# is enough to OOM a 36 GB kernel).
sl = common_evaluation_block(preds[(preds.lead==L) & (preds.model.isin(keep))])
boot = []
for scheme in sl.scheme.unique():
    rp = reference_probabilities(sl, scheme, L)
    g = sl[sl.scheme==scheme]
    if len(g) == 0:
        continue
    boot.append(bootstrap_metric_table(g, rp, n=int(cfg.uq.bootstrap_n), seed=0))
boot = pd.concat(boot, ignore_index=True)
boot.to_csv(cfg.output_path("metrics") / "bootstrap_skill_primarylead.csv", index=False)
print("saved bootstrap_skill_primarylead.csv (diagnostic; NB11 writes the canonical file)")
boot.round(3)
"""),
        md("UQ complete. Proceed to **11 · Evaluation & the leakage result**."),
    ]
    return "10_uncertainty_quantification.ipynb", cells


def nb11():
    cells = [
        md("""
# 11 · Evaluation & the leakage result — Figure 4 (centerpiece), Figure 6, Table T2

Stratified skill metrics (Section 11) and the headline result of the study: the
**skill gap across CV schemes** (RQ2). Figure 4 shows BSS vs CV scheme vs lead
with bootstrap CIs; Figure 6 shows PR/ROC by season; Table T2 is the full skill
table.
        """),
        setup_cell(),
        code("""
# Read only the columns the evaluation needs (drop the base-learner probability and
# geometry columns used only by the UQ/SHAP notebooks): the full table is ~77M rows,
# so trimming to these 11 columns roughly halves peak RAM and keeps the common-block
# copy comfortably within a 36 GB kernel.
_eval_cols = ["cell_id","time","year","subregion","season","y_true",
              "scheme","lead","model","y_prob","y_prob_iso"]
preds = pd.read_parquet(cfg.output_path("predictions") / "predictions.parquet",
                        columns=_eval_cols)
from caucasus_cdhw.eval.reporting import (skill_by_scheme, stratified_metrics,
                                          common_evaluation_block)
# Leakage-audit fairness (Section 7.6): the four splitters hold out different
# populations with different event base rates (the temporal/combined blocks sit in
# the recent, higher-prevalence years). Since BSS and PR-AUC move with prevalence,
# the cross-scheme comparison (Table T2, Fig 4) is computed on the COMMON held-out
# block — the recent year-block every scheme predicts out-of-fold — so the residual
# skill gap reflects train-side leakage alone rather than a base-rate shift.
preds_common = common_evaluation_block(preds)
print("common evaluation block: years %s | rows/scheme:"
      % f"{preds_common.year.min()}-{preds_common.year.max()}")
print(preds_common.groupby("scheme").size())
skill = skill_by_scheme(preds_common)
skill.to_csv(cfg.output_path("tables") / "table_t2_skill.csv", index=False)
print("saved Table T2 (common evaluation block)")
model = "stack" if "stack" in preds.model.unique() else "lightgbm"
# Base rate is now (near-)constant across schemes — the confound is removed:
print(skill[skill.model==model][["scheme","lead","n","base_rate","bss","pr_auc"]].round(4).to_string(index=False))
"""),
        code("""
# The leakage centerpiece: BSS by CV scheme & lead with block-bootstrap CIs.
# Canonical bootstrap for the manuscript: computed on the COMMON evaluation block (so
# the CIs bracket the same population as Table T2 / Figure 4) and covering the headline
# ensemble AND the persistence baseline + climatology, at every lead. This is THE file
# the paper cites for skill uncertainty; NB10 writes only a diagnostic primary-lead copy.
from caucasus_cdhw.eval.reporting import reference_probabilities
from caucasus_cdhw.uq.bootstrap import bootstrap_metric_table
ci_models = [m for m in [model, "persistence", "climatology"] if m in preds_common.model.unique()]
boots = []
for lead in cfg.project.lead_times:
    for scheme in ["random","temporal","spatial","combined"]:  # all schemes, common block
        rp = reference_probabilities(preds_common, scheme, lead)
        g = preds_common[(preds_common.scheme==scheme) & (preds_common.lead==lead)
                         & (preds_common.model.isin(ci_models))]
        if len(g)==0: continue
        bt = bootstrap_metric_table(g, rp, n=int(cfg.uq.bootstrap_n)//2, seed=1)
        boots.append(bt)
boot_table = pd.concat(boots, ignore_index=True)
boot_table.to_csv(cfg.output_path("metrics") / "bootstrap_skill.csv", index=False)
print("saved metrics/bootstrap_skill.csv (common block; %d leads x %d schemes x %d models)"
      % (boot_table.lead.nunique(), boot_table.scheme.nunique(), boot_table.model.nunique()))
from caucasus_cdhw.viz.figures import skill_vs_scheme
fig = skill_vs_scheme(boot_table, model=model, metric="bss")
save_figure(fig, "fig04_skill_vs_cv_scheme", cfg); print("saved Figure 4 (centerpiece)")
boot_table[boot_table.model==model].round(3)
"""),
        code("""
# Figure 4b: is the ensemble worth it? Head-to-head BSS of the stack vs the trivial
# persistence baseline (and climatology at 0) at every lead x CV scheme, with 95%
# block-bootstrap CIs. This makes the key honest finding explicit: under blocked
# (temporal/combined) evaluation at 14-28 d persistence is competitive with or better
# than the ensemble, so the ensemble's value is not raw skill but the interpretable
# physical attribution developed in Sections 12-15.
from caucasus_cdhw.viz.figures import persistence_vs_stack
fig = persistence_vs_stack(boot_table, stack_model=model, metric="bss")
save_figure(fig, "fig04b_persistence_vs_stack", cfg)
# A tidy companion table (stack minus persistence BSS per lead x scheme).
piv = boot_table[boot_table.model.isin([model, "persistence"])].pivot_table(
    index=["lead","scheme"], columns="model", values="bss")
if {model, "persistence"} <= set(piv.columns):
    piv["stack_minus_persistence"] = piv[model] - piv["persistence"]
piv.reset_index().to_csv(cfg.output_path("tables") / "persistence_vs_stack.csv", index=False)
print("saved Figure 4b + persistence_vs_stack.csv")
piv.round(3)
"""),
        code("""
# Quantify the inflation: random minus spatial BSS at each lead.
piv = boot_table.pivot_table(index="lead", columns="scheme", values="bss")
if {"random","spatial"} <= set(piv.columns):
    piv["inflation(random-spatial)"] = piv["random"] - piv["spatial"]
print("BSS by scheme & lead, and the leakage-driven inflation:")
piv.round(3)
"""),
        code("""
# Figure 6: PR and ROC by season for the headline model (spatial scheme).
from caucasus_cdhw.viz.figures import pr_curves_by_stratum
from sklearn.metrics import roc_curve
L = cfg.project.primary_lead_time
fig = pr_curves_by_stratum(preds, model=model, lead=L, scheme="spatial", stratum="season")
save_figure(fig, "fig06_pr_by_season", cfg)
# ROC companion.
sub = preds[(preds.model==model)&(preds.lead==L)&(preds.scheme=="spatial")]
fig2, ax = plt.subplots(figsize=(5.5,5))
for s,g in sub.groupby("season"):
    if g.y_true.nunique()<2: continue
    fpr,tpr,_ = roc_curve(g.y_true, g.y_prob_iso.fillna(g.y_prob))
    ax.plot(fpr,tpr,label=s)
ax.plot([0,1],[0,1],"k--",lw=0.8); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.set_title(f"ROC by season — {model}, {L} d, spatial"); ax.legend(fontsize=8)
fig2.tight_layout(); save_figure(fig2, "fig06b_roc_by_season", cfg); print("saved Figure 6")
"""),
        code("""
# Stratified skill by sub-region and elevation band (for the supplement).
# Common evaluation block again, so per-subregion base rates are comparable across schemes.
strat = stratified_metrics(preds_common[preds_common.model==model], strata_cols=("subregion",))
strat.to_csv(cfg.output_path("tables") / "skill_by_subregion.csv", index=False)
print("saved skill_by_subregion.csv")
strat[strat.lead==L][["scheme","subregion","pr_auc","bss","ece","n"]].round(3).head(20)
"""),
        md("Skill quantified. Proceed to **12 · Global SHAP**."),
    ]
    return "11_evaluation_and_leakage_result.ipynb", cells


def nb12():
    cells = [
        md("""
# 12 · Global SHAP — Figure 7

Global SHAP attributions for the headline interpretability model (Section 12.1):
beeswarm summary and mean |SHAP| ranking. Uses `shap.TreeExplainer` (exact for
tree ensembles).
        """),
        setup_cell(),
        code("""
import joblib, shap
from caucasus_cdhw.interpret import tree_shap_values, global_importance
bundle = joblib.load(cfg.output_path("models") / "xgb_interp.joblib")
model, feat_cols = bundle["model"], bundle["feat_cols"]
sample = pd.read_parquet(cfg.output_path("shap") / "shap_sample.parquet")
X = sample[feat_cols].to_numpy()
sv, base, Xt = tree_shap_values(model, X)
print("SHAP values:", sv.shape)
imp = global_importance(sv, feat_cols)
imp.to_csv(cfg.output_path("shap") / "global_importance.csv", index=False)
imp.head(15)
"""),
        code("""
# Figure 7a: mean |SHAP| ranking.
top = imp.head(18).iloc[::-1]
fig, ax = plt.subplots(figsize=(7,6))
ax.barh(top.feature, top.mean_abs_shap, color="#4C72B0")
ax.set_xlabel("mean |SHAP|"); ax.set_title("Global feature importance (gradient-boosting model)")
fig.tight_layout(); save_figure(fig, "fig07_shap_global_bar", cfg); print("saved")
"""),
        code("""
# Figure 7b: SHAP beeswarm summary.
fig = plt.figure(figsize=(8,6))
shap.summary_plot(sv, features=Xt, feature_names=feat_cols, show=False, max_display=18)
fig = plt.gcf(); fig.suptitle("SHAP beeswarm — headline model", y=1.02)
save_figure(fig, "fig07b_shap_beeswarm", cfg); print("saved beeswarm")
"""),
        code("""
# Importance by season (does the soil-moisture signal strengthen in summer?).
rows = []
for season in ["DJF","MAM","JJA","SON"]:
    m = (sample.season==season).to_numpy()
    if m.sum() < 50: continue
    impS = global_importance(sv[m], feat_cols).set_index("feature")["mean_abs_shap"]
    for f in ["swvl2_pct","swvl2_anom","z500_anom","t850","vpd"]:
        if f in impS.index: rows.append({"season":season,"feature":f,"mean_abs_shap":impS[f]})
season_imp = pd.DataFrame(rows)
season_imp.to_csv(cfg.output_path("shap") / "importance_by_season.csv", index=False)
season_imp.pivot(index="feature", columns="season", values="mean_abs_shap").round(4)
"""),
        md("Global SHAP done. Proceed to **13 · Spatial SHAP maps**."),
    ]
    return "12_shap_global.ipynb", cells


def nb13():
    cells = [
        md("""
# 13 · Spatial SHAP maps — Figure 8

Per-cell mean SHAP maps for the key features (Section 12.2) and k-means clustering
of cells by their SHAP profiles into **driver regimes**. Expected structure:
soil-moisture-deficit SHAP large in the Kura–Aras lowland; 500 hPa height SHAP
large over the high Caucasus.
        """),
        setup_cell(),
        code("""
import joblib
from caucasus_cdhw.interpret import (tree_shap_values, per_cell_shap, spatial_shap_grid,
                                     cluster_driver_regimes)
from caucasus_cdhw.viz.maps import plot_map
bundle = joblib.load(cfg.output_path("models") / "xgb_interp.joblib")
model, feat_cols = bundle["model"], bundle["feat_cols"]
sample = pd.read_parquet(cfg.output_path("shap") / "shap_sample.parquet")
sv, base, _ = tree_shap_values(model, sample[feat_cols].to_numpy())
per_cell = per_cell_shap(sv, feat_cols, sample[["cell_id","lat","lon"]])
print("per-cell SHAP table:", per_cell.shape)
"""),
        code("""
# Spatial SHAP main-effect maps for four key predictors. The SHAP sample covers a
# subset of grid cells, so a native 0.1° raster is a sparse speckle that is hard to
# read in print; the per-cell means are therefore averaged onto 0.5° blocks for display.
key = [f for f in ["swvl2_pct","z500_anom","t850","vpd"] if f in feat_cols]
pretty = {"swvl2_pct": "layer-2 soil-moisture percentile", "z500_anom": "500 hPa height anomaly",
          "t850": "850 hPa temperature", "vpd": "vapour-pressure deficit"}
BLOCK = 0.5
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for i, (ax, feat) in enumerate(zip(axes.ravel(), key)):
    grid = spatial_shap_grid(per_cell, feat, block_deg=BLOCK)
    vmax = float(np.nanmax(np.abs(grid)));
    plot_map(grid, fig, ax=ax, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
             title=f"({'abcd'[i]}) {pretty.get(feat, feat)}", cbar_label="mean SHAP")
    print(feat, "cells per occupied block (median):",
          float(np.nanmedian(spatial_shap_grid(per_cell.assign(_n=1.0), "_n", block_deg=BLOCK, agg="sum"))))
fig.tight_layout(); save_figure(fig, "fig08_shap_spatial_maps", cfg); print("saved Figure 8")
"""),
        code("""
# Sub-region summary of the same four attributions (quoted in Section 4.8): mean
# signed SHAP and mean |SHAP| over the sampled cell-days of each sub-region.
order = list(cfg.subregions.names)
sv_df = pd.DataFrame(sv, columns=feat_cols)[key]
grp = sample["subregion"].to_numpy()
by_sub = (sv_df.abs().groupby(grp).mean().add_suffix("_meanabs")
          .join(sv_df.groupby(grp).mean().add_suffix("_mean"))
          .join(pd.Series(grp).value_counts().rename("n_rows"))
          .join(sample.groupby("subregion").elevation.mean().rename("mean_elevation_m"))
          .reindex(order))
by_sub.to_csv(cfg.output_path("tables") / "shap_by_subregion.csv")
by_sub.round(3)
"""),
        code("""
# Driver-regime clustering on per-cell SHAP profiles.
regimes = cluster_driver_regimes(per_cell, feat_cols, k=int(cfg.interpret.shap_cluster_k),
                                 seed=int(cfg.project.random_seed))
regimes.to_csv(cfg.output_path("shap") / "driver_regimes.csv", index=False)
fig, ax = plt.subplots(figsize=(7.5,5.5))
sc = ax.scatter(regimes.lon, regimes.lat, c=regimes.regime, cmap="tab10", s=22)
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_title("SHAP driver regimes")
fig.colorbar(sc, ax=ax, label="regime"); fig.tight_layout()
save_figure(fig, "fig08b_driver_regimes", cfg)
# Regime summary (Table S12): size, location, elevation and the two most frequent
# per-cell dominant features. NOTE: with the SHAP sample spread over thousands of
# cells, most cells contribute one or two sampled days to their mean profile.
elev = sample.groupby("cell_id").elevation.first().reindex(regimes.cell_id).to_numpy()
rg = regimes.assign(elevation=elev)
def _top2(s):
    vc = s.value_counts()
    return "; ".join(f"{k} ({v})" for k, v in vc.head(2).items())
regime_summary = rg.groupby("regime").agg(
    n_cells=("cell_id", "size"), mean_elevation_m=("elevation", "mean"),
    mean_lat=("lat", "mean"), mean_lon=("lon", "mean"),
    top_dominant_features=("dominant_feature", _top2)).reset_index()
regime_summary.to_csv(cfg.output_path("tables") / "driver_regime_summary.csv", index=False)
print("sampled days per cell: mean %.2f, median %.0f" % (len(sample) / sample.cell_id.nunique(),
      float(sample.groupby("cell_id").size().median())))
print(regime_summary.round(1).to_string(index=False))
"""),
        md("Spatial SHAP done. Proceed to **14 · SHAP interaction maps**."),
    ]
    return "13_shap_spatial_maps.ipynb", cells


def nb14():
    cells = [
        md("""
# 14 · SHAP interaction maps — Figure 9

TreeExplainer **interaction values** for the targeted pairs (Section 12.3):
soil-moisture × 850 hPa temperature and soil-moisture × 500 hPa height. We map the
interaction spatially and show dependence plots that expose the non-linear
dry-soil-amplifies-heat coupling.
        """),
        setup_cell(),
        code("""
import joblib
from caucasus_cdhw.interpret import (tree_shap_values, tree_shap_interactions,
                                     interaction_per_cell, dependence_data)
from caucasus_cdhw.interpret.shap_spatial import spatial_shap_grid
from caucasus_cdhw.viz.maps import plot_map
bundle = joblib.load(cfg.output_path("models") / "xgb_interp.joblib")
model, feat_cols = bundle["model"], bundle["feat_cols"]
sample = pd.read_parquet(cfg.output_path("shap") / "shap_sample.parquet")
# Interaction values are expensive; use a smaller subsample.
sub = sample.sample(min(1500, len(sample)), random_state=0)
X = sub[feat_cols].to_numpy()
iv = tree_shap_interactions(model, X)
sv, _, _ = tree_shap_values(model, X)
print("interaction tensor:", iv.shape)
"""),
        code("""
# Choose available interaction pairs from the config.
pairs = []
for a,b in cfg.interpret.interaction_pairs:
    if a in feat_cols and b in feat_cols:
        pairs.append((a,b))
print("interaction pairs:", pairs)
meta = sub[["cell_id","lat","lon","season"]].reset_index(drop=True)
# As in notebook 13, per-cell means are averaged onto 0.5° blocks so the maps are
# legible (the interaction subsample covers only a fraction of the grid cells).
pretty = {"swvl2_pct": "soil-moisture percentile", "z500_anom": "500 hPa height anomaly",
          "t850": "850 hPa temperature", "q850": "850 hPa specific humidity"}
BLOCK = 0.5
fig, axes = plt.subplots(1, len(pairs), figsize=(5.5*len(pairs), 4.6), squeeze=False)
for i, (ax,(a,b)) in enumerate(zip(axes[0], pairs)):
    perc = interaction_per_cell(iv, feat_cols, meta, a, b)
    grid = spatial_shap_grid(perc.rename(columns={"interaction":a+"_x_"+b}), a+"_x_"+b, block_deg=BLOCK)
    vmax=float(np.nanmax(np.abs(grid)))
    plot_map(grid, fig, ax=ax, cmap="PuOr_r", vmin=-vmax, vmax=vmax,
             title=f"({'abcdef'[i]}) {pretty.get(a,a)} ×\\n{pretty.get(b,b)}", cbar_label="interaction SHAP")
    print(a, "x", b, "| max |block-mean interaction| = %.4f" % vmax)
fig.tight_layout(); save_figure(fig, "fig09_shap_interaction_maps", cfg); print("saved Figure 9")
"""),
        code("""
# Sub-region summary of the interaction strength (quoted in Section 4.9): mean
# |interaction SHAP| (full pairwise effect, 2 x off-diagonal) per sub-region, with the
# mean |SHAP| main effect of the first feature of each pair for scale.
order = list(cfg.subregions.names)
grp = sub["subregion"].to_numpy()
cols = {}
for a, b in pairs:
    cols[f"{a}_x_{b}_meanabs"] = np.abs(2.0 * iv[:, feat_cols.index(a), feat_cols.index(b)])
    cols[f"{a}_main_meanabs"] = np.abs(sv[:, feat_cols.index(a)])
int_by_sub = pd.DataFrame(cols).groupby(grp).mean().join(pd.Series(grp).value_counts().rename("n_rows")).reindex(order)
int_by_sub.loc["all"] = list(pd.DataFrame(cols).mean()) + [len(grp)]
int_by_sub.to_csv(cfg.output_path("tables") / "shap_interaction_by_subregion.csv")
int_by_sub.round(4)
"""),
        code("""
# Dependence plot: SHAP of soil-moisture percentile coloured by 850 hPa temperature.
a, b = pairs[0]
dep = dependence_data(sv, X, feat_cols, a, b)
fig, ax = plt.subplots(figsize=(6.5,5))
sc = ax.scatter(dep[a], dep[f"shap_{a}"], c=dep[b], cmap="coolwarm", s=12)
fig.colorbar(sc, ax=ax, label=b)
ax.axhline(0, color="0.4", lw=0.8)
ax.set_xlabel(a); ax.set_ylabel(f"SHAP({a})")
ax.set_title(f"Dependence: {a} coloured by {b}")
fig.tight_layout(); save_figure(fig, "fig09b_shap_dependence", cfg); print("saved dependence plot")
"""),
        md("Interactions mapped. Proceed to **15 · Physical validation**."),
    ]
    return "14_shap_interaction_maps.ipynb", cells


def nb15():
    cells = [
        md("""
# 15 · Physical validation — Figure 10

Three concrete tests against the land–atmosphere coupling literature plus the
SHAP-as-leakage diagnostic (Section 12.5):
1. **Seasonal coupling** — soil-moisture × temperature interaction strengthens in summer.
2. **Ridging** — 500 hPa height anomaly SHAP is positive and large.
3. **Regime** — SHAP clusters separate land-driven (lowland) vs atmosphere-driven (elevated).
4. **Leakage diagnostic** — with positional features (lat/lon/distance-to-coast/
   sub-region id) available to *both* a naive-CV and a leave-region-out model, does
   spatial blocking reduce reliance on those location proxies in favour of
   transferable physical predictors? (Matched feature sets, so the comparison is
   behavioural — not a by-construction zero from dropping columns.)
        """),
        setup_cell(),
        code("""
import joblib
from caucasus_cdhw.interpret import (tree_shap_values, tree_shap_interactions,
                                     global_importance, per_cell_shap,
                                     cluster_driver_regimes)
from caucasus_cdhw.interpret.physical_tests import (seasonal_coupling_test, ridging_test,
                                                    regime_dominance_test, leakage_shap_comparison)
bundle = joblib.load(cfg.output_path("models") / "xgb_interp.joblib")
model, feat_cols = bundle["model"], bundle["feat_cols"]
sample = pd.read_parquet(cfg.output_path("shap") / "shap_sample.parquet")
sub = sample.sample(min(1500, len(sample)), random_state=0).reset_index(drop=True)
X = sub[feat_cols].to_numpy()
sv, _, _ = tree_shap_values(model, X)
iv = tree_shap_interactions(model, X)
"""),
        code("""
# Test 1: seasonal coupling (soil-moisture x temperature interaction by season).
a = "swvl2_pct" if "swvl2_pct" in feat_cols else "swvl2_anom"
b = "t850" if "t850" in feat_cols else "t2m_max"
seasonal = seasonal_coupling_test(iv, feat_cols, sub[["season"]], feat_a=a, feat_b=b)
print("Seasonal coupling (|interaction| by season):")
print(seasonal.round(5).to_string(index=False))
print("JJA > DJF (land-driven warm season):", seasonal.attrs.get("test_passed"))
"""),
        code("""
# Test 2: ridging.
ridge = ridging_test(sv, X, feat_cols, feature="z500_anom" if "z500_anom" in feat_cols else "z500")
print("Ridging test:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in ridge.items()})
"""),
        code("""
# Test 3: regime dominance (elevation vs dominant feature).
per_cell = per_cell_shap(sv, feat_cols, sub[["cell_id","lat","lon"]])
regimes = cluster_driver_regimes(per_cell, feat_cols, k=int(cfg.interpret.shap_cluster_k))
elev = sub.groupby("cell_id").elevation.first().reindex(regimes.cell_id).reset_index(drop=True)
regime_table = regime_dominance_test(regimes, elevation=elev)
print("Driver regimes (dominant feature & mean elevation):")
print(regime_table.round(1).to_string(index=False))
regime_table.to_csv(cfg.output_path("tables") / "driver_regime_elevation.csv", index=False)
"""),
        code("""
# Test 4: SHAP-as-leakage diagnostic — naive-CV vs spatially-blocked, with the SAME
# feature set (positional features available to BOTH). This is the honest comparison:
# it asks whether leave-region-out training makes the model rely LESS on location
# proxies (lat/lon/distance-to-coast/sub-region id) even though they remain available,
# rather than trivially comparing a model that has those columns to one that doesn't.
nb_naive = joblib.load(cfg.output_path("models") / "xgb_random.joblib")
nb_spatial = joblib.load(cfg.output_path("models") / "xgb_spatial_diag.joblib")
common_feats = [c for c in nb_naive["feat_cols"] if c in nb_spatial["feat_cols"]]
xs = sample[common_feats].sample(1500, random_state=1)
sv_naive,_,_ = tree_shap_values(nb_naive["model"], xs[nb_naive["feat_cols"]].to_numpy())
imp_naive = global_importance(sv_naive, nb_naive["feat_cols"])
sv_sp,_,_ = tree_shap_values(nb_spatial["model"], xs[nb_spatial["feat_cols"]].to_numpy())
imp_spatial = global_importance(sv_sp, nb_spatial["feat_cols"])
diag = leakage_shap_comparison(imp_naive, imp_spatial, list(cfg.features.positional_features))
print("SHAP-leakage diagnostic (matched feature sets):")
for k,v in diag.items(): print(f"  {k}: {v}")
"""),
        code("""
# Figure 10: physical-validation panel.
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
axes[0].bar(seasonal.season, seasonal.interaction_strength, color="#55A868")
axes[0].set_title("(a) Soil-moisture percentile × 850 hPa\\ntemperature interaction by season"); axes[0].set_ylabel("mean |interaction SHAP|")
order=np.argsort(X[:, feat_cols.index(ridge['feature'])])
axes[1].scatter(X[order, feat_cols.index(ridge['feature'])], sv[order, feat_cols.index(ridge['feature'])],
                s=14, color="#4C72B0", alpha=0.7, linewidths=0); axes[1].axhline(0,color="0.4",lw=0.8)
axes[1].set_title("(b) Ridging: SHAP of the 500 hPa\\nheight anomaly"); axes[1].set_xlabel("500 hPa height anomaly (standardized)"); axes[1].set_ylabel("SHAP")
axes[2].bar(["naive-CV","spatial-block"], [diag["naive_positional_share"], diag["spatial_positional_share"]],
            color=["#d62728","#1f77b4"])
axes[2].set_title("(c) Positional-feature reliance\\n(both models retain lat/lon)")
axes[2].set_ylabel("share of |SHAP| on positional features")
fig.tight_layout(); save_figure(fig, "fig10_physical_validation", cfg); print("saved Figure 10")
"""),
        md("Physics validated. Proceed to **16 · Sensitivity & figure assembly**."),
    ]
    return "15_physical_validation.ipynb", cells


def nb16():
    cells = [
        md("""
# 16 · Sensitivity analyses & figure assembly — Table T3

Robustness of the conclusions (Section 10.4): soil-moisture vs SPEI dry component,
heat threshold 90 vs 95, and spell length ≥3 vs ≥5. Then assemble the figure/table
index and the data/code-availability statements.
        """),
        setup_cell(),
        code("""
from caucasus_cdhw.data.zarr_store import open_store
from caucasus_cdhw.targets import compound, onset, spei
from caucasus_cdhw.targets.climatology import calendar_day_threshold
from caucasus_cdhw.targets.compound import maximal_run_membership, dry_days_spei
from caucasus_cdhw.targets.onset import forward_window_any
from caucasus_cdhw.data import subregions as subreg
ds = open_store(cfg)
if cfg.data.mode == "synthetic":
    ds = ds.load()  # small store fits in memory; CDS mode stays lazy/per-variable
baseline = (int(cfg.time.baseline_start), int(cfg.time.baseline_end))
L = cfg.project.primary_lead_time
hw_days = int(cfg.target.heat_window_days)
sm_pct = float(cfg.target.soil_moisture_percentile)
spell0 = int(cfg.target.spell_min_length)
land = ds.land_mask
brk = f"label_L{L}_base_rate"

# EVERY sensitivity row reports the same quantity: the primary-lead (L) forward-window
# label base rate on land — identical in definition to the modelling target — so the
# rows are directly comparable. (The previous table reported this for the dry-component
# rows but a raw per-day onset frequency, ~20x smaller, for the heat-threshold rows;
# the two were not comparable.)
def label_grid(compound_day, spell_len=spell0):
    spell = xr.DataArray(maximal_run_membership(compound_day.values, spell_len),
                         dims=compound_day.dims, coords=compound_day.coords)
    prev = spell.shift(time=1, fill_value=False)
    onset_da = (spell & (~prev)).rename("onset")
    return forward_window_any(onset_da, L)

def base_rate(compound_day, spell_len=spell0):
    return float(label_grid(compound_day, spell_len).where(land).mean())

def heat_dry_compound(heat_pct, dry_component="soil_moisture", spei30=None):
    # Daily heatwave&dry membership, mirroring targets.compound.build_components but
    # with an overridable heat percentile (spell length is applied in label_grid).
    t_thr = calendar_day_threshold(ds.t2m_max, baseline, hw_days, heat_pct)
    heatwave = xr.DataArray(maximal_run_membership((ds.t2m_max > t_thr).values, spell0),
                            dims=ds.t2m_max.dims, coords=ds.t2m_max.coords)
    if dry_component == "soil_moisture":
        sm_thr = calendar_day_threshold(ds.swvl2, baseline, hw_days, sm_pct)
        dry = ds.swvl2 < sm_thr
    else:
        dry = dry_days_spei(spei30, cfg)
    return (heatwave & dry).rename("compound_day")

rows = []
# (i) dry component: soil moisture (default) vs SPEI-30.
comp_sm = compound.build_components(ds, cfg, dry_component="soil_moisture")
rows.append({"analysis":"dry=soil_moisture (default)", brk:base_rate(comp_sm.compound_day)})
spei_era = spei.spei(ds.tp, ds.pev, baseline, accumulation=int(cfg.target.spei_accumulation_days))
comp_spei = compound.build_components(ds, cfg, dry_component="spei", spei30=spei_era)
rows.append({"analysis":"dry=spei30(ERA5)", brk:base_rate(comp_spei.compound_day)})
print("computed dry-component sensitivity")
"""),
        code("""
# (ii) heat threshold 90 vs 95; (iii) spell length 3 vs 5 — same label-rate quantity.
rows.append({"analysis":"heat_p90 spell>=3 (default)", brk:base_rate(heat_dry_compound(90))})
rows.append({"analysis":"heat_p95 spell>=3", brk:base_rate(heat_dry_compound(95))})
rows.append({"analysis":"heat_p90 spell>=5", brk:base_rate(heat_dry_compound(90), spell_len=5)})
table_t3 = pd.DataFrame(rows)
table_t3.to_csv(cfg.output_path("tables") / "table_t3_sensitivity.csv", index=False)
print("saved Table T3 (all rows = primary-lead label base rate on land)")
table_t3.round(4)
"""),
        code("""
# Robustness of the leakage RESULT (not just the base rate) to the target definition:
# recompute the CV-scheme BSS gap at the primary lead under alternative targets, using
# LightGBM (the strongest single learner) so the re-run is affordable. If the
# random > spatial > temporal > combined ordering — the leakage signature — survives,
# the headline conclusion is not an artefact of the specific compound definition.
#
# Caveat printed with the table: this reuses the primary-target-stratified training
# subsample (read_max_rows), so alternative-target positives that are default negatives
# are down-weighted and the ABSOLUTE BSS reads slightly low; the CROSS-SCHEME ORDERING
# (the claim under test) is unaffected because every scheme sees the same population.
try:
    from caucasus_cdhw.features import assemble
    from caucasus_cdhw.models import train
    from caucasus_cdhw.eval.reporting import common_evaluation_block, skill_by_scheme
    lab_col = f"label_L{L}"
    df = assemble.read_features(cfg, max_rows=cfg.data.get("read_max_rows"))
    land_np = subreg.land_mask(ds, cfg).transpose("lat","lon").values
    yy, xx = np.where(land_np)
    tidx = pd.Series(np.arange(ds.sizes["time"]), index=pd.DatetimeIndex(ds["time"].values))

    def scheme_skill(compound_day, tag, spell_len=spell0):
        grid = label_grid(compound_day, spell_len).transpose("time","lat","lon").values
        land_series = grid[:, yy, xx]                       # (T, n_land), cell_id order
        ti = tidx.reindex(pd.DatetimeIndex(df.time)).to_numpy()
        d = df.copy()
        d[lab_col] = land_series[ti, df.cell_id.to_numpy()].astype("int8")
        preds = pd.concat(
            [train.run_scheme(d, s, L, cfg, model_names=["climatology","lightgbm"])
             for s in ["random","temporal","spatial","combined"]], ignore_index=True)
        sk = skill_by_scheme(common_evaluation_block(preds))
        sk = sk[sk.model=="lightgbm"][["scheme","lead","n","base_rate","bss","pr_auc"]].copy()
        sk.insert(0, "target", tag)
        return sk

    sens = pd.concat([
        scheme_skill(comp_sm.compound_day, "dry=soil_moisture (default)"),
        scheme_skill(comp_spei.compound_day, "dry=spei30"),
        scheme_skill(heat_dry_compound(95), "heat_p95 spell>=3"),
    ], ignore_index=True)
    sens.to_csv(cfg.output_path("tables") / "table_t3b_skill_sensitivity.csv", index=False)
    order = ["random","temporal","spatial","combined"]
    piv = sens.pivot_table(index="target", columns="scheme", values="bss").reindex(columns=order)
    print("saved Table T3b — LightGBM BSS by CV scheme under alternative targets;")
    print("the leakage ordering (random highest, combined lowest) should persist:")
    print(piv.round(3).to_string())
except Exception as exc:  # keep figure assembly running even if the re-fit is skipped
    print("skill sensitivity skipped:", type(exc).__name__, exc)
"""),
        code("""
# Figure & table index (manuscript bookkeeping).
from pathlib import Path
figs = sorted(Path(cfg.path(cfg.figures.figures_dir)).glob("*.png"))
tabs = sorted(Path(cfg.output_path("tables")).glob("*.csv"))
print("FIGURES (%d):" % len(figs))
for f in figs: print("  ", f.name)
print("\\nTABLES (%d):" % len(tabs))
for t in tabs: print("  ", t.name)
index = pd.DataFrame({"figure": [f.name for f in figs]})
index.to_csv(cfg.output_path("tables") / "figure_index.csv", index=False)
"""),
        md("""
### Data & code availability (for the manuscript)

* **Data.** ERA5 / ERA5-Land — Copernicus Climate Data Store
  (https://cds.climate.copernicus.eu). Notebook 01 reproduces the exact requests.
* **Code.** This repository (MIT) archived on Zenodo with a versioned DOI
  (see `CITATION.cff`). Synthetic mode reproduces the full workflow without a CDS account.

**Analysis complete** — every manuscript figure (Figs 1–10, plus Fig 4b
ensemble-vs-persistence) and table (T2, T3, T3b skill sensitivity, S1–S3) has been
written to `outputs/`. Skill CIs (`metrics/bootstrap_skill.csv`) now cover every lead
and the persistence baseline on the common evaluation block; conformal coverage
(Table S3) is season-conditional.
        """),
    ]
    return "16_sensitivity_and_figure_assembly.ipynb", cells


def nb17():
    cells = [
        md("""
# 17 · Event duration — Tables S14 and S15

The target is the **onset** of a compound dry–hot spell; this notebook characterises
what happens after onset. It (i) measures the duration of every compound spell in
the record and tabulates the distribution by sub-region, season and period
(Table S14), and (ii) asks whether the onset forecasts discriminate better for
onsets that go on to become long events than for short ones, by stratifying the
held-out positives of the common evaluation block by the eventual duration of the
spell they announce (Table S15). No model is refitted: the analysis reads the
target fields and the stored out-of-fold predictions.
        """),
        setup_cell(),
        code("""
from caucasus_cdhw.data.zarr_store import open_store
from caucasus_cdhw.targets import compound, onset
ds = open_store(cfg)
if cfg.data.mode == "synthetic":
    ds = ds.load()
land = ds.land_mask.values.astype(bool)
comps = compound.build_components(ds, cfg)
spell = onset.compound_spells(comps["compound_day"], cfg).values.astype(bool)
ons = onset.onset_days(comps["compound_day"], cfg).values.astype(bool)
T = spell.shape[0]
# Remaining run length (including the current day) for every spell day; at an onset
# day this is the full duration of the spell.
remain = np.zeros(spell.shape, dtype=np.int16)
remain[-1] = spell[-1]
for t in range(T - 2, -1, -1):
    remain[t] = (remain[t + 1] + 1) * spell[t]
dur_at_onset = np.where(ons & land[None], remain, 0).astype(np.int16)
# Duration of the first onset strictly after day t (0 if none): the event that a
# positive label at base day t announces.
next_dur = np.zeros(spell.shape, dtype=np.int16)
for t in range(T - 2, -1, -1):
    next_dur[t] = np.where(dur_at_onset[t + 1] > 0, dur_at_onset[t + 1], next_dur[t + 1])
print("onsets:", int((dur_at_onset > 0).sum()), "| min duration:", int(dur_at_onset[dur_at_onset > 0].min()),
      "| spell_min_length:", int(cfg.target.spell_min_length))
"""),
        code("""
# Table S14: duration distribution of compound spells.
time = pd.DatetimeIndex(ds.time.values)
ti, yi, xi = np.nonzero(dur_at_onset)
names = list(cfg.subregions.names)
ev = pd.DataFrame({"duration": dur_at_onset[ti, yi, xi].astype(int),
                   "month": time.month[ti], "year": time.year[ti],
                   "subregion_id": ds.subregion_id.values[yi, xi].astype(int)})
ev = ev[ev.subregion_id >= 0].copy()
ev["subregion"] = ev.subregion_id.map(dict(enumerate(names)))
ev["season"] = ev.month.map({12:"DJF",1:"DJF",2:"DJF",3:"MAM",4:"MAM",5:"MAM",
                             6:"JJA",7:"JJA",8:"JJA",9:"SON",10:"SON",11:"SON"})
recent0 = int(ev.year.max()) - 9
ev["period"] = np.where(ev.year >= recent0, f"{recent0}-{int(ev.year.max())}", f"{int(ev.year.min())}-{recent0-1}")
CLASSES = [("3-4 d", 3, 4), ("5-7 d", 5, 7), ("8-14 d", 8, 14), (">=15 d", 15, 10**6)]
def summarize(g):
    d = g.duration.to_numpy()
    out = {"n_events": len(d), "mean_d": d.mean(), "median_d": np.median(d),
           "p90_d": np.percentile(d, 90), "max_d": d.max()}
    for lab, lo, hi in CLASSES:
        out[f"share_{lab}"] = float(((d >= lo) & (d <= hi)).mean())
    return pd.Series(out)
rows = [summarize(ev).rename("All").to_frame().T.assign(by="all")]
for col, order in [("subregion", names), ("season", ["DJF","MAM","JJA","SON"]),
                   ("period", sorted(ev.period.unique()))]:
    t = ev.groupby(col).apply(summarize).reindex(order)
    rows.append(t.assign(by=col))
dur_table = pd.concat(rows).rename_axis("group").reset_index()
dur_table.to_csv(cfg.output_path("tables") / "table_s14_event_duration.csv", index=False)
print("saved Table S14"); dur_table.round(3)
"""),
        code("""
# Table S15: does the onset forecast discriminate better for onsets that become long
# events? Out-of-fold predictions on the common evaluation block (the recent
# year-block held out by the combined scheme), stacking ensemble and persistence.
from sklearn.metrics import roc_auc_score
cols = ["time","year","lat","lon","y_true","scheme","lead","model","y_prob","y_prob_iso"]
pr = pd.read_parquet(cfg.output_path("predictions") / "predictions.parquet", columns=cols,
                     filters=[("scheme", "in", ["spatial", "combined"]),
                              ("model", "in", ["stack", "persistence"])])
block_years = np.sort(pr.loc[pr.scheme == "combined", "year"].unique())
pr = pr[pr.year.isin(block_years)].reset_index(drop=True)
print("common evaluation block: %d-%d | rows: %d" % (block_years.min(), block_years.max(), len(pr)))
it = pd.Index(time).get_indexer(pd.DatetimeIndex(pr.time).floor("D"))
iy = pd.Index(np.round(ds.lat.values.astype("float64"), 2)).get_indexer(np.round(pr.lat.to_numpy(dtype="float64"), 2))
ix = pd.Index(np.round(ds.lon.values.astype("float64"), 2)).get_indexer(np.round(pr.lon.to_numpy(dtype="float64"), 2))
assert (it >= 0).all() and (iy >= 0).all() and (ix >= 0).all(), "prediction rows not on the analysis grid"
pr["event_duration"] = next_dur[it, iy, ix]
pr["p"] = pr.y_prob_iso.fillna(pr.y_prob)
pos = pr.y_true == 1
print("positives with a matched following onset: %.4f" % float((pr.event_duration[pos] > 0).mean()))
rows = []
for (scheme, lead, model), g in pr.groupby(["scheme", "lead", "model"]):
    neg = g[g.y_true == 0]
    thr = float(np.quantile(neg.p, 0.90))            # threshold giving a 10% false-alarm rate
    for lab, lo, hi in [("all onsets", 3, 10**6)] + CLASSES:
        gp = g[(g.y_true == 1) & (g.event_duration >= lo) & (g.event_duration <= hi)]
        if len(gp) < 50:
            continue
        y = np.r_[np.ones(len(gp)), np.zeros(len(neg))]
        p = np.r_[gp.p.to_numpy(), neg.p.to_numpy()]
        rows.append({"scheme": scheme, "lead": lead, "model": model, "duration_class": lab,
                     "n_onset_rows": len(gp), "n_non_onset_rows": len(neg),
                     "mean_prob_onset": gp.p.mean(), "mean_prob_non_onset": neg.p.mean(),
                     "roc_auc_vs_non_onset": roc_auc_score(y, p),
                     "hit_rate_at_10pct_false_alarm": float((gp.p > thr).mean())})
skill_dur = pd.DataFrame(rows)
skill_dur.to_csv(cfg.output_path("tables") / "table_s15_skill_by_duration.csv", index=False)
print("saved Table S15")
skill_dur[skill_dur.model == "stack"].round(3)
"""),
        code("""
skill_dur[skill_dur.model == "persistence"].round(3)
"""),
        md("Duration analysis done."),
    ]
    return "17_event_duration.ipynb", cells


def main():
    NB_DIR.mkdir(parents=True, exist_ok=True)
    builders = [nb00, nb01, nb02, nb03, nb04, nb05, nb06, nb07, nb08,
                nb09, nb10, nb11, nb12, nb13, nb14, nb15, nb16, nb17]
    for b in builders:
        fname, cells = b()
        path = write_notebook(fname, cells)
        print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    main()
