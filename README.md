# Compound Heat–Drought Onset Prediction in the Caucasus

**Interpretable, calibrated, spatially cross-validated machine-learning prediction of
compound dry–hot (CDHW) onset across the Caucasus, with a quantified leakage audit and
physically-validated SHAP attributions.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

This repository contains the complete, reproducible analysis code for the manuscript
*“Interpretable, Calibrated, Spatially Cross-Validated Prediction of Compound Heat–Drought
Onset in the Caucasus”* (target journal: *Theoretical and Applied Climatology*). It
implements every step of the study design: data acquisition, target construction, a
leakage firewall, feature engineering, three-way cross-validation, a calibrated model
ensemble, uncertainty quantification, and a physically-validated SHAP interpretability
analysis — and it produces every manuscript figure and table.

---

## What this study does (the three research questions)

1. **Genuine skill under honest evaluation (RQ1).** *When apparent skill is stripped of
   spatial and temporal leakage*, how much real predictive skill does a calibrated ensemble
   of tree-based and neural models (trained on ERA5 and ERA5-Land) retain for the *onset* of
   compound dry–hot extremes at 7-, 14- and 28-day lead times, relative to climatological and
   persistence baselines? Our answer is deliberately sobering, and — critically — is read off a
   **common held-out evaluation block** so that every CV scheme is scored on the same
   population at the same event base rate (Section 7.6), rather than on the different,
   higher-prevalence recent-year window that the blocked splitters would otherwise be judged
   on. Skill that looks strong under a naive random split (stack BSS ≈ 0.11, 0.24, 0.32 at 7,
   14, 28 d) largely does **not** survive blocked evaluation. At the **7-day lead no blocked
   scheme beats climatology** (all BSS ≤ 0). What positive skill remains under honest
   evaluation appears only at the longer **14- and 28-day leads** and chiefly under spatial
   blocking (BSS ≈ 0.09 and 0.22) — that is, it derives from slow soil-moisture and drought
   persistence rather than weather-timescale predictability, so skill *increases* with lead,
   the opposite of short-range weather forecasting. Under the fully blocked spatiotemporal
   scheme the ensemble clears climatology only marginally and only at 28 days (BSS ≈ 0.05), and
   a trivial persistence baseline is competitive with or better than the ensemble under blocked
   evaluation at 14–28 days. The contribution is thus an honest skill *ceiling*, not a skill claim.
2. **Generalization / leakage (RQ2).** How much of the apparent skill in this genre is an
   artefact of spatial autocorrelation and target leakage? We measure skill degradation
   across a **naive random split → blocked temporal split → spatially-blocked
   (leave-region-out) split → combined spatiotemporal split**, reported side by side and, so
   the comparison is not confounded by prevalence, all scored on the same common base-rate-
   matched evaluation block.
3. **Interpretability & physics (RQ3).** Do the model's SHAP attributions — including
   **spatial main-effect and interaction maps** — recover the land–atmosphere coupling
   pathways established in process studies (soil-moisture–temperature feedback in
   lowlands, mid-tropospheric ridging at elevation)?

The headline methodological contribution is the **leakage audit** — the skill gap between
CV schemes, measured on a common, base-rate-matched evaluation block — together with
**spatially explicit, physically validated SHAP attribution**. A companion diagnostic asks
whether that leakage is simply *location memorization*: with the positional features
(lat, lon, distance-to-coast, sub-region id) made available to **both** a naive-CV and a
leave-region-out model, each places only ≈2% of its attribution mass on them, and to an
almost identical degree (positional |SHAP| share 0.018 vs 0.019). The inflation exposed by
the audit is therefore driven by **spatiotemporal autocorrelation of the physical predictors,
not by memorized location** — a more specific and more useful diagnosis than the usual
"the model cheats on coordinates."

---

## Run it out of the box (synthetic mode)

The repository ships with `data.mode: synthetic` in [`configs/default.yaml`](configs/default.yaml).
In this mode a small, **physically-structured synthetic dataset** is generated locally —
no Copernicus account, no downloads, no GPU — so that **every notebook runs end-to-end in
minutes** and reproduces the full figure/table set. The synthetic generator deliberately
embeds a known land–atmosphere coupling signal (dry-soil-amplifies-heat, elevation-
dependent synoptic control) so that the SHAP physical-validation tests have a ground truth
to recover. This is what makes the analysis *runnable and testable* by anyone, while the
identical code path reproduces the manuscript on real reanalysis when switched to CDS mode.

```bash
# 1. Create an environment (conda recommended; venv works for synthetic mode)
conda env create -f environment.yml
conda activate caucasus-cdhw
pip install -e .

#    …or, minimal venv for synthetic mode only:
#    python3.12 -m venv .venv && source .venv/bin/activate
#    pip install -r requirements.txt && pip install -e .

# 2. Run the unit tests (includes the leakage-firewall test)
pytest

# 3. Execute the whole analysis, notebook by notebook
make notebooks            # or: jupyter lab  and run 00 → 16 in order
```

Outputs land in `outputs/figures/` (300 dpi PNG + vector PDF), `outputs/tables/`,
`outputs/metrics/`, `outputs/predictions/`, `outputs/shap/` and `outputs/models/`.

**What to expect (synthetic mode, Apple-Silicon laptop).** The 22 unit tests run in
~1 minute. The notebook suite runs end-to-end in ~25–30 minutes; notebook `08`
(the full experiment matrix: baselines + five learners + stacking ensemble across
four CV schemes and three lead times) is the long pole at ~8–9 minutes. All runtime
is bounded by config knobs (`models.max_train_rows`, `cv.test_sample_cap`,
`models.stack_base`, `uq.bootstrap_n`); raise them — and the tree budgets — for
full-resolution results on real data. It produces 22 figures (Figs 1–10 plus
sanity/diagnostic panels) and the manuscript tables (T1–T3, S1–S3 plus supporting CSVs).

### Reproducing the manuscript on real data (CDS mode)

Real-data mode uses two sources. ERA5-Land is **streamed** from the DestinE Earth Data
Hub ARCO Zarr store (no CDS queue); ERA5 pressure/single levels and statics are
**downloaded** from the Copernicus Climate Data Store.

1. Create a free [Copernicus Climate Data Store](https://cds.climate.copernicus.eu) account
   and put your key in `~/.cdsapirc`. Create a free [DestinE Earth Data Hub](https://earthdatahub.destine.eu)
   account and export its token as `DESTINE_API_TOKEN` (or add a `~/.netrc` entry for
   `api.earthdatahub.destine.eu`).
2. `pip install -e ".[data]"` (adds `cdsapi`, `xesmf`, `h5netcdf`, and `aiohttp` — the
   last is fsspec's HTTPS backend for the DestinE store).
3. Set `data.mode: cds` in `configs/default.yaml`. ERA5-Land defaults to the DestinE
   source (`data.era5_land_source: destine`); set it to `cds` to fall back to the slower
   `derived-era5-land-daily-statistics` queue.
4. Run the notebooks in order. Notebook `01` streams ERA5-Land from DestinE and downloads
   the ERA5 pressure/single levels and statics from CDS; notebook `02` builds the Zarr
   stores, regrids the synoptic fields to the 0.1° grid, applies the land mask and writes
   the sub-region raster. Everything downstream is identical to synthetic mode.

Expected real-data footprint: ERA5-Land daily statistics ≈ 8–15 GB, regridded synoptic
≈ 3–8 GB — well under the 100 GB envelope.

**Memory on the full 0.1° grid.** The full grid is ~80 million (cell, day) rows. To stay
within a 36 GB machine the feature matrix is built **one year at a time** and streamed to
Parquet partitions (`build_feature_table_chunked`, selected automatically in CDS mode):
the fixed-baseline climatology is precomputed as compact per-day-of-year arrays, the int8
labels are computed once on the full series, and only one year's float features are held in
RAM at a time (this path is verified to reproduce the in-memory builder bit-for-bit). For
model training, `read_features(..., max_rows=cfg.data.read_max_rows)` draws a
label-stratified subsample that preserves the base rate and the year/sub-region structure
the CV splitters need.

---

## Notebook sequence

Each notebook performs one discrete task and writes intermediate artifacts the next one
consumes, so the chain is fully resumable.

| # | Notebook | Purpose |
|---|----------|---------|
| 00 | `00_environment_and_config.ipynb` | Verify the environment, print resolved config, list available/optional dependencies. |
| 01 | `01_data_acquisition.ipynb` | Stream ERA5-Land from DestinE + download ERA5 from CDS (CDS mode) **or** generate the synthetic dataset. |
| 02 | `02_zarr_regrid_mask_subregions.ipynb` | NetCDF→Zarr, regrid synoptic to 0.1°, land mask, sub-region raster (Fig. 1). |
| 03 | `03_target_construction.ipynb` | Calendar-day percentiles, VPD, SPEI-30, compound logic, onset, lead-time labels (Fig. 2). |
| 04 | `04_leakage_firewall_audit.ipynb` | Run the leakage-firewall checks on the assembled feature matrix; document the firewall. |
| 05 | `05_feature_engineering.ipynb` | Surface/antecedent/synoptic/anomaly/static/seasonal features → partitioned Parquet. |
| 06 | `06_event_count_audit.ipynb` | Per sub-region/season/lead positive counts and base rates; 1981-extension gate (Table S1). |
| 07 | `07_cross_validation_design.ipynb` | The three splitters + combined; embargo; positional-feature drop (Fig. 3). |
| 08 | `08_model_training.ipynb` | Baselines, RF/XGB/LGBM/MLP, stacking ensemble across all splitters and leads. |
| 09 | `09_calibration.ipynb` | Isotonic & Platt calibration; reliability diagrams; ECE/MCE (Fig. 5). |
| 10 | `10_uncertainty_quantification.ipynb` | Mondrian conformal sets, ensemble spread, block-bootstrap CIs (Table S3). |
| 11 | `11_evaluation_and_leakage_result.ipynb` | Stratified skill metrics; the CV-scheme skill gap centerpiece (Fig. 4, Fig. 6, Table T2). |
| 12 | `12_shap_global.ipynb` | Global SHAP: beeswarm + mean\|SHAP\| ranking per lead/season (Fig. 7). |
| 13 | `13_shap_spatial_maps.ipynb` | Per-cell spatial SHAP main-effect maps + driver-regime clustering (Fig. 8). |
| 14 | `14_shap_interaction_maps.ipynb` | TreeExplainer interaction values, spatial interaction maps, dependence plots (Fig. 9). |
| 15 | `15_physical_validation.ipynb` | Seasonal-coupling, ridging and regime tests; positional-reliance diagnostic on matched-feature naive-vs-spatial models (Fig. 10). |
| 16 | `16_sensitivity_and_figure_assembly.ipynb` | SM-vs-SPEI, threshold/spell-length sensitivity; final manuscript assembly (Table T3). |

---

## Repository layout

```
caucasus-cdhw/
├── configs/
│   └── default.yaml          # single source of truth: domain, dates, variables, CV, HP, thresholds
├── src/caucasus_cdhw/
│   ├── config.py             # typed config loader + path resolution
│   ├── pipeline.py           # CLI entry point: run the whole analysis headless
│   ├── data/                 # CDS download, NetCDF→Zarr, regridding, synthetic generator
│   ├── targets/              # percentiles, VPD, SPEI, compound logic, onset, labels, leakage tests
│   ├── features/             # surface/antecedent/synoptic/anomaly/static/seasonal builders + assembly
│   ├── cv/                   # random, temporal-block(+embargo), spatial-block, combined splitters
│   ├── models/               # baselines, RF/XGB/LGBM/MLP, stacking ensemble, HP search
│   ├── calibration/          # isotonic, Platt, reliability diagnostics
│   ├── uq/                   # Mondrian conformal, ensemble spread, block bootstrap
│   ├── interpret/            # TreeExplainer global/spatial/interaction, SHAP clustering, physical tests
│   ├── eval/                 # metrics (BSS, PR-AUC, ECE…), stratified reporting
│   ├── viz/                  # matplotlib style + all manuscript figure builders (300 dpi)
│   └── utils/                # seeds, IO, logging
├── notebooks/                # 00–16, sequential, one discrete task each
├── tests/                    # unit tests incl. the explicit leakage-firewall test
├── tools/                    # notebook generator (regenerates notebooks/ from spec)
├── docs/                     # methods notes, data inventory, figure/table index
├── outputs/                  # figures, tables, models, predictions, metrics, shap (gitignored)
├── data/                     # raw, interim, zarr, features, synthetic (gitignored)
├── environment.yml           # conda environment (recommended)
├── requirements.txt          # minimal pip deps (synthetic mode)
├── requirements-full.txt     # full pip deps incl. CDS/torch/cartopy/mapie
├── pyproject.toml            # packaging + console-script entry point
├── Makefile                  # install / test / notebooks / pipeline / lint
└── README.md
```

---

## Methodological guarantees baked into the code

- **Leakage firewall as code, not discipline.** `caucasus_cdhw.targets.leakage` and
  `tests/test_leakage_firewall.py` *fail* if any feature column references a date in the
  forecast window `[t+1, t+L]`, or if any event-derived quantity (intensity/duration/label)
  leaks into the predictors. This is the single most important guard against the genre's
  recurring flaw.
- **Spatial-block honesty.** Under the leave-region-out splitter (and the spatial SHAP-map
  model), positional features (lat, lon, distance-to-coast, sub-region id) are *dropped*
  automatically, so the model must learn transferable physics rather than memorise location.
  (The one exception is the Fig. 10c *positional-reliance diagnostic*, which deliberately
  retains those features in both the naive and the leave-region-out model precisely so their
  reliance can be measured on a matched footing rather than assumed away.)
- **Config-driven & deterministic.** No hard-coded paths or magic numbers; every random
  seed is fixed from `configs/default.yaml`; library versions are logged to
  `outputs/logs/`.
- **Calibration & UQ are first-class.** Isotonic calibration, reliability diagrams,
  Mondrian conformal coverage and block-bootstrap CIs are computed for the headline model,
  not bolted on.
- **300 dpi everywhere.** `viz` saves PNG at ≥300 dpi and vector PDF for every figure.

---

## Data & code availability statements (for the manuscript)

- **Data.** ERA5 and ERA5-Land are freely available from the Copernicus Climate Data Store
  (https://cds.climate.copernicus.eu); the analysis streams ERA5-Land from the equivalent
  DestinE Earth Data Hub ARCO Zarr store (https://earthdatahub.destine.eu) to avoid the
  derived-statistics queue. No data are redistributed here; notebook `01` reproduces the
  exact requests.
- **Code.** This repository is released under the MIT License and archived on Zenodo with a
  versioned DOI (see `CITATION.cff`). The synthetic-mode path lets reviewers reproduce the
  full analysis workflow without a CDS account.

---

## Citation

See [`CITATION.cff`](CITATION.cff). Please cite both the software (Zenodo DOI) and the
manuscript once published.

## License

MIT — see [`LICENSE`](LICENSE).
