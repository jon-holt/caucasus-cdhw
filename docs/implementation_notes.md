# Methods notes (implementation companion to the manuscript)

This file documents the implementation choices behind each methods section so the
code and manuscript stay aligned.

## Target (Section 5)
- **Heat:** calendar-day T90 from a 15-day centered window over 1991–2020; a hot day
  exceeds T90, a heatwave day additionally belongs to a ≥3-day hot run.
- **Dry (primary):** soil-moisture (layer 2) below its calendar-day P20.
- **Dry (cross-check):** SPEI-30 < −0.8 from D = P − PET. The default standardization
  is Gaussian (fast, vectorised); a classical log-logistic fit is available
  (`method="loglogistic"`) for sensitivity.
- **Compound day:** heatwave-day AND dry-day. **Spell:** ≥3 consecutive compound days.
  **Onset:** first day of a spell. **Label `y_L`:** 1 iff an onset falls in `[t+1, t+L]`.

## Leakage firewall (Section 5.3)
- Structural check: no feature name may contain a target-derived token.
- Empirical check: with the baseline climatology held fixed, perturbing all weather
  after a cutoff leaves every feature at base days ≤ cutoff unchanged (drift = 0) while
  changing labels. Enforced in `tests/test_leakage_firewall.py`.

## Features (Section 6)
- Surface state, antecedent means/tendency/API, synoptic fields + moisture-flux
  convergence, standardized calendar-day anomalies, parametric soil-moisture
  percentiles, static/positional, and two-harmonic seasonality.
- Anomalies use the fixed 1991–2020 calendar-day climatology (15-day window), which is
  what makes the leakage test exact.

## Cross-validation (Section 7)
- A: random k-fold (leaks). B: forward-chaining temporal blocks with an `L + 30`-day
  embargo. C: spatial leave-region-out with positional features dropped. D: combined
  spatiotemporal block. Negatives subsampled to 1:5 on the training rows only.
- **Runtime controls (synthetic mode):** `models.max_train_rows`,
  `cv.test_sample_cap`, `models.stack_base` and `models.stack_cv_folds` bound the
  per-fold cost so the full experiment matrix runs in minutes. On real data, raise
  these (and the tree budgets) for full-resolution results.
- **Common evaluation block (Section 7.6).** The four splitters hold out different
  populations: the forward-chaining temporal (B) and combined spatiotemporal (D)
  blocks fall in the most recent, warming-influenced years, whose CDHW base rate is
  ~2× that of the full record scored by A/C. Because BSS and PR-AUC move with
  prevalence, the cross-scheme skill comparison (Table T2, Fig 4) is computed on the
  *common* held-out block — the recent year-block every scheme predicts out-of-fold
  (`eval.reporting.common_evaluation_block`) — so the residual skill gap reflects
  train-side leakage alone, not a base-rate shift. Within-scheme, per-season panels
  (Fig 6) use the full record.

## Models (Section 8)
- Baselines: climatology (per sub-region × month onset rate; the BSS reference),
  persistence (onset rate conditional on current state), penalized logistic, single
  XGBoost. Core learners: RF, XGBoost, LightGBM, MLP (sklearn; PyTorch/MPS optional).
  Stacking ensemble with a logistic meta-learner over out-of-fold base predictions.

## Calibration & UQ (Sections 9–10)
- In-fold isotonic (primary) and Platt calibration on a held-out calibration slice.
- Mondrian class-conditional conformal prediction; ensemble spread across base
  learners; block-bootstrap CIs by (sub-region, year).

## Interpretability (Section 12)
- Exact TreeExplainer SHAP; global ranking, per-cell spatial maps, interaction values
  for targeted pairs, driver-regime clustering, the three physical-validation tests,
  and the SHAP-as-leakage diagnostic comparing a naive-CV model to a spatially-blocked
  model.
- **SHAP-leakage diagnostic — matched feature sets (Section 12.4).** Both the naive-CV
  and the leave-region-out diagnostic models (`xgb_random`, `xgb_spatial_diag`) retain
  the positional features (lat, lon, distance-to-coast, sub-region id); the diagnostic
  measures whether spatial blocking *reduces* reliance on these location proxies in
  favour of transferable physics. This is deliberately distinct from the spatial SHAP
  *maps* model (`xgb_spatial`), which drops positional features so the maps cannot
  encode absolute location. Dropping positional columns for the diagnostic would force
  the spatial model's positional share to zero by construction — a tautology, not a
  result — and `leakage_shap_comparison` now raises if handed such a model.
