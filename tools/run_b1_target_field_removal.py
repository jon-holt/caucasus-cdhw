"""B1 — target-defining-field removal experiment (peer-review response).

Both reviewers flagged that the dry half of the compound target is defined on
layer-2 volumetric soil moisture (swvl2 < calendar-day P20), while the dominant
predictor is the layer-2 soil-moisture anomaly (global SHAP 0.68). The surviving
"drought-memory" skill is therefore partly persistence of the target-defining
field. This script re-estimates the headline schemes with the layer-2
soil-moisture predictor set removed and reports how much skill over persistence
survives on the common evaluation block — the honest test the reviewers asked for.

Two removal levels:
  strict      — drop only the layer-2 field the target is defined on and its
                direct derivatives (swvl2, swvl2_anom, swvl2_pct, swvl2 antecedent
                means/tendency).
  aggressive  — additionally drop the other soil-moisture layers and percentiles
                (swvl1, swvl3, swvl1_pct, swvl3_pct), i.e. all soil moisture.

Everything else (config, seed, models, common-block scoring) matches the main
single-seed reference run in notebook 08, so the only change is the feature set.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from caucasus_cdhw.config import load_config
from caucasus_cdhw.eval.reporting import common_evaluation_block, skill_by_scheme
from caucasus_cdhw.features import assemble
from caucasus_cdhw.models import train
from caucasus_cdhw.utils.seeds import set_global_seed

# Layer-2 soil moisture = the field the dry criterion is defined on, plus its
# direct derivatives (anomaly, percentile, antecedent means, tendency).
DROP_STRICT = [
    "swvl2", "swvl2_anom", "swvl2_pct",
    "swvl2_mean7", "swvl2_mean14", "swvl2_mean30", "swvl2_tend30",
]
# All soil moisture (adds the other two layers and their percentiles).
DROP_AGGRESSIVE = DROP_STRICT + ["swvl1", "swvl3", "swvl1_pct", "swvl3_pct"]

SCHEMES = ["random", "temporal", "spatial", "combined"]
MODELS = ["climatology", "persistence", "stack"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["strict", "aggressive"], default="strict")
    ap.add_argument("--probe", action="store_true",
                    help="run one scheme×lead (random, lead 14) to time the stack")
    args = ap.parse_args()

    cfg = load_config()
    set_global_seed(int(cfg.project.random_seed))
    df = assemble.read_features(cfg, max_rows=cfg.data.get("read_max_rows"))

    drop = DROP_STRICT if args.level == "strict" else DROP_AGGRESSIVE
    present = [c for c in drop if c in df.columns]
    df_b1 = df.drop(columns=present)
    feat_cols = assemble.feature_columns(df_b1)
    print(f"level={args.level} | rows={len(df)} | dropped {len(present)}: {present}")
    print(f"remaining features: {len(feat_cols)}")

    if args.probe:
        t = time.time()
        p = train.run_scheme(df_b1, "random", 14, cfg, model_names=MODELS)
        print(f"PROBE random/lead14 in {time.time()-t:.0f} s, rows={len(p)}")
        cb = common_evaluation_block(
            pd.concat([p, train.run_scheme(df_b1, "combined", 14, cfg, model_names=MODELS)],
                      ignore_index=True))
        print(skill_by_scheme(cb)[["model", "scheme", "lead", "bss", "pr_auc"]]
              .to_string(index=False))
        return

    t = time.time()
    preds = pd.concat(
        [train.run_scheme(df_b1, s, L, cfg, model_names=MODELS)
         for s in SCHEMES for L in cfg.project.lead_times],
        ignore_index=True)
    print(f"trained in {time.time()-t:.0f} s | rows={len(preds)}")

    pred_path = f"outputs/predictions/predictions_b1_{args.level}.parquet"
    preds.to_parquet(pred_path, index=False)

    cb = common_evaluation_block(preds)
    sk = skill_by_scheme(cb, prob_col="y_prob_iso")
    out_path = f"outputs/tables/table_b1_target_field_removed_{args.level}.csv"
    sk.to_csv(out_path, index=False)
    print("saved", pred_path, "and", out_path)
    print(sk[sk.model.isin(["stack", "persistence"])]
          [["model", "scheme", "lead", "base_rate", "bss", "pr_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
