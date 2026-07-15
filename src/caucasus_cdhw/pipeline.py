"""Headless end-to-end pipeline (``ccdhw-pipeline`` / ``python -m caucasus_cdhw.pipeline``).

Runs the core analysis without notebooks: build the analysis store, assemble the
feature matrix, run the leakage firewall, train the experiment matrix, and write
skill metrics. The notebooks remain the primary, figure-producing interface; this
CLI is a convenience for CI and batch reruns.
"""

from __future__ import annotations

import argparse
import sys

from caucasus_cdhw.config import load_config
from caucasus_cdhw.utils.logging import get_logger, log_environment
from caucasus_cdhw.utils.seeds import set_global_seed

logger = get_logger("caucasus_cdhw.pipeline")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Caucasus CDHW end-to-end pipeline")
    parser.add_argument("--config", default=None, help="path to YAML config")
    parser.add_argument("--schemes", nargs="+",
                        default=["random", "temporal", "spatial", "combined"])
    parser.add_argument("--leads", nargs="+", type=int, default=None)
    parser.add_argument("--skip-firewall", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_global_seed(int(cfg.project.random_seed))
    log_environment(cfg.output_path("logs"))
    leads = args.leads or list(cfg.project.lead_times)

    # 1) Build the analysis store (synthetic or CDS).
    from caucasus_cdhw.data.zarr_store import build_analysis_store, open_store

    build_analysis_store(cfg)
    ds = open_store(cfg)

    # 2) Feature matrix.
    from caucasus_cdhw.features import assemble

    df = assemble.build_feature_table(ds, cfg, with_labels=True)
    assemble.write_partitioned(df, cfg)
    logger.info("Feature matrix: %d rows × %d cols", len(df), df.shape[1])

    # 3) Leakage firewall.
    if not args.skip_firewall:
        from caucasus_cdhw.targets.leakage import run_firewall_checks

        report = run_firewall_checks(cfg, ds=ds)
        if not report.passed:
            logger.error("LEAKAGE FIREWALL FAILED:\n%s", report.summary())
            return 2

    # 4) Experiment matrix.
    from caucasus_cdhw.models import train

    preds = train.run_experiment(df, args.schemes, leads, cfg)
    pred_path = cfg.output_path("predictions") / "predictions.parquet"
    preds.to_parquet(pred_path, index=False)
    logger.info("Wrote predictions: %s (%d rows)", pred_path, len(preds))

    # 5) Skill metrics.
    from caucasus_cdhw.eval.reporting import skill_by_scheme

    skill = skill_by_scheme(preds)
    skill_path = cfg.output_path("metrics") / "skill_by_scheme.csv"
    skill.to_csv(skill_path, index=False)
    logger.info("Wrote skill table: %s", skill_path)
    logger.info("Done.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
