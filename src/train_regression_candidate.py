"""Explicit final Regression refit. With no arguments, inspect without fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import importlib.metadata

import joblib
import pandas as pd

from src.data_loader import PROJECT_ROOT
from src.imputation import TaskPipeline
from src.preprocessing import prepare_rows
from src.regression_training_config import load_regression_config

EXPECTED_DATA = "93963c048b6be0da2b932714e938961c087db6aa6144903fbb3042bbdb37e5b5"
ALPHAS = [1., 10., 28.4845844185308, 100., 1000.]


def inspect(config):
    path = PROJECT_ROOT / config["paths"]["train"]
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    if fingerprint != EXPECTED_DATA:
        raise ValueError("Training dataset fingerprint differs from reviewed source")
    rows = prepare_rows(pd.read_csv(path), config)
    start = pd.Timestamp(config["classification_delivery"]["prediction_start"])
    rows = rows.loc[rows.purchase_date + pd.Timedelta(days=90) < start]
    eligible = rows.repeat_purchase_90d.eq(1) & rows.spend_next_90d.notna()
    return rows, {"dataset_sha256": fingerprint, "prediction_start": str(start.date()),
                  "latest_training_purchase": str(rows.purchase_date.max().date()),
                  "raw_rows": len(rows), "eligible_rows": int(eligible.sum()),
                  "raw_customers": int(rows.customer_id.nunique()),
                  "eligible_customers": int(rows.loc[eligible, "customer_id"].nunique())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true", help="Explicitly fit a candidate")
    parser.add_argument("--alpha", type=float, choices=ALPHAS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = load_regression_config()
    rows, metadata = inspect(config)
    if not args.fit:
        if args.alpha is not None or args.output_dir is not None:
            parser.error("--alpha and --output-dir require --fit")
        print(json.dumps(metadata, indent=2))
        return
    if args.alpha is None or args.output_dir is None:
        parser.error("--fit requires --alpha and a new --output-dir")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    pipeline = TaskPipeline(config, "regression", "lasso").fit(rows, model_parameters={"alpha": args.alpha})
    destination = args.output_dir / "candidate.joblib"
    with destination.open("xb") as file:
        joblib.dump(pipeline, file)
    payload = destination.read_bytes()
    metadata.update(alpha=args.alpha, python=platform.python_version(), target="spend_next_90d",
                    unit="EUR", features=pipeline.selected_features_, artifact=destination.name,
                    selection_note="alpha must be selected on pre-2024 development windows",
                    versions={name: importlib.metadata.version(name) for name in
                              ("numpy", "pandas", "scikit-learn", "joblib", "optuna")},
                    config_sha256=hashlib.sha256((PROJECT_ROOT / "regression_training.yaml").read_bytes()).hexdigest(),
                    artifact_sha256=hashlib.sha256(payload).hexdigest(), artifact_bytes=len(payload))
    with (args.output_dir / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
