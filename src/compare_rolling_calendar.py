"""Compare only the requested purchase averages and calendar distances.

Run with: python -m src.compare_rolling_calendar
Uses the configured classification models and unchanged temporal preprocessing.
"""

from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from src.data_loader import load_config
from src.evaluate_models import run_evaluation
from src.feature_engineering import configured_engineered_features


AVERAGES = ["avg_purchase_value_90d", "avg_purchase_value_365d", "avg_purchase_value_ratio"]
CALENDAR = ["days_until_easter", "days_until_christmas", "days_until_black_friday"]


def evaluate_variant(config, root, variant, additions):
    cfg = deepcopy(config)
    baseline = [name for name in configured_engineered_features(cfg)
                if name not in AVERAGES + CALENDAR]
    settings = cfg["preprocessing"]["feature_engineering"]
    # The comparison intentionally toggles candidates for its four experiments.
    # Ordinary evaluation/tuning respects the switches without overriding them.
    if isinstance(settings["features"], dict):
        settings["features"] = {name: name in baseline + additions
                                for name in dict.fromkeys(list(settings["features"]) + AVERAGES + CALENDAR)}
    else:
        settings["features"] = baseline + additions
    cfg["paths"]["results"] = str(root / variant)
    snapshot = root / f"{variant}_config.yaml"
    existing = list((root / variant).glob("*/classification_cv.csv"))
    if existing:
        with snapshot.open(encoding="utf-8") as file:
            if yaml.safe_load(file) != cfg:
                raise ValueError(f"Cannot reuse results with different settings: {variant}")
        if len(existing) != 1:
            raise ValueError(f"Ambiguous existing results: {variant}")
        folds = pd.read_csv(existing[0])
    else:
        with snapshot.open("w", encoding="utf-8") as file:
            yaml.safe_dump(cfg, file, sort_keys=False)
        with (root / f"{variant}.log").open("w", encoding="utf-8", buffering=1) as log:
            with redirect_stdout(log), redirect_stderr(log):
                folds, _ = run_evaluation(task="classification", config=cfg)
    folds.insert(0, "variant", variant)
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="Resume an interrupted comparison with identical settings")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    config = load_config()
    root = args.resume or Path(config["paths"]["results"]) / (
        "rolling_calendar_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    root.mkdir(parents=True, exist_ok=args.resume is not None)
    variants = [("baseline", []), ("averages", AVERAGES),
                ("calendar", CALENDAR), ("combined", AVERAGES + CALENDAR)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(evaluate_variant, config, root, variant, additions): variant
                   for variant, additions in variants}
        for future in as_completed(futures):
            folds = future.result()
            results.append(folds)
            pd.concat(results, ignore_index=True).to_csv(root / "fold_results.csv", index=False)
            print(f"Completed: {futures[future]}", flush=True)

    folds = pd.concat(results, ignore_index=True)
    metrics = config["modeling"]["evaluation"]["metrics"]
    summary = folds.groupby(["variant", "model"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    reference = summary.loc[summary.variant.eq("baseline")].set_index("model")
    for metric in metrics:
        summary[f"{metric}_delta"] = (
            summary[f"{metric}_mean"] - summary.model.map(reference[f"{metric}_mean"])
        )
    summary.to_csv(root / "comparison.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print(f"Results: {root}", flush=True)


if __name__ == "__main__":
    main()
