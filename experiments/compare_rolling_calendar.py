"""Experiment E05.1 - Average/calendar feature comparison.

Compare only the requested purchase averages and calendar distances.

Run with: python -m experiments.compare_rolling_calendar
Uses the configured classification models and unchanged temporal preprocessing.
"""

from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from joblib import parallel_config

from src.data_loader import load_config
from src.evaluate_models import run_evaluation
from src.fold_preprocessing import configured_engineered_features


AVERAGES = ["avg_purchase_value_90d", "avg_purchase_value_365d", "avg_purchase_value_ratio"]
CALENDAR = ["days_until_easter", "days_until_christmas", "days_until_black_friday"]
DIAGNOSTIC_COLUMNS = {"train_f1", "f1_gap", "selected_engineered_features"}


def evaluate_variant(config, root, variant, additions):
    """Evaluate or safely resume one engineered-feature variant.

    Parameters:
        config: Base configuration, copied before changes.
        root: Experiment root Path containing snapshots and variant outputs.
        variant: Variant label used for output paths.
        additions: Average/calendar candidate names offered alongside original
            features.

    Returns:
        DataFrame: Fold/model scores with a variant column.

    Notes:
        Intentionally overrides offered feature switches for this experiment. Resume
        requires an identical saved configuration and a single result table; writes
        snapshot/log/output artifacts otherwise. Nested joblib work uses threads under
        the process-level comparison.
    """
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
            # The outer comparison already uses processes; avoid nested joblib workers.
            with redirect_stdout(log), redirect_stderr(log), parallel_config(backend="threading"):
                folds, _ = run_evaluation(task="classification", config=cfg)
    folds.insert(0, "variant", variant)
    return folds


def main():
    """Compare original, average, calendar, and combined feature offers.

    Returns:
        None; writes combined folds, score comparisons, and retained-new-feature
        tables.

    Notes:
        Parses --resume/--workers, requires the engineering master switch, and uses
        process workers. This is an explicit experiment, not an ordinary evaluation
        that ignores configured switches.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="Resume an interrupted comparison with identical settings")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    config = load_config()
    if not config["preprocessing"]["feature_engineering"]["enabled"]:
        parser.error("The feature engineering master switch must be enabled for this comparison.")
    root = args.resume or Path(config["paths"]["results"]) / (
        "rolling_calendar_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    root.mkdir(parents=True, exist_ok=args.resume is not None)
    if args.resume:
        for path in root.glob("*/*/classification_cv.csv"):
            missing = DIAGNOSTIC_COLUMNS - set(pd.read_csv(path, nrows=0).columns)
            if missing:
                parser.error(f"Cannot resume {path}: missing {', '.join(sorted(missing))}. Start a new run.")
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
    metrics = list(dict.fromkeys([*config["modeling"]["evaluation"]["metrics"], "f1",
                                  "train_f1", "f1_gap"]))
    summary = folds.groupby(["variant", "model"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    reference = summary.loc[summary.variant.eq("baseline")].set_index("model")
    for metric in metrics:
        summary[f"{metric}_delta"] = (
            summary[f"{metric}_mean"] - summary.model.map(reference[f"{metric}_mean"])
        )
    summary.to_csv(root / "comparison.csv", index=False)
    feature_rows = []
    additions_by_variant = dict(variants)
    for (variant, year), group in folds.groupby(["variant", "fold"]):
        selections = group["selected_engineered_features"].unique()
        if len(selections) != 1:
            raise ValueError(f"Different feature matrices for {variant}, fold {year}")
        selected = json.loads(selections[0])
        for name in AVERAGES + CALENDAR:
            feature_rows.append({
                "variant": variant,
                "fold": year,
                "feature": name,
                "offered": name in additions_by_variant[variant],
                "selected": name in selected,
            })
    pd.DataFrame(feature_rows).to_csv(root / "selected_new_features.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print(f"Results: {root}", flush=True)


if __name__ == "__main__":
    main()
