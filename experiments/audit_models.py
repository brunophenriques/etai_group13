"""Experiment E10.4 - Saved-score and feature inspection.

Inspect one explicitly selected experiment without discovering or combining runs.
Use --scores-only to avoid loading raw data or fitting feature preparation.
"""


import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_config, load_data
from src.feature_transformer import (
    fit_feature_transformer,
    prepare_feature_frame,
)
from src.fold_preprocessing import prepare_numeric_fold
from src.preprocessing import prepare_rows
from src.validation import temporal_cv


def run_audit(results_path, *, scores_only=False):
    """Print one experiment's scores and optionally inspect current-config features.

    Parameters:
        results_path: Explicit CSV path, relative to the working directory or absolute.
            Requires fold/model keys and pr_auc, roc_auc, f1 scores.
        scores_only: Skip configuration/raw-data loading and feature preparation.

    Returns:
        None; prints tables without writing results or training a classifier.

    Notes:
        Rejects empty inputs, missing keys, invalid scores, and repeated fold/model
        pairs. Variants must be selected by the caller, never silently averaged.
        Optional feature inspection uses the full-data loader and first configured
        fold, not the historical CSV's fitted state or configuration.
    """
    results_path = Path(results_path)
    results = pd.read_csv(results_path)
    required = {"fold", "model", "pr_auc", "roc_auc", "f1"}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Missing required score columns: {', '.join(sorted(missing))}")
    if results.empty or results[["fold", "model"]].isna().any().any():
        raise ValueError("Scores must contain rows with nonmissing fold/model keys.")
    if results.duplicated(["fold", "model"]).any():
        raise ValueError(
            "Ambiguous fold/model combinations: select one experiment/variant; "
            "scores will not be combined or averaged."
        )
    scores = results[["pr_auc", "roc_auc", "f1"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(scores.to_numpy()).all() or not (scores.ge(0) & scores.le(1)).all().all():
        raise ValueError("pr_auc, roc_auc, and f1 must be finite values between 0 and 1.")
    results[scores.columns] = scores

    print(f"\nScore source: {results_path.resolve()}")
    print("\n=== RESULTS BY YEAR ===")

    for metric in ["pr_auc", "roc_auc", "f1"]:
        print(f"\n{metric.upper()}")

        comparison = results.pivot(
            index="fold",
            columns="model",
            values=metric,
        )

        print(comparison.round(4).to_string())

    if scores_only:
        return

    config = load_config()
    print("\n=== CURRENT-CONFIG FEATURES (NOT HISTORICAL RUN RECONSTRUCTION) ===")

    train, _, _ = load_data(config)
    train = prepare_rows(train, config)
    validation = config["validation"]

    year, train_fold, val_fold = next(
        temporal_cv(
            train,
            validation["cv_years"],
            horizon_days=validation["target_horizon_days"],
            strategy=validation["strategy"],
            train_years=validation.get("sliding_window", {}).get("train_years"),
        )
    )

    prepared_train, _, _ = prepare_numeric_fold(
        train_fold,
        val_fold,
        config,
    )

    features = prepare_feature_frame(
        prepared_train,
        config,
    )

    for column in features.columns:
        print(column)

    print(
        f"\nTotal original features: {features.shape[1]}"
    )

    transformer, _ = fit_feature_transformer(
        prepared_train,
        config,
        task="classification",
    )

    print(
        "Features after encoding:",
        len(transformer.get_feature_names_out()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="One saved score CSV.")
    parser.add_argument("--scores-only", action="store_true", help="Skip raw-data/feature inspection.")
    args = parser.parse_args()
    try:
        run_audit(args.results, scores_only=args.scores_only)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Audit failed: {error}\n")
