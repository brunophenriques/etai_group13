"""Select candidate alpha using pre-2024 development windows only."""
import argparse
import hashlib
import json
import platform
import importlib.metadata
from pathlib import Path

import numpy as np

from src.data_loader import PROJECT_ROOT, load_development_data
from src.preprocessing import prepare_rows
from src.regression_training_config import load_regression_config
from src.tune_regression import prepare_inner_folds, build_model, scores, inspect_protocol

GRID = [1., 10., 28.4845844185308, 100., 1000.]
EXPECTED_DATA = "93963c048b6be0da2b932714e938961c087db6aa6144903fbb3042bbdb37e5b5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run the final development alpha study")
    parser.add_argument("--output-dir", type=Path, help="New isolated output directory")
    args = parser.parse_args()
    config = load_regression_config()
    fingerprint = hashlib.sha256((PROJECT_ROOT / config["paths"]["train"]).read_bytes()).hexdigest()
    if fingerprint != EXPECTED_DATA:
        raise ValueError("Training dataset fingerprint differs from reviewed source")
    if not args.run:
        if args.output_dir is not None:
            parser.error("--output-dir requires --run")
        print(json.dumps({"grid": GRID, "dataset_sha256": fingerprint,
                          "windows": inspect_protocol(config)["final_inner"]}, indent=2))
        return
    if args.output_dir is None:
        parser.error("--run requires a new --output-dir")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config["modeling"]["task"] = "regression"
    data = prepare_rows(load_development_data(config), config)
    if not data.purchase_date.lt("2024-01-01").all():
        raise ValueError("Final study must exclude 2024 and later")
    windows = inspect_protocol(config)["final_inner"]
    folds = prepare_inner_folds(config, data)
    if len(folds) != 3:
        raise ValueError("Expected three final tuning windows")
    results = []
    for alpha in GRID:
        per_fold = []
        for fold in folds:
            model = build_model(config, "lasso", {"alpha": alpha})
            model.fit(fold.X_train.copy(), fold.y_train.copy())
            predictions = np.maximum(0, model.predict(fold.X_val.copy()))
            if not np.isfinite(predictions).all():
                raise ValueError("Nonfinite predictions")
            per_fold.append(scores(fold.y_val, predictions))
        rmses = [result["rmse"] for result in per_fold]
        results.append({"alpha": alpha, "folds": per_fold, "mean_rmse": float(np.mean(rmses)),
                        "std_rmse": float(np.std(rmses, ddof=1)),
                        "mean_mae": float(np.mean([result["mae"] for result in per_fold]))})
    best = min(results, key=lambda row: (row["mean_rmse"], row["alpha"]))
    output = {"dataset_sha256": fingerprint,
              "profile_sha256": hashlib.sha256((PROJECT_ROOT / "regression_training.yaml").read_bytes()).hexdigest(),
              "python": platform.python_version(),
              "versions": {name: importlib.metadata.version(name) for name in
                           ("numpy", "pandas", "scikit-learn", "joblib", "optuna")},
              "windows": windows, "grid": GRID, "selected_alpha": best["alpha"],
              "criterion": "mean validation RMSE; smaller alpha on exact tie", "results": results}
    with (args.output_dir / "alpha_study.json").open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
