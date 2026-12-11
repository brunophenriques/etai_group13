"""Hyperparameter tuning for regression: Optuna inside nested temporal cross-validation.

For every outer fold (cv_years) the features are fitted once on the training rows (imputation,
engineering, encoding, scaling and consensus selection), then each model is tuned on temporal
inner folds of those rows, refitted on the whole outer training fold and scored on the outer
validation rows, which took no part in the tuning. The default hyperparameters are scored on the
same outer folds, so the gain from tuning is measured honestly.

The best score of an Optuna study is the best of many noisy scores and is optimistic; the
difference between the inner score and the outer score is reported as the optimism of the search.
The inner validation rows were seen by the feature selection of the outer fold (the selection is
fitted once per outer fold, not once per inner fold); this is a small simplification, and the
outer validation rows are never seen. The 2024 holdout is never loaded.

Usage:
    python -m src.tune_regression                 # nested evaluation, then final study
    python -m src.tune_regression --no-final      # nested evaluation only
    python -m src.tune_regression --models catboost
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import load_config, load_development_data
from src.models import build_models
from src.pipeline_preprocessing import FittedTaskFeatures
from src.preprocessing import prepare_rows
from src.tuning_validation import make_inner_folds
from src.validation import temporal_cv

REFERENCE_MODEL = "lasso_cv"   # not tuned (it chooses alpha by cross-validation); shown for context


def suggest_params(trial, search_space):
    """One value per entry of the search space (types: int, float, categorical)."""
    params = {}
    for name, spec in search_space.items():
        kind = spec["type"]
        if kind == "int":
            params[name] = trial.suggest_int(
                name, spec["low"], spec["high"],
                step=spec.get("step", 1), log=spec.get("log", False) and "step" not in spec,
            )
        elif kind == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown search-space type for {name}: {kind}. Options: int, float, categorical")
    return params


def build_model(config, name, params=None):
    """A fresh regression model with the configured parameters, overridden by `params`."""
    model = build_models(config)[name]
    if params:
        model.set_params(**params)
    # Fix the seed of models that would otherwise be random (Random Forest has none in the config).
    if "random_state" in model.get_params() and model.get_params()["random_state"] is None:
        model.set_params(random_state=config["random_state"])
    return model


def scores(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def fit_predict(config, name, params, X_train, y_train, X_test):
    model = build_model(config, name, params)
    model.fit(X_train, y_train)
    return np.maximum(0, model.predict(X_test))


def inner_splits(train_rows, X, config):
    """Temporal inner folds of the outer training rows, as index lists of the feature matrix."""
    folds = make_inner_folds(train_rows, config)
    if len(folds) < 2:
        raise ValueError("Fewer than two valid inner folds; review hyperparameter_tuning.nested_cv.inner.")
    return [(X.index.intersection(f["train"].index), X.index.intersection(f["val"].index)) for f in folds]


def run_study(config, name, X, y, splits, settings):
    """Optuna study that minimises the mean inner RMSE; returns (best_params, study)."""
    space = settings["search_spaces"][name]

    def objective(trial):
        params = suggest_params(trial, space)
        rmses = [
            scores(y.loc[val], fit_predict(config, name, params, X.loc[train], y.loc[train], X.loc[val]))["rmse"]
            for train, val in splits
        ]
        trial.set_user_attr("std", float(np.std(rmses, ddof=1)))
        return float(np.mean(rmses))

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=settings["random_state"]),
    )
    for start in (settings.get("starting_trials") or {}).get(name, []):
        study.enqueue_trial(start)
    study.optimize(objective, n_trials=settings["n_trials"])
    return study.best_params, study


def outer_folds(config, data):
    validation = config["validation"]
    return temporal_cv(
        data, validation["cv_years"], horizon_days=validation["target_horizon_days"],
        strategy=validation["strategy"],
        train_years=validation.get("sliding_window", {}).get("train_years"),
    )


def nested_evaluation(config, data, settings, models, log):
    classification = config["columns"]["classification_target"]
    target = config["columns"]["regression_target"]
    rows, trials = [], []
    for year, train, val in outer_folds(config, data):
        log(f"\n=== OUTER FOLD {year} ===")
        features = FittedTaskFeatures(config, "regression")
        X = features.fit_transform(train)
        training_rows = train.loc[features.training_mask_]
        y = training_rows[target]
        eligible = val.loc[val[classification].eq(1) & val[target].notna()]
        X_val, y_val = features.transform(eligible), eligible[target]
        splits = inner_splits(training_rows, X, config)
        log(f"  {X.shape[1]} features, {len(X)} training rows, {len(splits)} inner folds, {len(X_val)} validation rows")

        reference = scores(y_val, fit_predict(config, REFERENCE_MODEL, None, X, y, X_val))
        rows.append({"fold": year, "model": REFERENCE_MODEL, "variant": "default", **reference})

        for name in models:
            default = scores(y_val, fit_predict(config, name, None, X, y, X_val))
            best_params, study = run_study(config, name, X, y, splits, settings)
            tuned = scores(y_val, fit_predict(config, name, best_params, X, y, X_val))
            rows.append({"fold": year, "model": name, "variant": "default", **default})
            rows.append({"fold": year, "model": name, "variant": "tuned", **tuned,
                         "inner_best_rmse": study.best_value, "params": json.dumps(best_params)})
            frame = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
            trials.append(frame.assign(fold=year, model=name))
            log(f"  {name}: default RMSE {default['rmse']:.1f} | tuned {tuned['rmse']:.1f} "
                f"(inner {study.best_value:.1f}) | {best_params}")
    return pd.DataFrame(rows), pd.concat(trials, ignore_index=True)


def final_study(config, data, settings, models, log):
    """Tune on all development rows (inner temporal folds); these are the parameters of the final model."""
    classification = config["columns"]["classification_target"]
    target = config["columns"]["regression_target"]
    log("\n=== FINAL STUDY (all development rows) ===")
    features = FittedTaskFeatures(config, "regression")
    X = features.fit_transform(data)
    training_rows = data.loc[features.training_mask_]
    y = training_rows[target]
    splits = inner_splits(training_rows, X, config)
    log(f"  {X.shape[1]} features, {len(X)} training rows, {len(splits)} inner folds")
    best = {}
    for name in models:
        params, study = run_study(config, name, X, y, splits, settings)
        best[name] = {"params": params, "inner_rmse": study.best_value}
        log(f"  {name}: best inner RMSE {study.best_value:.1f} | {params}")
    return best


def summary_text(results, models, settings):
    folds = [int(fold) for fold in sorted(results["fold"].unique())]
    lines = [
        "REGRESSION TUNING (nested temporal cross-validation)",
        "=" * 60,
        f"Optuna trials per study: {settings['n_trials']} | metric: RMSE in euros | outer folds: {folds}",
        "",
        "Mean over the outer folds (validation rows never seen by the tuning)",
    ]
    table = (results.groupby(["model", "variant"])[["rmse", "mae", "r2"]].mean()
             .round(3).reset_index())
    lines += [table.to_string(index=False), ""]
    for name in models:
        sub = results[results.model == name]
        default = sub[sub.variant == "default"].set_index("fold")
        tuned = sub[sub.variant == "tuned"].set_index("fold")
        gain = (tuned["rmse"] - default["rmse"]).round(1)
        inner = tuned["inner_best_rmse"].mean()
        outer = tuned["rmse"].mean()
        lines += [
            f"{name}",
            f"  RMSE tuned minus default, by fold: {gain.to_dict()}  (negative = tuning helped)",
            f"  mean gain {gain.mean():+.1f} EUR in {int((gain < 0).sum())} of {len(gain)} folds",
            f"  optimism check: inner RMSE {inner:.1f} vs outer RMSE {outer:.1f} "
            f"(optimism {outer - inner:+.1f}); report the outer one",
            "  parameters chosen by fold:",
        ] + [f"    {fold}: {tuned.loc[fold, 'params']}" for fold in tuned.index] + [""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Tune regression models with nested temporal CV.")
    parser.add_argument("--models", nargs="+", help="Overrides regression_tuning.models.")
    parser.add_argument("--no-final", action="store_true", help="Skip the final study on all development rows.")
    args = parser.parse_args()

    config = load_config()
    config["modeling"]["task"] = "regression"
    settings = config["regression_tuning"]
    models = args.models or settings["models"]
    missing = [m for m in models if m not in settings["search_spaces"]]
    if missing:
        raise ValueError(f"No regression_tuning.search_spaces for: {missing}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    output = Path(config["paths"]["results"]) / f"regression_tuning_{datetime.now():%Y-%m-%d_%H-%M-%S-%f}"
    output.mkdir(parents=True, exist_ok=False)
    messages = []

    def log(message):
        print(message, flush=True)
        messages.append(message)

    # Development years only: the 2024 holdout is excluded before anything is fitted.
    data = prepare_rows(load_development_data(config), config)
    results, trials = nested_evaluation(config, data, settings, models, log)
    results.to_csv(output / "nested_folds.csv", index=False)
    trials.to_csv(output / "trials.csv", index=False)
    summary = summary_text(results, models, settings)
    print("\n" + summary)
    (output / "summary.txt").write_text(summary + "\n", encoding="utf-8")

    if not args.no_final:
        best = final_study(config, data, settings, models, log)
        (output / "best_parameters.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(f"\nResults saved in: {output.resolve()}")


if __name__ == "__main__":
    main()
