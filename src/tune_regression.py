"""Hyperparameter tuning for regression: Optuna inside nested temporal cross-validation.

Every inner temporal fold fits its own imputation, history, engineering statistics,
encoding, scaling and consensus selection on its training rows only. Its matrices
are reused within that study; no fitted state is shared across folds. A separate
outer-training fit evaluates the chosen parameters on the later outer validation.

The minimum of many inner scores is optimistic. The reported outer-minus-inner
gap also reflects different time periods, so it is not an unbiased estimate of
search optimism. Development loading excludes 2024 before any fitting.

Usage:
    python -m src.tune_regression --output NEW_DIR  # nested evaluation, then final study
    python -m src.tune_regression --output NEW_DIR --no-final      # nested evaluation only
    python -m src.tune_regression --output NEW_DIR --models catboost
"""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
import hashlib
import platform
import importlib.metadata
from sklearn.dummy import DummyRegressor
from src.regression_feature_selection import temporal_inner_splits
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import PROJECT_ROOT, load_development_data
from src.regression_training_config import load_regression_config as load_config
from src.models import build_models
from src.pipeline_preprocessing import FittedTaskFeatures
from src.preprocessing import prepare_rows
from src.regression_tuning_validation import make_inner_folds
from src.validation import temporal_cv, temporal_split

EXPECTED_DATA_SHA256 = "93963c048b6be0da2b932714e938961c087db6aa6144903fbb3042bbdb37e5b5"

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


@dataclass(frozen=True)
class RegressionInnerFold:
    """Fold-local matrices; callers pass copies to estimators to protect reuse."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series


def prepare_inner_folds(config, rows):
    """Keep historical eligible-row boundaries, then fit each raw training portion.

    Numeric state uses all raw rows available at the inner cutoff, matching the
    outer-fit policy. Encoding/selection/model targets use known-spend returners.
    Validation labels are kept separate from predictor transformation.
    """
    classification = config["columns"]["classification_target"]
    target = config["columns"]["regression_target"]
    eligible = rows.loc[rows[classification].eq(1) & rows[target].notna()]
    folds = make_inner_folds(eligible, config)
    if len(folds) < 2:
        raise ValueError("Fewer than two valid inner folds; review hyperparameter_tuning.nested_cv.inner.")
    settings = config["hyperparameter_tuning"]["nested_cv"]["inner"]
    prepared = []
    for fold in folds:
        train, _ = temporal_split(
            rows, fold["validation_start"], fold["validation_end"],
            horizon_days=settings["target_horizon_days"], strategy=settings["strategy"],
            train_years=settings.get("train_years", config["validation"].get(
                "sliding_window", {}).get("train_years")),
        )
        features = FittedTaskFeatures(deepcopy(config), "regression")
        try:
            X_train = features.fit_transform(train)
        except ValueError as error:
            raise ValueError(
                f"Regression inner fold {fold['validation_start']:%Y-%m-%d} to "
                f"{fold['validation_end']:%Y-%m-%d} cannot fit features: {error}"
            ) from error
        validation = fold["val"]
        X_val = features.transform(validation.drop(columns=[classification, target]))
        prepared.append(RegressionInnerFold(
            X_train, train.loc[features.training_mask_, target].copy(),
            X_val, validation[target].copy(),
        ))
    return prepared


def run_study(config, name, folds, settings):
    """Optuna study that minimises the mean inner RMSE; returns (best_params, study)."""
    space = settings["search_spaces"][name]

    def objective(trial):
        params = suggest_params(trial, space)
        rmses = [
            scores(fold.y_val, fit_predict(
                config, name, params, fold.X_train.copy(deep=True),
                fold.y_train.copy(deep=True), fold.X_val.copy(deep=True),
            ))["rmse"]
            for fold in folds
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
    years = config["regression_tuning"].get("outer_cv_years")
    if (not isinstance(years, list) or not years or any(type(y) is not int for y in years)
            or years != sorted(set(years)) or any(y not in validation["cv_years"]
            or y >= validation["holdout_year"] for y in years)):
        raise ValueError("Invalid regression_tuning.outer_cv_years")
    return temporal_cv(
        data, years, horizon_days=validation["target_horizon_days"],
        strategy=validation["strategy"],
        train_years=validation.get("sliding_window", {}).get("train_years"),
    )


def inspect_protocol(config, expected_sha256=EXPECTED_DATA_SHA256):
    """Inspect actual development splits without constructing a fitted pipeline."""
    data = prepare_rows(load_development_data(config), config)
    path = PROJECT_ROOT / config["paths"]["train"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Training dataset fingerprint differs from reviewed source")
    columns = config["columns"]
    horizon = pd.Timedelta(days=config["validation"]["target_horizon_days"])
    settings = config["preprocessing"]["feature_selection"]["methods"]["rfecv"]

    def eligible(frame):
        return frame.loc[frame[columns["classification_target"]].eq(1)
                         & frame[columns["regression_target"]].notna()]

    def population(frame):
        return {"rows": len(frame), "customers": frame[columns["customer_id"]].nunique(),
                "first": str(frame.purchase_date.min().date()), "last": str(frame.purchase_date.max().date())}

    def boundary(train, val, start, end):
        if not (train.purchase_date + horizon < start).all():
            raise ValueError("Training label crosses validation boundary")
        return {"start": str(start.date()), "end_exclusive": str(end.date()),
                "training_purchase_before": str((start - horizon).date()), "embargo_verified": True,
                "train": population(train), "validation": population(val)}

    def rfecv(frame):
        frame = frame.sort_values("purchase_date", kind="stable")
        splits = temporal_inner_splits(frame.purchase_date, config, settings)
        return {"valid_count": len(splits), "subfolds": [
            boundary(frame.iloc[t], frame.iloc[v], frame.purchase_date.iloc[v].min(),
                     (frame.purchase_date.iloc[v[-1]+1] if v[-1]+1 < len(frame)
                      else frame.purchase_date.iloc[-1] + pd.Timedelta(days=1)))
            for t, v in splits]}

    def inner(frame):
        folds = make_inner_folds(eligible(frame), config)
        if len(folds) < 2:
            raise ValueError("Insufficient tuning folds")
        return [dict(boundary(f["train"], f["val"], f["validation_start"], f["validation_end"]),
                     rfecv=rfecv(f["train"])) for f in folds]

    outer = []
    for year, train, val in outer_folds(config, data):
        row = boundary(eligible(train), eligible(val), pd.Timestamp(year, 1, 1), pd.Timestamp(year+1, 1, 1))
        outer.append(dict(row, year=year, raw_train=population(train), raw_validation=population(val),
                          inner=inner(train), rfecv=rfecv(eligible(train))))
    return {"dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "outer": outer, "final_inner": inner(data)}


def diagnostic_scores(model, X, y, X_val, y_val, bands):
    model.fit(X, y)
    train = scores(y, np.maximum(0, model.predict(X)))
    prediction = np.maximum(0, model.predict(X_val))
    validation = scores(y_val, prediction)
    errors = pd.DataFrame({"error": prediction - y_val, "absolute": abs(prediction - y_val)})
    grouped = errors.groupby(pd.cut(y_val, [-np.inf, *bands, np.inf]), observed=True)
    by_band = {str(band): {"rows": len(rows), "bias": rows.error.mean(), "mae": rows.absolute.mean()}
               for band, rows in grouped}
    return dict(validation, **{"train_" + k: v for k, v in train.items()},
                **{"validation_minus_train_" + k: validation[k] - train[k] for k in train},
                actual_parameters=json.dumps(model.get_params(), default=str), errors_by_band=json.dumps(by_band))


def nested_evaluation(config, data, settings, models, log):
    classification = config["columns"]["classification_target"]
    target = config["columns"]["regression_target"]
    rows, trials = [], []
    for year, train, val in outer_folds(config, data):
        log(f"\n=== OUTER FOLD {year} ===")
        folds = prepare_inner_folds(config, train)
        features = FittedTaskFeatures(deepcopy(config), "regression")
        X = features.fit_transform(train)
        training_rows = train.loc[features.training_mask_]
        y = training_rows[target]
        eligible = val.loc[val[classification].eq(1) & val[target].notna()]
        X_val, y_val = features.transform(eligible), eligible[target]
        log(f"  {X.shape[1]} features, {len(X)} training rows, {len(folds)} inner folds, {len(X_val)} validation rows")

        def evaluate(name, params=None):
            if not settings.get("diagnostics"):
                return scores(y_val, fit_predict(config, name, params, X, y, X_val))
            estimator = (DummyRegressor(strategy=name) if name in ("mean", "median")
                         else build_model(config, name, params))
            return dict(diagnostic_scores(estimator, X, y, X_val, y_val,
                                          config["regression_delivery"]["spend_bins"]),
                        selected_features=json.dumps(list(X.columns)), feature_count=X.shape[1],
                        train_rows=len(X), validation_rows=len(X_val),
                        train_customers=training_rows[config["columns"]["customer_id"]].nunique(),
                        validation_customers=eligible[config["columns"]["customer_id"]].nunique())

        if settings.get("diagnostics"):
            for baseline in ("mean", "median"):
                rows.append(dict(fold=year, model=baseline, variant="baseline", **evaluate(baseline)))
        reference = evaluate(REFERENCE_MODEL)
        rows.append({"fold": year, "model": REFERENCE_MODEL, "variant": "default", **reference})

        for name in models:
            default = evaluate(name)
            best_params, study = run_study(config, name, folds, settings)
            tuned = evaluate(name, best_params)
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
    log("\n=== FINAL STUDY (all development rows) ===")
    folds = prepare_inner_folds(config, data)
    log(f"  {len(folds)} independently fitted inner folds; "
        f"feature counts {[fold.X_train.shape[1] for fold in folds]}")
    best = {}
    for name in models:
        params, study = run_study(config, name, folds, settings)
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
    parser.add_argument("--dry-run", action="store_true", help="Print split provenance without fitting.")
    parser.add_argument("--diagnostics", action="store_true", help="Record training and validation diagnostics.")
    parser.add_argument("--output", type=Path, help="New experiment directory (required for fitting).")
    args = parser.parse_args()
    if not any((args.models, args.no_final, args.diagnostics, args.output, args.dry_run)):
        args.dry_run = True

    config = load_config()
    config["modeling"]["task"] = "regression"
    settings = config["regression_tuning"]
    if hashlib.sha256((PROJECT_ROOT / config["paths"]["train"]).read_bytes()).hexdigest() != EXPECTED_DATA_SHA256:
        raise ValueError("Training dataset fingerprint differs from reviewed source")
    if args.dry_run:
        print(json.dumps(inspect_protocol(config), indent=2))
        return
    if args.output is None or args.output.exists():
        parser.error("--output must specify a new directory")
    settings["diagnostics"] = args.diagnostics
    models = args.models or settings["models"]
    missing = [m for m in models if m not in settings["search_spaces"]]
    if missing:
        raise ValueError(f"No regression_tuning.search_spaces for: {missing}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    output = args.output
    messages = []

    def log(message):
        print(message, flush=True)
        messages.append(message)

    # Development years only: the 2024 holdout is excluded before anything is fitted.
    data = prepare_rows(load_development_data(config), config)
    results, trials = nested_evaluation(config, data, settings, models, log)
    best = final_study(config, data, settings, models, log) if not args.no_final else None
    # Do not publish a partial accepted experiment when a later fit fails.
    output.mkdir(parents=True, exist_ok=False)
    results.to_csv(output / "nested_folds.csv", index=False)
    trials.to_csv(output / "trials.csv", index=False)
    summary = summary_text(results, models, settings)
    print("\n" + summary)
    (output / "summary.txt").write_text(summary + "\n", encoding="utf-8")

    if best is not None:
        (output / "best_parameters.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    metadata = {
        "dataset_sha256": EXPECTED_DATA_SHA256,
        "profile_sha256": hashlib.sha256((PROJECT_ROOT / "regression_training.yaml").read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("numpy", "pandas", "scikit-learn", "joblib", "optuna")},
        "outer_years": settings["outer_cv_years"],
        "note": "Development evaluation and parameter selection; not an untouched holdout.",
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nResults saved in: {output.resolve()}")


if __name__ == "__main__":
    main()
