"""Evaluate the frozen regression model once on the 2024 holdout.

The model and its parameters come from ``regression_delivery`` in config.yaml and are
fixed before this script is run. Everything is fitted on the purchases before the
holdout year (with the 90-day embargo) and scored on the holdout year:

1. the regressor on holdout returners with known spend, against a mean baseline;
2. its errors by range of actual spend;
3. the full system: the company classifier decides who returns, and the regressor
   predicts their spend (the delivery format), compared with P(return) x spend.

Usage:
    python -m src.evaluate_regression_holdout
"""

from datetime import datetime

import numpy as np
import pandas as pd

from src.classification_delivery import delivery_config
from src.data_loader import PROJECT_ROOT, load_config
from src.imputation import TaskPipeline
from src.pipeline_preprocessing import FittedTaskFeatures
from src.preprocessing import prepare_rows
from src.tune_regression import build_model, scores
from src.validation import temporal_cv


def holdout_split(config):
    """Training rows before the holdout year (with embargo) and the holdout rows."""
    validation = config["validation"]
    data = prepare_rows(pd.read_csv(PROJECT_ROOT / config["paths"]["train"]), config)
    (_, train, holdout), = temporal_cv(
        data, [validation["holdout_year"]],
        horizon_days=validation["target_horizon_days"], strategy=validation["strategy"],
    )
    return train, holdout


def error_by_spend(y_true, y_pred, edges):
    """Mean actual, mean predicted and MAE by range of actual spend."""
    bins = pd.cut(y_true, [-np.inf, *edges, np.inf])
    frame = pd.DataFrame({"actual": y_true, "predicted": y_pred, "range": bins})
    frame["abs_error"] = (frame["actual"] - frame["predicted"]).abs()
    return frame.groupby("range", observed=True).agg(
        rows=("actual", "size"), mean_actual=("actual", "mean"),
        mean_predicted=("predicted", "mean"), mae=("abs_error", "mean"),
    ).round(1)


def main():
    config = load_config()
    config["modeling"]["task"] = "regression"
    final = config["regression_delivery"]
    classification = config["columns"]["classification_target"]
    target = config["columns"]["regression_target"]

    train, holdout = holdout_split(config)
    features = FittedTaskFeatures(config, "regression")
    X = features.fit_transform(train)
    y = train.loc[features.training_mask_, target]
    returners = holdout.loc[holdout[classification].eq(1) & holdout[target].notna()]
    X_holdout, y_holdout = features.transform(returners), returners[target]

    # 1. Regressor alone, against the mean baseline.
    regressor_rows, predictions = [], {}
    for name, params in [("dummy_mean", None), (final["model"], final["parameters"])]:
        model = build_model(config, name, params).fit(X, y)
        predictions[name] = np.maximum(0, model.predict(X_holdout))
        regressor_rows.append({"model": name, **scores(y_holdout, predictions[name])})
    final_model = model
    regressor = pd.DataFrame(regressor_rows).round(3)

    # 2. Errors of the final model by range of actual spend.
    by_spend = error_by_spend(y_holdout, predictions[final["model"]], final["spend_bins"])

    # 3. Full system with the company classifier.
    selected = delivery_config(config, final["classifier"], profile="finalists")
    threshold = selected["modeling"]["evaluation"]["classification_threshold"]
    classifier = TaskPipeline(selected, "classification", final["classifier"]).fit(
        train, model_parameters=selected["classification_delivery"]["parameters"]
    )
    labelled = holdout.loc[
        holdout[classification].isin([0, 1])
        & ~(holdout[classification].eq(1) & holdout[target].isna())
    ]
    probability = classifier.predict(labelled)
    returns = probability >= threshold
    spend = np.maximum(0, final_model.predict(features.transform(labelled)))
    actual = np.where(labelled[classification].eq(1), labelled[target], 0.0)
    system = pd.DataFrame([
        {"prediction": "spend if predicted to return, else 0 (delivery)",
         **scores(actual, np.where(returns, spend, 0.0))},
        {"prediction": "P(return) x spend", **scores(actual, probability * spend)},
        {"prediction": "spend for every purchase (no classifier)", **scores(actual, spend)},
        {"prediction": "mean of actual spend (reference)",
         **scores(actual, np.full(len(actual), actual.mean()))},
    ]).round(3)

    summary = "\n".join([
        "REGRESSION HOLDOUT (evaluated once)",
        "=" * 60,
        f"Model: {final['model']} {final['parameters']} | holdout year {config['validation']['holdout_year']}",
        f"Training rows: {len(X)} | features: {X.shape[1]} | holdout returners with spend: {len(X_holdout)}",
        "",
        "1. Regressor on holdout returners",
        regressor.to_string(index=False),
        "",
        "2. Final model errors by actual spend (EUR)",
        by_spend.to_string(),
        "",
        f"3. System with {final['classifier']} (threshold {threshold}) on {len(labelled)} labelled purchases: "
        f"{int(returns.sum())} predicted to return, {int(labelled[classification].eq(1).sum())} returned",
        system.to_string(index=False),
    ])
    print("\n" + summary)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output = PROJECT_ROOT / config["paths"]["results"] / f"regression_holdout_{timestamp}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.txt").write_text(summary, encoding="utf-8")
    regressor.to_csv(output / "regressor_metrics.csv", index=False)
    by_spend.to_csv(output / "errors_by_spend.csv")
    system.to_csv(output / "system_metrics.csv", index=False)
    print(f"\nResults saved in: {output.resolve()}")


if __name__ == "__main__":
    main()