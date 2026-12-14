"""Train the final regression model or write the regression delivery file.

The regressor is the frozen model in ``regression_delivery`` (config.yaml). The
repeat-purchase decision comes from the saved company classifier, so the
regression delivery agrees with the classification one. Spend is filled only
for purchases predicted to return; it is left empty for the others, as in the
training data.

Usage:
    python -m src.classification_delivery train --profile finalists --model logistic_regression
    python -m src.regression_delivery train
    python -m src.regression_delivery predict
"""

import argparse

import joblib
import numpy as np
import pandas as pd

from src.classification_delivery import delivery_config, model_path, write_atomic
from src.data_loader import PROJECT_ROOT, load_config
from src.imputation import TaskPipeline
from src.preprocessing import prepare_rows


def regressor_path(config):
    return (
        PROJECT_ROOT / config["paths"]["models"]
        / config["regression_delivery"]["model_file"]
    )


def train_regressor(config):
    """Fit the frozen regression model on every purchase whose 90-day target is known."""
    delivery = config["regression_delivery"]
    start = pd.Timestamp(config["classification_delivery"]["prediction_start"])
    horizon = pd.Timedelta(days=config["validation"]["target_horizon_days"])
    date = config["preprocessing"]["date_features"]["source_column"]

    train = prepare_rows(pd.read_csv(PROJECT_ROOT / config["paths"]["train"]), config)
    train = train.loc[train[date] + horizon < start]

    # The pipeline keeps the returners with known spend for the model itself.
    pipeline = TaskPipeline(config, "regression", delivery["model"])
    pipeline.fit(train, model_parameters=delivery["parameters"])
    path = regressor_path(config)
    write_atomic(path, lambda temporary: joblib.dump(pipeline, temporary))
    print(f"Trained on {int(pipeline.features.training_mask_.sum())} returners with known spend "
          f"(purchases through {train[date].max():%Y-%m-%d}).")
    print(f"Saved regressor: {path}")
    return path


def write_delivery(config):
    """Classifier decides who returns; the regressor predicts their spend."""
    delivery = config["regression_delivery"]
    classification = config["columns"]["classification_target"]
    target = config["columns"]["regression_target"]
    date = config["preprocessing"]["date_features"]["source_column"]
    start = pd.Timestamp(config["classification_delivery"]["prediction_start"])

    classifier_path = model_path(delivery_config(config, delivery["classifier"], profile="finalists"))
    if not classifier_path.exists():
        raise FileNotFoundError(
            f"Saved classifier not found: {classifier_path}. Run "
            f"`python -m src.classification_delivery train --profile finalists "
            f"--model {delivery['classifier']}` first."
        )
    classifier = joblib.load(classifier_path)
    regressor = joblib.load(regressor_path(config))
    threshold = classifier.config["modeling"]["evaluation"]["classification_threshold"]

    test = pd.read_csv(PROJECT_ROOT / config["paths"]["test"], dtype={"ID": "string"})
    sample = pd.read_csv(
        PROJECT_ROOT / config["classification_delivery"]["sample_submission"], dtype={"ID": "string"}
    )
    test_ids, sample_ids = pd.Index(test["ID"]), pd.Index(sample["ID"])
    if (
        test_ids.hasnans or not test_ids.is_unique or len(test_ids) != len(sample_ids)
        or not sample_ids.isin(test_ids).all()
    ):
        raise ValueError("Test and sample submission must have the same unique, nonmissing IDs.")
    if pd.to_datetime(test[date], errors="coerce").lt(start).any():
        raise ValueError(f"Test contains purchases before the prediction start ({start:%Y-%m-%d}).")
    test = test.set_index("ID").loc[sample_ids].reset_index()

    probability = classifier.predict(test)
    returns = probability >= threshold
    spend = regressor.predict(test)
    if not (np.isfinite(probability).all() and np.isfinite(spend).all() and (spend >= 0).all()):
        raise ValueError("Expected finite probabilities and finite, non-negative spend.")

    output = pd.DataFrame({
        "ID": test["ID"],
        classification: returns.astype(int),
        target: np.where(returns, np.round(spend, 2), np.nan),
    })
    path = PROJECT_ROOT / config["paths"]["results"] / delivery["delivery_file"]
    write_atomic(path, lambda temporary: output.to_csv(temporary, index=False))
    print(f"Saved {len(output)} rows ({int(returns.sum())} predicted to return, threshold {threshold:.3f}): {path}")
    print(f"Predicted spend for returners: mean {spend[returns].mean():.0f} EUR, "
          f"median {np.median(spend[returns]):.0f} EUR, max {spend[returns].max():.0f} EUR.")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "predict"])
    args = parser.parse_args()
    config = load_config()
    if args.command == "train":
        train_regressor(config)
    else:
        write_delivery(config)


if __name__ == "__main__":
    main()