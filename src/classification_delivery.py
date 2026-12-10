"""Stage 12 - Final classification refit and batch prediction.

Refitting invokes stages 04-09; prediction transforms with saved state and never reruns
selection fitting.

Refit a configured classifier or regenerate its ordered Kaggle submission.

Legacy and finalist profiles preserve separate settings and artifact names. The
saved pipeline owns preprocessing and its threshold; prediction never refits them.
This is a local batch CLI, not a production API, UI, or regression delivery service.
"""

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT, load_config
from src.imputation import TaskPipeline
from src.preprocessing import prepare_rows


def write_atomic(path, write):
    """Replace an output only after its complete temporary file is written.

    Parameters:
        path: Destination Path; its parent directory is created if needed.
        write: Callable receiving a temporary Path and writing the complete payload
            there.

    Returns:
        None; replaces path and removes the temporary file when present.

    Notes:
        A failed writer must not expose a partial model/submission as the final
        artifact; the original writer exception propagates.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        write(temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def model_path(config):
    """Resolve the invoked profile model artifact location.

    Parameters:
        config: Model directory and classification_delivery.model_file settings.

    Returns:
        Path: Project-root-relative or configured absolute model path.

    Notes:
        Does not create directories or load a model.
    """
    return (
        PROJECT_ROOT / config["paths"]["models"]
        / config["classification_delivery"]["model_file"]
    )


def delivery_config(config, model_name, *, profile="legacy"):
    """Build an isolated legacy/finalist configuration for one classifier.

    Parameters:
        config: Base configuration left unchanged.
        model_name: Selected configured classifier.
        profile: legacy or finalists.

    Returns:
        dict: Deep-copied configuration with profile paths, threshold, and overrides.

    Notes:
        Finalists offer all frozen candidate features. Unspecified estimator values
        still inherit base settings; this is not a fresh tuning step. Invalid
        profile/model selections raise.
    """
    selected = deepcopy(config)
    delivery = selected["classification_delivery"]

    if profile == "finalists":
        finalists = delivery["finalists"]
        alternative = finalists["models"].get(model_name)
        if alternative is None:
            raise ValueError(f"No finalists delivery configuration for {model_name}.")
        delivery["model_file"] = f"classification_finalists_{model_name}.joblib"
        delivery["submission_file"] = f"kaggle_submission_finalists_{model_name}.csv"
        selected["preprocessing"]["feature_engineering"] = {
            "enabled": True,
            "features": finalists["features"].copy(),
        }
    elif profile == "legacy":
        if model_name == delivery["model"]:
            return selected
        alternative = delivery.get("alternatives", {}).get(model_name)
        if alternative is None:
            raise ValueError(f"No delivery configuration for {model_name}.")
        delivery["model_file"] = alternative["model_file"]
        delivery["submission_file"] = alternative["submission_file"]
    else:
        raise ValueError(f"Unknown delivery profile: {profile}.")

    delivery["model"] = model_name
    delivery["parameters"] = alternative["parameters"]
    selected["modeling"]["evaluation"]["classification_threshold"] = alternative["threshold"]
    return selected


def train_classifier(config):
    """Refit and save the selected classifier using labels available before test start.

    Parameters:
        config: Selected delivery profile, training path, targets, and horizon/start
            settings.

    Returns:
        Path: Saved complete TaskPipeline artifact.

    Notes:
        Reads full training data, prepares dates, and retains valid labels with date +
        horizon < prediction_start. Fits preparation and model together; submission
        refitting may include former holdout rows but creates no new evaluation score.
    """
    delivery = config["classification_delivery"]
    start = pd.Timestamp(delivery["prediction_start"])
    horizon = pd.Timedelta(days=config["validation"]["target_horizon_days"])
    date = config["preprocessing"]["date_features"]["source_column"]
    target = config["columns"]["classification_target"]

    raw_train = pd.read_csv(PROJECT_ROOT / config["paths"]["train"])
    train = prepare_rows(raw_train, config)
    eligible = (train[date] + horizon < start) & train[target].isin([0, 1])
    train = train.loc[eligible]
    if train[target].nunique() != 2:
        raise ValueError("Eligible training data must contain both classification labels.")

    pipeline = TaskPipeline(config, "classification", delivery["model"])
    pipeline.fit(train, model_parameters=delivery.get("parameters"))
    path = model_path(config)
    write_atomic(path, lambda temporary: joblib.dump(pipeline, temporary))
    print(f"Trained on {len(train)} purchases through {train[date].max():%Y-%m-%d}.")
    print(f"Saved classifier: {path}")
    return path


def write_submission(config):
    """Generate an ordered binary submission from a saved classifier.

    Parameters:
        config: Artifact/test/sample/output paths for the invoked profile.

    Returns:
        Path: Atomically written submission CSV.

    Notes:
        Uses the saved pipeline threshold/start/target contract, validates unique
        matching IDs, and orders inputs to the sample before prediction. Requires one
        finite probability per ID; does not refit or use labels.
    """
    delivery = config["classification_delivery"]
    pipeline = joblib.load(model_path(config))
    fitted_config = pipeline.config
    target = fitted_config["columns"]["classification_target"]
    threshold = fitted_config["modeling"]["evaluation"]["classification_threshold"]
    date = fitted_config["preprocessing"]["date_features"]["source_column"]
    start = pd.Timestamp(fitted_config["classification_delivery"]["prediction_start"])

    test = pd.read_csv(PROJECT_ROOT / config["paths"]["test"], dtype={"ID": "string"})
    sample = pd.read_csv(PROJECT_ROOT / delivery["sample_submission"], dtype={"ID": "string"})
    if list(sample.columns) != ["ID", target]:
        raise ValueError("Sample submission columns must match ID and the classification target.")
    test_ids, sample_ids = pd.Index(test["ID"]), pd.Index(sample["ID"])
    if (
        test_ids.hasnans or sample_ids.hasnans or not test_ids.is_unique
        or not sample_ids.is_unique or len(test_ids) != len(sample_ids)
        or not sample_ids.isin(test_ids).all()
    ):
        raise ValueError("Test and sample submission must have the same unique, nonmissing IDs.")

    dates = pd.to_datetime(test[date], errors="coerce")
    if dates.lt(start).any():
        raise ValueError(f"Test contains purchases before the saved prediction start ({start:%Y-%m-%d}).")

    test = test.set_index("ID").loc[sample_ids].reset_index()
    probabilities = pipeline.predict(test)
    if probabilities.shape != (len(sample),) or not np.isfinite(probabilities).all():
        raise ValueError("Expected one finite repeat-purchase probability per ID.")
    submission = sample.assign(**{target: (probabilities >= threshold).astype(int)})

    path = PROJECT_ROOT / config["paths"]["results"] / delivery["submission_file"]
    write_atomic(path, lambda temporary: submission.to_csv(temporary, index=False))
    print(f"Saved {len(submission)} predictions at threshold {threshold:.3f}: {path}")
    return path


def main():
    """Dispatch local classification train/predict commands for the requested profile.

    Returns:
        None; parses sys.argv and invokes training or submission generation.

    Notes:
        Default profile is legacy; finalists requires an explicit model. This batch
        CLI is not a deployed API or a regression delivery workflow.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "predict"])
    parser.add_argument("--profile", choices=["legacy", "finalists"], default="legacy")
    parser.add_argument("--model", help="Select a configured model (legacy default: Random Forest).")
    args = parser.parse_args()
    if args.profile == "finalists" and args.model is None:
        parser.error("--profile finalists requires --model.")
    config = load_config()
    if args.model:
        try:
            config = delivery_config(config, args.model, profile=args.profile)
        except ValueError as error:
            parser.error(str(error))
    if args.command == "train":
        train_classifier(config)
    else:
        write_submission(config)


if __name__ == "__main__":
    main()
