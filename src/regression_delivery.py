"""Train a Regression pipeline or write gated batch predictions from trusted models."""

import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from importlib.metadata import version
from pathlib import Path
import platform
import re
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.utils.validation import check_is_fitted

from src.classification_delivery import require_new_output, write_atomic
from src.data_loader import PROJECT_ROOT, load_config
from src.imputation import TaskPipeline
from src.preprocessing import prepare_rows


def resolve_config(config):
    """Apply task-specific overrides to the shared operational configuration."""
    resolved = deepcopy(config)
    profile = resolved.pop("regression")

    def merge(target, overrides):
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                merge(target[key], value)
            else:
                target[key] = deepcopy(value)

    merge(resolved, profile["overrides"])
    if resolved["validation"]["target_horizon_days"] != 90:
        raise ValueError("The assignment requires a 90-day target horizon")
    if resolved["hyperparameter_tuning"]["nested_cv"]["inner"]["target_horizon_days"] != 90:
        raise ValueError("Inner and outer horizons must both be 90 days")
    if resolved["preprocessing"]["invalid_values"].get("apply_to_tasks") != ["regression"]:
        raise ValueError("Regression cleaning must be restricted to Regression")
    return resolved, deepcopy(profile["delivery"])


def digest(data):
    return sha256(data).hexdigest()


def path_from_root(path):
    return PROJECT_ROOT / Path(path)


def train(config, delivery, artifact, manifest):
    """Fit on mature raw training purchases and publish a new model and manifest."""
    artifact, manifest = require_new_output(artifact), require_new_output(manifest)
    if artifact.resolve() == manifest.resolve():
        raise ValueError("Model and manifest paths must be different")
    data = path_from_root(config["paths"]["train"]).read_bytes()
    expected = delivery.get("training_sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected) or digest(data) != expected.lower():
        raise ValueError("Training data does not match the configured trusted fingerprint")
    rows = prepare_rows(pd.read_csv(BytesIO(data)), config)
    date = config["preprocessing"]["date_features"]["source_column"]
    start = pd.Timestamp(delivery["prediction_start"])
    rows = rows.loc[rows[date] + pd.Timedelta(days=90) < start].copy()
    pipeline = TaskPipeline(config, "regression", delivery["model"])
    pipeline.fit(rows, model_parameters=delivery["parameters"])
    model_buffer = BytesIO()
    joblib.dump(pipeline, model_buffer)
    payload = model_buffer.getvalue()
    effective = {"pipeline": config, "delivery": delivery}
    canonical = json.dumps(effective, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    metadata = {
        "format_version": 1, "task": "regression", "unit": "EUR",
        "model": delivery["model"], "parameters": delivery["parameters"],
        "model_sha256": digest(payload), "dataset_sha256": digest(data),
        "resolved_config_sha256": digest(canonical.encode("utf-8")),
        "resolved_config": effective, "prediction_start": str(start.date()),
        "selected_features": pipeline.selected_features_,
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib")},
    }
    write_atomic(artifact, lambda p: p.write_bytes(payload))
    write_atomic(manifest, lambda p: p.write_text(json.dumps(metadata, indent=2), encoding="utf-8"))
    return metadata


def load_trusted(path, expected_sha256, task, manifest=None):
    """Verify an independently supplied hash before loading trusted joblib bytes."""
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError(f"A trusted SHA-256 is required for {task}")
    payload = Path(path).read_bytes()
    if digest(payload) != expected_sha256.lower():
        raise ValueError(f"{task} artifact hash mismatch")
    if manifest is not None:
        metadata = json.loads(Path(manifest).read_text(encoding="utf-8"))
        recorded = metadata.get("model_sha256", metadata.get("artifact", {}).get("sha256"))
        if recorded != expected_sha256.lower():
            raise ValueError("Regression manifest does not match trusted artifact hash")
        if metadata.get("unit") != "EUR":
            raise ValueError("Regression manifest has incompatible target units")
        if metadata.get("python") != platform.python_version():
            raise ValueError("Regression Python version differs from manifest")
        overrides = metadata.get("verified_runtime_versions", {})
        for name in ("numpy", "pandas", "scikit-learn", "joblib"):
            expected_version = overrides.get(name, metadata.get("versions", {}).get(name))
            if not expected_version or version(name) != expected_version:
                raise ValueError(f"Regression dependency version mismatch: {name}")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        pipeline = joblib.load(BytesIO(payload))
    if not isinstance(pipeline, TaskPipeline) or pipeline.task != task:
        raise ValueError(f"Incompatible {task} pipeline")
    check_is_fitted(pipeline.model)
    features = list(pipeline.selected_features_)
    if not features or features != list(pipeline.model.feature_names_in_) or features != list(pipeline.features.selected_features_):
        raise ValueError(f"Incompatible {task} feature schema")
    if pipeline.config["validation"]["target_horizon_days"] != 90:
        raise ValueError(f"Incompatible {task} target horizon")
    if manifest is not None and features != metadata.get("selected_features"):
        raise ValueError("Regression feature schema differs from manifest")
    if manifest is not None:
        if metadata.get("target", "spend_next_90d") != "spend_next_90d":
            raise ValueError("Regression manifest has an incompatible target")
        start = pd.Timestamp(metadata["prediction_start"])
        history = pipeline.features.numeric.preprocessor.history_
        if history.purchase_date.max() + pd.Timedelta(days=90) >= start:
            raise ValueError("Regression fitted history crosses its prediction cutoff")
        recorded_alpha = metadata.get("selected_alpha", metadata.get("parameters", {}).get("alpha"))
        if recorded_alpha is not None and pipeline.model.get_params().get("alpha") != recorded_alpha:
            raise ValueError("Regression model parameters differ from manifest")
        if metadata.get("model") and pipeline.model_name != metadata["model"]:
            raise ValueError("Regression model type differs from manifest")
        for name, value in metadata.get("parameters", {}).items():
            if pipeline.model.get_params().get(name) != value:
                raise ValueError("Regression model parameters differ from manifest")
    return pipeline


def predict(config, delivery, classifier, regression, output, returners=None):
    """Use fitted models only; write ordered all-ID and optional returner CSVs."""
    output = require_new_output(output)
    if returners is not None:
        returners = require_new_output(returners)
        if output.resolve() == returners.resolve():
            raise ValueError("Output paths must be different")
    test = pd.read_csv(path_from_root(config["paths"]["test"]), dtype={"ID": "string"})
    sample = pd.read_csv(path_from_root(config["classification_delivery"]["sample_submission"]), dtype={"ID": "string"})
    ids, expected = pd.Index(test.ID), pd.Index(sample.ID)
    if ids.hasnans or expected.hasnans or not ids.is_unique or not expected.is_unique or len(ids) != len(expected) or not expected.isin(ids).all():
        raise ValueError("Test and sample IDs must match uniquely")
    test = test.set_index("ID").loc[expected].reset_index()
    date = config["preprocessing"]["date_features"]["source_column"]
    dates = pd.to_datetime(test[date], errors="coerce")
    classifier_start = pd.Timestamp(classifier.config["classification_delivery"]["prediction_start"])
    regression_start = pd.Timestamp(delivery["prediction_start"])
    history = regression.features.numeric.preprocessor.history_
    if history.purchase_date.max() + pd.Timedelta(days=90) >= regression_start:
        raise ValueError("Configured cutoff is incompatible with Regression fitted history")
    if dates.isna().any() or dates.lt(max(classifier_start, regression_start)).any():
        raise ValueError("Prediction dates must be on or after both fitted cutoffs")
    classifier_name = delivery["classification_model"]
    if classifier.model_name != classifier_name:
        raise ValueError("Classification artifact does not match configured model")
    threshold = float(classifier.config["modeling"]["evaluation"]["classification_threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Classification threshold must be between zero and one")
    probability = np.asarray(classifier.predict(test), dtype=float)
    if probability.shape != (len(test),) or not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Invalid classification probabilities")
    decision = probability >= threshold
    spend = np.full(len(test), np.nan)
    if decision.any():
        values = np.asarray(regression.predict(test.loc[decision]), dtype=float)
        if values.shape != (int(decision.sum()),) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid Regression predictions")
        spend[decision] = np.round(values, 2)
    result = pd.DataFrame({"ID": test.ID, "repeat_purchase_90d": decision.astype(int), "spend_next_90d": spend})
    write_atomic(output, lambda p: result.to_csv(p, index=False))
    if returners is not None:
        write_atomic(returners, lambda p: result.loc[decision].to_csv(p, index=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "predict"])
    parser.add_argument("--model", type=Path, help="Regression artifact path")
    parser.add_argument("--manifest", type=Path, help="Regression manifest path")
    parser.add_argument("--regression-sha256", help="Independently trusted Regression artifact hash")
    parser.add_argument("--classifier", type=Path, help="Classification artifact path")
    parser.add_argument("--classifier-sha256", help="Independently trusted Classification artifact hash")
    parser.add_argument("--output", type=Path, help="New all-ID CSV path")
    parser.add_argument("--returners-output", type=Path, help="Override the configured returners-only CSV path")
    args = parser.parse_args()
    config, delivery = resolve_config(load_config())
    model = args.model or path_from_root(delivery["model_file"])
    manifest = args.manifest or path_from_root(delivery["manifest_file"])
    if args.command == "train":
        if args.regression_sha256 or args.classifier or args.classifier_sha256 or args.output or args.returners_output:
            parser.error("Prediction options cannot be used with train")
        result = train(config, delivery, model, manifest)
        print(json.dumps({"model": str(model), "manifest": str(manifest), "model_sha256": result["model_sha256"]}, indent=2))
    else:
        classifier_path = args.classifier or path_from_root(delivery["classification_model_file"])
        classifier_hash = args.classifier_sha256 or (delivery["classification_sha256"] if not args.classifier else None)
        regression_hash = args.regression_sha256 or (delivery["regression_sha256"] if not args.model else None)
        classifier = load_trusted(classifier_path, classifier_hash, "classification")
        regression = load_trusted(model, regression_hash, "regression", manifest)
        output = args.output or path_from_root(delivery["combined_file"])
        returners = args.returners_output or (path_from_root(delivery["returners_file"]) if delivery.get("returners_file") else None)
        result = predict(config, delivery, classifier, regression, output, returners)
        print(f"Published {len(result)} rows to {output}")
        if returners is not None:
            print(f"Published {result.repeat_purchase_90d.sum()} predicted returners to {returners}")


if __name__ == "__main__":
    main()
