"""Synthetic checks for the operational Regression delivery contract."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_config
from src.regression_training_config import load_regression_config
from src import regression_delivery as delivery
pytest_plugins = ("tests.test_regression_temporal_isolation",)


def test_default_config_preserves_historical_pipeline():
    operational, settings = delivery.resolve_config(load_config())
    assert operational == load_regression_config()
    assert settings["model"] == "lasso"
    assert settings["parameters"]["alpha"] == 100
    assert settings["returners_file"] == "results/regression_returners.csv"
    assert settings["alpha_grid"] == [1, 10, 28.4845844185308, 100, 1000]
    assert operational["classification_delivery"]["finalists"]["models"]["logistic_regression"]["threshold"] == .425
    changed = load_config()
    changed["regression"]["delivery"]["parameters"]["alpha"] = 12
    assert delivery.resolve_config(changed)[1]["parameters"]["alpha"] == 12
    changed["validation"]["target_horizon_days"] = 30
    with pytest.raises(ValueError, match="90-day"):
        delivery.resolve_config(changed)


def test_train_reload_and_gated_prediction(config, purchases, tmp_path, monkeypatch):
    cfg = deepcopy(config)
    path = tmp_path / "train.csv"
    boundary = purchases.iloc[:2].copy()
    boundary["purchase_date"] = pd.to_datetime(["2021-10-02", "2021-10-03"])
    purchases = pd.concat([purchases, boundary], ignore_index=True)
    purchases.to_csv(path, index=False)
    cfg["paths"]["train"] = str(path)
    params = {"model": "lasso", "classification_model": "logistic_regression", "parameters": {"alpha": 12.0}, "prediction_start": "2022-01-01",
              "training_sha256": sha256(path.read_bytes()).hexdigest()}
    model, manifest = tmp_path / "model.joblib", tmp_path / "manifest.json"
    metadata = delivery.train(cfg, params, model, manifest)
    assert metadata["parameters"]["alpha"] == 12
    assert metadata["resolved_config"]["pipeline"]["paths"]["train"] == str(path)
    assert metadata["resolved_config"]["delivery"]["parameters"]["alpha"] == 12
    assert metadata["dataset_sha256"] == params["training_sha256"]
    assert metadata["model_sha256"] == sha256(model.read_bytes()).hexdigest()
    loaded = delivery.load_trusted(model, metadata["model_sha256"], "regression", manifest)
    assert loaded.model.alpha == 12
    assert loaded.features.numeric.preprocessor.history_.purchase_date.max() + pd.Timedelta(days=90) < pd.Timestamp(params["prediction_start"])
    assert loaded.features.numeric.preprocessor.history_.purchase_date.max() == pd.Timestamp("2021-10-02")
    with pytest.raises(ValueError, match="hash mismatch"):
        delivery.load_trusted(model, "0" * 64, "regression", manifest)
    with pytest.raises(FileExistsError):
        delivery.train(cfg, params, model, manifest)

    rows = purchases.iloc[:3].copy()
    rows["purchase_date"] = "2022-01-01"
    rows.to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"ID": rows.ID.iloc[::-1].astype(str), "repeat_purchase_90d": 0}).to_csv(tmp_path / "sample.csv", index=False)
    cfg["paths"]["test"] = str(tmp_path / "test.csv")
    cfg["classification_delivery"]["sample_submission"] = str(tmp_path / "sample.csv")
    cfg["classification_delivery"]["finalists"]["models"]["logistic_regression"]["threshold"] = .8
    classifier = Mock()
    classifier.model_name = "logistic_regression"
    classifier.config = {
        "classification_delivery": {"prediction_start": "2022-01-01"},
        "modeling": {"evaluation": {"classification_threshold": .6}},
    }
    classifier.predict.return_value = np.array([.59, .6, .9])
    monkeypatch.setattr(delivery.TaskPipeline, "fit", Mock(side_effect=AssertionError("prediction must not fit")))
    result = delivery.predict(cfg, params, classifier, loaded, tmp_path / "all.csv", tmp_path / "returners.csv")
    assert result.ID.tolist() == rows.ID.iloc[::-1].astype(str).tolist()
    assert result.repeat_purchase_90d.tolist() == [0, 1, 1]
    assert pd.isna(result.spend_next_90d.iloc[0])
    filtered = pd.read_csv(tmp_path / "returners.csv", dtype={"ID": "string"})
    assert filtered.columns.tolist() == ["ID", "repeat_purchase_90d", "spend_next_90d"]
    assert filtered.ID.tolist() == result.ID.iloc[1:].tolist()
    assert filtered.repeat_purchase_90d.tolist() == [1, 1]
    np.testing.assert_allclose(filtered.spend_next_90d, result.spend_next_90d.iloc[1:])
    direct = [loaded.predict(rows.loc[[index]])[0] for index in rows.index]
    np.testing.assert_allclose(loaded.predict(rows), direct)
    rows["purchase_date"] = "2021-12-31"
    rows.to_csv(tmp_path / "test.csv", index=False)
    with pytest.raises(ValueError, match="Prediction dates"):
        delivery.predict(cfg, params, classifier, loaded, tmp_path / "before-cutoff.csv")
    assert not (tmp_path / "before-cutoff.csv").exists()


def test_approved_artifacts_match_existing_batch(tmp_path):
    baseline_path = Path("phase9b_baseline.json")
    combined_path = Path("phase9c_combined_verification.csv")
    if not baseline_path.exists() or not combined_path.exists():
        pytest.skip("Private local baseline evidence is not provisioned")
    cfg, settings = delivery.resolve_config(load_config())
    classifier = delivery.load_trusted(delivery.path_from_root(settings["classification_model_file"]), settings["classification_sha256"], "classification")
    regression = delivery.load_trusted(delivery.path_from_root(settings["model_file"]), settings["regression_sha256"], "regression", delivery.path_from_root(settings["manifest_file"]))
    result = delivery.predict(cfg, settings, classifier, regression, tmp_path / "actual.csv")
    expected = pd.read_csv(combined_path, dtype={"ID": "string"})
    pd.testing.assert_frame_equal(result, expected, check_dtype=False, atol=1e-8, rtol=0)
    baseline = json.loads(baseline_path.read_text())
    test = pd.read_csv(delivery.path_from_root(cfg["paths"]["test"]), dtype={"ID": "string"}).set_index("ID").loc[result.ID].reset_index()
    np.testing.assert_array_equal(classifier.predict(test), baseline["probabilities"])
    np.testing.assert_array_equal(result.repeat_purchase_90d, baseline["decisions"])


def test_operational_alpha_grid_is_read_from_yaml(tmp_path, monkeypatch, capsys):
    from src import select_regression_alpha as study
    source = tmp_path / "train.csv"
    source.write_text("synthetic input", encoding="utf-8")
    cfg = load_config()
    cfg["paths"]["train"] = str(source)
    cfg["regression"]["delivery"]["training_sha256"] = sha256(source.read_bytes()).hexdigest()
    cfg["regression"]["delivery"]["alpha_grid"] = [2.0, 7.0]
    monkeypatch.setattr(study, "load_config", lambda: cfg)
    monkeypatch.setattr(study, "inspect_protocol", lambda config, expected_sha256: {"final_inner": []})
    monkeypatch.setattr(sys, "argv", ["select_regression_alpha", "--profile", "operational"])
    study.main()
    assert json.loads(capsys.readouterr().out)["grid"] == [2.0, 7.0]


def test_terminal_train_dispatches_explicit_paths(tmp_path, monkeypatch, capsys):
    model, manifest = tmp_path / "new.joblib", tmp_path / "new.json"
    train = Mock(return_value={"model_sha256": "a" * 64})
    monkeypatch.setattr(delivery, "train", train)
    monkeypatch.setattr(sys, "argv", ["regression_delivery", "train", "--model", str(model), "--manifest", str(manifest)])
    delivery.main()
    cfg, settings, actual_model, actual_manifest = train.call_args.args
    assert actual_model == model and actual_manifest == manifest
    assert settings["model"] == "lasso" and settings["parameters"]["alpha"] == 100
    assert json.loads(capsys.readouterr().out)["model_sha256"] == "a" * 64


def test_terminal_predict_defaults_to_returners_export(tmp_path, monkeypatch):
    classifier, regressor = object(), object()
    predict = Mock(return_value=pd.DataFrame({"repeat_purchase_90d": [0, 1]}))
    monkeypatch.setattr(delivery, "load_trusted", Mock(side_effect=[classifier, regressor]))
    monkeypatch.setattr(delivery, "predict", predict)
    monkeypatch.setattr(delivery, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["regression_delivery", "predict"])

    delivery.main()

    assert predict.call_args.args[2:] == (
        classifier, regressor,
        tmp_path / "results/combined_delivery.csv",
        tmp_path / "results/regression_returners.csv",
    )
