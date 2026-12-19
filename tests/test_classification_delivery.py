"""CLI output safety; all writes use temporary destinations, never accepted outputs."""

from copy import deepcopy
import errno
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
from threading import Barrier
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest

from src import classification_delivery as delivery
from src.data_loader import load_config


@pytest.fixture
def config(tmp_path, monkeypatch):
    cfg = delivery.delivery_config(load_config(), "logistic_regression", profile="finalists")
    cfg["paths"].update(train="train.csv", test="test.csv", models="models", results="results")
    cfg["classification_delivery"]["sample_submission"] = "sample.csv"
    monkeypatch.setattr(delivery, "PROJECT_ROOT", tmp_path)
    pd.DataFrame({"purchase_date": ["2020-01-01", "2020-02-01", "2025-05-24"],
                  "repeat_purchase_90d": [0, 1, 1]}).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"ID": ["003", "001", "002"], "purchase_date": ["2025-06-02"] * 3}).to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"ID": ["002", "003", "001"], "repeat_purchase_90d": [0, 0, 0]}).to_csv(tmp_path / "sample.csv", index=False)
    return cfg


@pytest.mark.parametrize("explicit", [False, True])
def test_training_refuses_existing_destination_before_work(config, tmp_path, monkeypatch, explicit):
    path = tmp_path / "existing.joblib" if explicit else delivery.model_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"protected existing model")
    reader = Mock(side_effect=AssertionError("Must refuse before loading training data"))
    fitter = Mock(side_effect=AssertionError("Must refuse before fitting"))
    monkeypatch.setattr(delivery.pd, "read_csv", reader)
    monkeypatch.setattr(delivery, "TaskPipeline", fitter)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        delivery.train_classifier(config, output=path if explicit else None)
    assert path.read_bytes() == b"protected existing model"
    reader.assert_not_called(); fitter.assert_not_called()


@pytest.mark.parametrize("explicit", [False, True])
def test_prediction_refuses_existing_destination_before_loading(config, tmp_path, monkeypatch, explicit):
    path = tmp_path / "existing.csv" if explicit else tmp_path / "results" / config["classification_delivery"]["submission_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"protected historical CSV")
    loader = Mock(side_effect=AssertionError("Must refuse before model loading/inference"))
    monkeypatch.setattr(delivery.joblib, "load", loader)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        delivery.write_submission(config, output=path if explicit else None)
    assert path.read_bytes() == b"protected historical CSV"
    loader.assert_not_called()


@pytest.mark.parametrize("explicit", [False, True])
def test_training_destination_preserves_cohort_parameters_and_config(config, tmp_path, monkeypatch, explicit):
    before = deepcopy(config)
    before_files = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.chdir(tmp_path)
    pipeline = Mock()
    factory = Mock(return_value=pipeline)
    monkeypatch.setattr(delivery, "TaskPipeline", factory)
    monkeypatch.setattr(delivery, "prepare_rows", lambda frame, cfg: frame.assign(purchase_date=pd.to_datetime(frame.purchase_date)))
    monkeypatch.setattr(delivery.joblib, "dump", lambda obj, path: Path(path).write_bytes(b"UNIT DOUBLE ONLY"))
    output = Path("new model.joblib") if explicit else delivery.model_path(config)
    assert delivery.train_classifier(config, output=output if explicit else None) == output
    assert output.read_bytes() == b"UNIT DOUBLE ONLY"
    factory.assert_called_once_with(config, "classification", "logistic_regression")
    args, kwargs = pipeline.fit.call_args
    assert args[0].index.tolist() == [0, 1]
    assert kwargs == {"model_parameters": config["classification_delivery"]["parameters"]}
    assert config == before
    assert {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()} == before_files | {output.absolute().relative_to(tmp_path)}


@pytest.mark.parametrize("explicit", [False, True])
def test_submission_paths_threshold_schema_and_order(config, tmp_path, monkeypatch, explicit):
    before = deepcopy(config)
    pipeline = Mock(config=deepcopy(config))
    # Saved threshold must win even when the caller's threshold differs.
    config["modeling"]["evaluation"]["classification_threshold"] = .99
    pipeline.predict.return_value = np.array([.425, .424999, .8])
    loader = Mock(return_value=pipeline)
    monkeypatch.setattr(delivery.joblib, "load", loader)
    monkeypatch.chdir(tmp_path)
    artifact = Path("trusted alternate.joblib") if explicit else delivery.model_path(config)
    output = Path("new submission.csv") if explicit else tmp_path / "results" / config["classification_delivery"]["submission_file"]
    assert delivery.write_submission(config, artifact=artifact if explicit else None,
                                     output=output if explicit else None) == output
    loader.assert_called_once_with(artifact)
    frame = pipeline.predict.call_args.args[0]
    assert frame.ID.tolist() == ["002", "003", "001"]
    result = pd.read_csv(output, dtype={"ID": "string"})
    assert result.columns.tolist() == ["ID", "repeat_purchase_90d"]
    assert result.ID.tolist() == ["002", "003", "001"]
    assert result.repeat_purchase_90d.tolist() == [1, 0, 1]
    pipeline.fit.assert_not_called()
    assert pipeline.config == before


def test_atomic_visibility_and_temporary_cleanup(tmp_path):
    output = tmp_path / "new.csv"
    def writer(temporary):
        assert temporary.parent == output.parent
        assert not output.exists()
        temporary.write_bytes(b"first")
        assert not output.exists()
        with temporary.open("ab") as stream: stream.write(b" second")
    delivery.write_atomic(output, writer)
    assert output.read_bytes() == b"first second"
    assert list(tmp_path.iterdir()) == [output]
    forbidden = Mock()
    with pytest.raises(FileExistsError): delivery.write_atomic(output, forbidden)
    forbidden.assert_not_called()


def test_failed_writer_and_unsupported_publication_clean_up(tmp_path, monkeypatch):
    output = tmp_path / "result"
    def failed(temporary):
        temporary.write_bytes(b"partial")
        raise ValueError("writer failed")
    with pytest.raises(ValueError, match="writer failed"):
        delivery.write_atomic(output, failed)
    assert not list(tmp_path.iterdir())
    def unsupported(*args): raise OSError(errno.ENOTSUP, "exclusive publication unavailable")
    operation = "rename" if delivery.os.name == "nt" else "link"
    monkeypatch.setattr(delivery.os, operation, unsupported)
    with pytest.raises(OSError, match="no overwrite fallback"):
        delivery.write_atomic(output, lambda p: p.write_bytes(b"complete"))
    assert not list(tmp_path.iterdir())


def test_competing_destination_is_never_replaced(tmp_path):
    output = tmp_path / "result"
    def racing_writer(temporary):
        temporary.write_bytes(b"our output")
        output.write_bytes(b"other writer")
    with pytest.raises(FileExistsError, match="appeared before publication"):
        delivery.write_atomic(output, racing_writer)
    assert output.read_bytes() == b"other writer"
    assert list(tmp_path.iterdir()) == [output]


def test_two_concurrent_complete_writers_publish_exactly_once(tmp_path):
    output = tmp_path / "result"
    barrier = Barrier(2)
    def publish(data):
        def writer(path):
            path.write_bytes(data)
            barrier.wait(timeout=10)
        try:
            delivery.write_atomic(output, writer)
            return True
        except FileExistsError:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, [b"complete A", b"complete B"]))
    assert sorted(results) == [False, True]
    assert output.read_bytes() in (b"complete A", b"complete B")
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("command,extra", [("train", []), ("train", ["--output", "new model"]),
    ("predict", []), ("predict", ["--artifact", "saved model", "--output", "new.csv"])])
@pytest.mark.parametrize("finalists", [False, True])
def test_parser_dispatch_defaults_and_explicit_paths(monkeypatch, command, extra, finalists):
    cfg = load_config()
    monkeypatch.setattr(delivery, "load_config", lambda: cfg)
    train, predict = Mock(), Mock()
    monkeypatch.setattr(delivery, "train_classifier", train)
    monkeypatch.setattr(delivery, "write_submission", predict)
    profile = ["--profile", "finalists", "--model", "logistic_regression"] if finalists else []
    monkeypatch.setattr(sys, "argv", ["delivery", command, *extra, *profile])
    delivery.main()
    expected = delivery.delivery_config(cfg, "logistic_regression", profile="finalists") if finalists else cfg
    if command == "train":
        train.assert_called_once_with(expected, output=Path("new model") if extra else None)
        predict.assert_not_called()
    else:
        predict.assert_called_once_with(expected, artifact=Path("saved model") if extra else None,
                                        output=Path("new.csv") if extra else None)
        train.assert_not_called()


def test_cli_errors_are_actionable(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["delivery", "train", "--artifact", "existing"])
    with pytest.raises(SystemExit) as error: delivery.main()
    assert error.value.code == 2 and "only valid for predict" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["delivery", "predict"])
    monkeypatch.setattr(delivery, "write_submission", Mock(side_effect=FileExistsError("Output exists; choose a new --output")))
    with pytest.raises(SystemExit) as error: delivery.main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "choose a new --output" in message and "Traceback" not in message


def test_real_saved_pipeline_batch_equivalence_and_historical_protection(tmp_path, monkeypatch):
    """Only accepted trusted bytes are loaded; CSV writes stay in pytest's directory."""
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "webapp/artifact_manifest.json").read_text())
    item = next(x for x in manifest["artifacts"] if x["id"] == "classifier")
    artifact = root / item["path"]
    if not artifact.is_file():
        pytest.skip("Accepted model absent: real delivery acceptance is not established")
    payload = artifact.read_bytes()
    assert sha256(payload).hexdigest() == item["sha256"]
    pipeline = joblib.load(io.BytesIO(payload))
    cfg = delivery.delivery_config(load_config(), "logistic_regression", profile="finalists")
    test = pd.read_csv(root / cfg["paths"]["test"], dtype={"ID": "string"})
    sample = pd.read_csv(root / cfg["classification_delivery"]["sample_submission"], dtype={"ID": "string"})
    ordered = test.set_index("ID").loc[pd.Index(sample.ID)].reset_index()
    historical = root / cfg["paths"]["results"] / cfg["classification_delivery"]["submission_file"]
    original_csv = historical.read_bytes()
    digest = joblib.hash(pipeline)
    from src.pipeline_preprocessing import FittedTaskFeatures
    from src.fold_preprocessing import NumericFeaturePreprocessor
    from src.imputation import ImputationPreprocessor
    from sklearn.linear_model import LogisticRegression
    def forbidden(*args, **kwargs): raise AssertionError("Prediction must never fit")
    for cls in (delivery.TaskPipeline, FittedTaskFeatures, NumericFeaturePreprocessor, ImputationPreprocessor, LogisticRegression):
        for method in ("fit", "fit_transform"):
            if hasattr(cls, method): monkeypatch.setattr(cls, method, forbidden)
    direct = pipeline.predict(ordered)
    actual_predict = type(pipeline).predict
    captured = []
    def predict(self, frame):
        values = actual_predict(self, frame)
        captured.append(values.copy())
        return values
    monkeypatch.setattr(type(pipeline), "predict", predict)
    loader = Mock(return_value=pipeline)
    monkeypatch.setattr(delivery.joblib, "load", loader)
    output = tmp_path / "verification.csv"
    delivery.write_submission(cfg, artifact=artifact, output=output)
    loader.assert_called_once_with(artifact)
    np.testing.assert_array_equal(captured[0], direct)
    result = pd.read_csv(output, dtype={"ID": "string"})
    assert result.columns.tolist() == ["ID", "repeat_purchase_90d"]
    assert result.ID.tolist() == sample.ID.tolist()
    assert pipeline.config["modeling"]["evaluation"]["classification_threshold"] == .425
    np.testing.assert_array_equal(result.repeat_purchase_90d, direct >= .425)
    pd.testing.assert_frame_equal(result, pd.read_csv(historical, dtype={"ID": "string"}))
    assert joblib.hash(pipeline) == digest
    assert historical.read_bytes() == original_csv and artifact.read_bytes() == payload
    with pytest.raises(FileExistsError): delivery.write_submission(cfg, artifact=artifact)
    assert historical.read_bytes() == original_csv
    # Exercise the actual parser and process too, with an explicit temporary CSV.
    cli_output = tmp_path / "cli verification.csv"
    command = [sys.executable, "-B", "-m", "src.classification_delivery", "predict",
               "--profile", "finalists", "--model", "logistic_regression",
               "--artifact", str(artifact), "--output", str(cli_output)]
    completed = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    pd.testing.assert_frame_equal(pd.read_csv(cli_output, dtype={"ID": "string"}), result)
    cli_bytes = cli_output.read_bytes()
    rejected = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=60)
    assert rejected.returncode == 2 and "Refusing to overwrite" in rejected.stderr
    assert "Traceback" not in rejected.stderr and cli_output.read_bytes() == cli_bytes
    assert historical.read_bytes() == original_csv and artifact.read_bytes() == payload
