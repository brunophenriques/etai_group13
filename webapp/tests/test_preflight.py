"""Temporary manifest fixtures never load a model or change accepted artifacts."""

from copy import deepcopy
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import subprocess
from unittest.mock import Mock

import pytest
import yaml

from webapp import preflight


@pytest.fixture
def bundle(tmp_path):
    manifest = json.loads(preflight.MANIFEST.read_text(encoding="utf-8"))
    manifest["dependencies"] = {"unit-dependency": "1.0"}
    records = {item["id"]: item for item in [*manifest["datasets"], *manifest["artifacts"]]}
    for item in records.values():
        item["metadata"] = deepcopy(item.get("metadata", {}))
    for item in manifest["datasets"]:
        data = ((preflight.ROOT / "config.yaml").read_bytes() if item["id"] == "config"
                else b"id,value\r\n1,fixture\r\n")
        destination = tmp_path / item["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        item["sha256"] = sha256(data.replace(b"\r\n", b"\n")).hexdigest()
        item["size_bytes"] = len(data.replace(b"\r\n", b"\n"))
        if "raw_sha256" in item:
            item["raw_sha256"] = sha256(data).hexdigest()
    # These bytes are deliberately not a model: hash verification never unpickles.
    classifier = records["classifier"]
    data = b"UNTRUSTED SERIALIZATION FIXTURE - NEVER EXECUTE"
    (tmp_path / classifier["path"]).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / classifier["path"]).write_bytes(data)
    classifier["sha256"], classifier["size_bytes"] = sha256(data).hexdigest(), len(data)
    classifier["identity"] = "finalists/logistic_regression:sha256:" + classifier["sha256"]
    reference = records["shap_reference"]
    reference["metadata"].update({"model_sha256": classifier["sha256"],
        "global.model_id": classifier["identity"], "source_train_sha256": records["train"]["raw_sha256"],
        "global.versions": {"python": manifest["python"], "unit-dependency": "1.0"}})
    study = records["study_manifest"]
    study["metadata"].update(model_sha256=classifier["sha256"], model_id=classifier["identity"],
                             source_sha256=records["train"]["raw_sha256"])
    for item in manifest["artifacts"][1:]:
        payload = {}
        for dotted, value in item["metadata"].items():
            parent = payload
            parts = dotted.split(".")
            for key in parts[:-1]:
                parent = parent.setdefault(key, {})
            parent[parts[-1]] = value
        data = json.dumps(payload).encode()
        destination = tmp_path / item["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        item["sha256"], item["size_bytes"] = sha256(data).hexdigest(), len(data)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path, path, manifest, records


def run(bundle, **kwargs):
    root, path, manifest, _ = bundle
    return preflight.check(root, path, version_getter=lambda name: "1.0",
                           python_version=manifest["python"], **kwargs)


def test_complete_bundle_and_cli_are_read_only(bundle, monkeypatch, capsys):
    root, path, _, _ = bundle
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    import builtins
    original_import = builtins.__import__
    def deny_ml(name, *args, **kwargs):
        assert name.split(".")[0] not in {"joblib", "src", "sklearn", "shap"}, "Preflight must not import ML"
        return original_import(name, *args, **kwargs)
    with monkeypatch.context() as guard:
        guard.setattr(builtins, "__import__", deny_ml)
        for method in ("write_bytes", "write_text", "mkdir", "unlink", "rename", "replace"):
            guard.setattr(Path, method, lambda *a, **k: pytest.fail("Preflight attempted a mutation"))
        result = run(bundle)
    assert result["ok"]
    assert f'kaggle_classifier: verified {bundle[3]["kaggle_classifier"]["path"]}' in result["checks"]
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    monkeypatch.setattr(preflight, "check", lambda: result)
    assert preflight.main(["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    result["ok"] = False
    assert preflight.main([]) == 1
    assert "FAIL" in capsys.readouterr().out


@pytest.mark.parametrize("identifier", ["classifier", "shap_reference", "train", "catalogue"])
def test_required_missing(bundle, identifier):
    root, _, _, records = bundle
    (root / records[identifier]["path"]).unlink()
    result = run(bundle)
    assert not result["ok"]
    assert any(identifier + ": missing" in message for message in result["errors"])


@pytest.mark.parametrize("missing", [("study_manifest",), ("study_summary",), ("study_manifest", "study_summary")])
def test_optional_absent_warns_without_blocking_runtime(bundle, missing):
    root, _, _, records = bundle
    for identifier in missing:
        (root / records[identifier]["path"]).unlink()
    result = run(bundle)
    assert result["ok"] and len(result["warnings"]) >= len(missing)


@pytest.mark.parametrize("identifier", ["classifier", "shap_reference", "study_summary", "train"])
def test_wrong_hash_and_corruption_fail_without_loading(bundle, identifier):
    root, _, _, records = bundle
    (root / records[identifier]["path"]).write_bytes(b"corrupt or malicious replacement")
    result = run(bundle)
    assert not result["ok"] and any("hash/size mismatch" in x for x in result["errors"])


@pytest.mark.parametrize("problem", ["version", "missing", "python"])
def test_dependency_mismatch(bundle, problem):
    root, path, manifest, _ = bundle
    def version(name):
        if problem == "missing":
            raise metadata.PackageNotFoundError(name)
        return "wrong" if problem == "version" else "1.0"
    result = preflight.check(root, path, version_getter=version,
        python_version="0.0.0" if problem == "python" else manifest["python"])
    assert not result["ok"]
    assert any("Python:" in x if problem == "python" else "Dependency unit-dependency:" in x for x in result["errors"])


def test_lf_dataset_hashing_and_strict_accepted_train_bytes(bundle):
    root, _, _, records = bundle
    path = root / records["catalogue"]["path"]
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    assert run(bundle)["ok"]
    train = root / records["train"]["path"]
    train.write_bytes(train.read_bytes().replace(b"\r\n", b"\n"))
    assert any("raw source hash mismatch" in x for x in run(bundle)["errors"])
    train.write_bytes(train.read_bytes().replace(b"\n", b"\r\n"))
    assert run(bundle)["ok"]
    train.write_bytes(train.read_bytes().replace(b"fixture", b"changed"))
    assert not run(bundle)["ok"]


def test_editable_operational_settings_do_not_change_fitted_artifact(bundle):
    root, _, _, records = bundle
    path = root / records["config"]["path"]
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["regression"]["delivery"]["parameters"]["alpha"] = 101
    config["regression"]["delivery"]["alpha_grid"] = [2, 101]
    config["regression"]["delivery"]["combined_file"] = "results/alternate.csv"
    config["paths"]["results"] = "alternative-results/"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    result = run(bundle)
    assert result["ok"] and result["classification_ready"]
    assert any("do not change an already fitted model" in item for item in result["warnings"])
    assert any("classifier: verified" in item for item in result["checks"])
    assert any("shap_reference: verified" in item for item in result["checks"])


def test_fitted_app_unchanged_when_regression_settings_change(monkeypatch):
    from fastapi.testclient import TestClient
    from src import data_loader
    from webapp.backend.main import create_app
    baseline_path = Path("phase9b_baseline.json")
    if not baseline_path.is_file():
        pytest.skip("Private local baseline evidence is not provisioned")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    config = data_loader.load_config()
    config["regression"]["delivery"]["parameters"]["alpha"] = 101
    config["regression"]["delivery"]["alpha_grid"] = [2, 101]
    monkeypatch.setattr(data_loader, "load_config", lambda: config)
    with TestClient(create_app()) as client:
        for name in ("new", "returning"):
            request = baseline[name]["request"]
            assert client.post("/api/predict", json=request).json() == baseline[name]["prediction"]
            assert client.post("/api/explain/classification", json=request).json() == baseline[name]["shap"]
        assert client.app.state.regressor.pipeline.model.alpha == 100


def test_tampered_regression_model_is_not_deserialized(tmp_path, monkeypatch):
    import joblib
    from webapp.backend.regression import MANIFEST, RegressionService
    artifact = tmp_path / "tampered.joblib"
    artifact.write_bytes(b"not a trusted model")
    loader = Mock()
    monkeypatch.setattr(joblib, "load", loader)
    service = RegressionService(artifact, MANIFEST)
    service.initialize()
    assert not service.available
    loader.assert_not_called()


@pytest.mark.parametrize("change", ["threshold", "features", "horizon", "inner_override", "alpha", "grid", "cleaning", "years", "yaml"])
def test_incompatible_operational_configuration_fails_closed(bundle, change):
    root, _, _, records = bundle
    path = root / records["config"]["path"]
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if change == "threshold":
        config["classification_delivery"]["finalists"]["models"]["logistic_regression"]["threshold"] = .7
    elif change == "features":
        config["classification_delivery"]["finalists"]["features"].pop()
    elif change == "horizon":
        config["validation"]["target_horizon_days"] = 30
    elif change == "inner_override":
        config["regression"]["overrides"]["hyperparameter_tuning"] = {"nested_cv": {"inner": {"target_horizon_days": 30}}}
    elif change == "alpha":
        config["regression"]["delivery"]["parameters"]["alpha"] = -1
    elif change == "grid":
        config["regression"]["delivery"]["alpha_grid"] = []
    elif change == "cleaning":
        config["regression"]["overrides"]["preprocessing"]["invalid_values"]["rules"][0]["unknown"] = 1
    elif change == "years":
        config["regression"]["overrides"]["regression_tuning"]["outer_cv_years"] = [2023, 2021]
    path.write_text("{broken" if change == "yaml" else yaml.safe_dump(config), encoding="utf-8")
    result = run(bundle)
    assert not result["ok"]
    if change in {"alpha", "grid", "inner_override", "cleaning", "years"}:
        assert result["classification_ready"]
        assert any(message.startswith("operational configuration:") for message in result["errors"])
    else:
        assert not result["classification_ready"]
        assert any(message.startswith("config:") for message in result["errors"])


@pytest.mark.parametrize("relative", ["../escape", "/absolute", "C:/absolute", "a\\b", "a/../b", "a//b", "./a"])
def test_unsafe_paths_rejected(bundle, relative):
    root, path, manifest, _ = bundle
    manifest["artifacts"][0]["path"] = relative
    path.write_text(json.dumps(manifest))
    assert not run(bundle)["ok"]
    assert preflight.resolve_path(root, "Project_data/train.csv") == root / "Project_data/train.csv"


@pytest.mark.parametrize("problem", ["json", "format", "hash", "identity", "duplicate", "cycle", "unknown", "versions"])
def test_invalid_manifest_is_actionable(bundle, problem):
    _, path, manifest, records = bundle
    if problem == "json":
        path.write_text("{broken")
    else:
        if problem == "format": manifest["format_version"] = 2
        if problem == "hash": records["classifier"]["sha256"] = "bad"
        if problem == "identity": records["classifier"]["identity"] = "different"
        if problem == "duplicate": records["classifier"]["id"] = "train"
        if problem == "cycle": records["train"]["depends_on"] = ["classifier"]
        if problem == "unknown": records["train"]["depends_on"] = ["unknown"]
        if problem == "versions": records["shap_reference"]["metadata"]["global.versions"]["python"] = "0.0.0"
        path.write_text(json.dumps(manifest))
    result = run(bundle)
    assert not result["ok"] and result["errors"][0].startswith("Manifest invalid:")


def test_trusted_json_still_requires_metadata_consistency(bundle):
    root, path, manifest, records = bundle
    item = records["shap_reference"]
    destination = root / item["path"]
    payload = json.loads(destination.read_text())
    payload["global"]["model_id"] = "wrong-model"
    data = json.dumps(payload).encode()
    destination.write_bytes(data)
    item["sha256"], item["size_bytes"] = sha256(data).hexdigest(), len(data)
    path.write_text(json.dumps(manifest))
    assert any("inconsistent metadata" in x for x in run(bundle)["errors"])


@pytest.mark.parametrize("autocrlf,eol", [("false", "lf"), ("input", "lf"), ("true", "crlf")])
def test_targeted_git_attribute_in_isolated_repository(tmp_path, autocrlf, eol):
    """Git semantics tested on this OS; this is not a macOS runtime claim."""
    rule = (preflight.ROOT / ".gitattributes").read_text()
    assert "Project_data/train.csv text eol=crlf" in rule
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], stderr=subprocess.STDOUT)
    git("init", "-q")
    (tmp_path / ".gitattributes").write_text(rule)
    (tmp_path / "Project_data").mkdir()
    path = tmp_path / "Project_data/train.csv"
    blob = b"id,value\n1,example\n"
    path.write_bytes(blob)
    git("-c", "core.autocrlf=false", "add", ".gitattributes", "Project_data/train.csv")
    assert git("show", ":Project_data/train.csv") == blob
    path.unlink()
    git("-c", f"core.autocrlf={autocrlf}", "-c", f"core.eol={eol}", "checkout-index", "--", "Project_data/train.csv")
    assert path.read_bytes() == blob.replace(b"\n", b"\r\n")
