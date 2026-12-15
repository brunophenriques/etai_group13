import copy
import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from src.regression_training_config import load_regression_config
from webapp.backend.inference import ClassificationService


def test_regression_profile_requires_cleaning(tmp_path, monkeypatch):
    import src.regression_training_config as profile
    original = load_regression_config()
    for change in ("missing", "wrong_task", "missing_rule", "wrong_rule"):
        config = copy.deepcopy(original)
        if change == "missing":
            del config["preprocessing"]["invalid_values"]
        elif change == "wrong_task":
            config["preprocessing"]["invalid_values"]["apply_to_tasks"] = ["classification"]
        elif change == "missing_rule":
            config["preprocessing"]["invalid_values"]["rules"].pop()
        else:
            config["preprocessing"]["invalid_values"]["rules"][0]["min_value"] = -1
        path = tmp_path / (change + ".yaml")
        path.write_text(yaml.safe_dump(config))
        monkeypatch.setattr(profile, "PROFILE", path)
        with pytest.raises(ValueError):
            profile.load_regression_config()


def test_unverified_classifier_rejected_before_joblib(tmp_path, monkeypatch):
    import joblib
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"untrusted bytes")
    loader = Mock()
    monkeypatch.setattr(joblib, "load", loader)
    service = ClassificationService(bad)
    service.initialize()
    assert not service.available
    loader.assert_not_called()


def test_candidate_entry_inspection():
    from src.train_regression_candidate import inspect
    config = load_regression_config()
    rows, evidence = inspect(config)
    assert evidence["raw_rows"] == 6469
    assert evidence["eligible_rows"] == 3425
    assert evidence["dataset_sha256"] == "93963c048b6be0da2b932714e938961c087db6aa6144903fbb3042bbdb37e5b5"

def test_missing_regression_does_not_block_classification_readiness(monkeypatch):
    from webapp import preflight
    original = Path.read_bytes
    def read(path):
        if path.name == "regression_candidate.joblib":
            raise FileNotFoundError("missing candidate")
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", read)
    result = preflight.check()
    assert result["ok"] and result["classification_ready"]
    assert not result["combined_ready"]
    assert any("Regression unavailable" in message for message in result["warnings"])
def test_frozen_profile_constructs_all_enabled_regression_estimators():
    from src.models import build_regression_models
    from src.regression_training_config import load_regression_config
    config = load_regression_config()
    models = build_regression_models(config)
    assert set(models) == {name for name, settings in config['modeling']['regression_models'].items() if settings.get('enabled')}
    assert models['lasso'].get_params()['alpha'] == config['modeling']['regression_models']['lasso']['parameters']['alpha']
