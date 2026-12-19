import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from webapp.backend.combined import combined_prediction
from webapp.backend.regression import RegressionService, MODEL, MANIFEST
from webapp.backend.main import create_app
from webapp.combined_delivery import write_combined
from webapp.tests.test_inference import first_purchase, returning


def test_gate_boundary_and_unavailable():
    classifier = Mock()
    classifier.predict.return_value = (Mock(decision=False, model_dump=lambda **kw: {"decision": False}), [])
    regression = Mock(available=True)
    assert combined_prediction(classifier, regression, object())["regression"]["status"] == "not_applicable"
    regression.predict.assert_not_called()
    classifier.predict.return_value = (Mock(decision=True, model_dump=lambda **kw: {"decision": True}), [])
    classifier.raw_frame.return_value = (pd.DataFrame({"x": [1]}), [])
    regression.predict.return_value = np.array([45.])
    assert combined_prediction(classifier, regression, object())["regression"]["conditional_spend_90d"] == 45.
    regression.available = False
    assert combined_prediction(classifier, regression, object())["regression"]["status"] == "unavailable"


def test_artifact_and_manifest_failure(tmp_path):
    missing = RegressionService(tmp_path / "missing")
    missing.initialize()
    assert not missing.available
    data = json.loads(MANIFEST.read_text())
    data["artifact"]["sha256"] = "0"*64
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(data))
    service = RegressionService(MODEL, bad)
    service.initialize()
    assert not service.available


def test_real_api_and_classification_unchanged():
    path = Path("phase9b_baseline.json")
    if not path.is_file():
        pytest.skip("Historical Phase 9B prediction record is not provisioned")
    baseline = json.loads(path.read_text())
    with TestClient(create_app()) as client:
        for name in ("new", "returning"):
            request = baseline[name]["request"]
            old = client.post("/api/predict", json=request)
            assert old.json() == baseline[name]["prediction"]
            result = client.post("/api/predict/combined", json=request)
            assert result.status_code == 200
            assert result.json()["classification"] == old.json()["classification"]
            regression = result.json()["regression"]
            if result.json()["classification"]["decision"]:
                assert regression["status"] == "available" and regression["conditional_spend_90d"] >= 0
            else:
                assert regression["status"] == "not_applicable" and regression["conditional_spend_90d"] is None
        bad = baseline["new"]["request"].copy()
        bad["available_at_purchase"] = False
        assert client.post("/api/predict/combined", json=bad).status_code == 422


def test_real_csv_contract_and_no_clobber(tmp_path):
    output = tmp_path / "combined.csv"
    result = write_combined(output)
    sample = pd.read_csv("Project_data/sample_submission.csv", dtype={"ID": "string"})
    assert result.ID.equals(sample.ID)
    assert list(result) == ["ID", "repeat_purchase_90d", "spend_next_90d"]
    assert result.loc[result.repeat_purchase_90d.eq(0), "spend_next_90d"].isna().all()
    assert np.isfinite(result.loc[result.repeat_purchase_90d.eq(1), "spend_next_90d"]).all()
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        write_combined(output)
    assert output.read_bytes() == before

def test_threshold_and_response_validation():
    from pydantic import ValidationError
    from webapp.backend.schemas import ClassificationPrediction, CombinedPredictionResponse
    positive = ClassificationPrediction(status="available", probability=.425, decision=True, threshold=.425, model_id="test")
    negative = ClassificationPrediction(status="available", probability=.424999, decision=False, threshold=.425, model_id="test")
    payload = {"status": "not_applicable", "conditional_spend_90d": None, "model_id": None, "currency": "EUR"}
    CombinedPredictionResponse(classification=negative, regression=payload)
    with pytest.raises(ValidationError):
        CombinedPredictionResponse(classification=positive, regression=payload)


def test_combined_missing_regressor_keeps_classification(tmp_path, first_purchase, returning):
    with TestClient(create_app(regression_path=tmp_path / "missing")) as client:
        for purchase in (first_purchase, returning):
            request = purchase.model_dump(mode="json")
            response = client.post("/api/predict/combined", json=request)
            assert response.status_code == 200
            assert response.json()["classification"] == client.post("/api/predict", json=request).json()["classification"]
            if response.json()["classification"]["decision"]:
                assert response.json()["regression"]["status"] == "unavailable"
                assert response.json()["regression"]["conditional_spend_90d"] is None
