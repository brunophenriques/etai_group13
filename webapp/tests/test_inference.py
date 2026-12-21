"""Unit doubles are explicitly not final models. Real-artifact tests skip if absent.

No test trains or saves a model. Compatibility doubles contain manually declared
state only to exercise rejection paths; they establish no numerical model results.
"""

from copy import deepcopy
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from src.classification_delivery import delivery_config
from src.data_loader import load_config
from src.fold_preprocessing import NumericFeaturePreprocessor
from src.imputation import ImputationPreprocessor, TaskPipeline
from src.pipeline_preprocessing import FittedTaskFeatures
from webapp.backend.inference import (
    DEFAULT_ARTIFACT, HISTORY_COLUMNS, PURCHASE_COLUMNS, ClassificationService,
    InferenceFailed, InputError, validate_purchase_context,
)
from webapp.backend.main import create_app
from webapp.backend.schemas import ClassificationPrediction, PredictionRequest


@pytest.fixture
def first_purchase():
    return PredictionRequest.model_validate({
        "available_at_purchase": True, "customer": {"kind": "new"},
        "purchase": {"purchase_date": "2025-06-02", "amount_paid": 1250, "line_count": 8},
        "history": {"source": "none"},
    })


@pytest.fixture
def returning(first_purchase):
    # Declared synthetic test input; never reconstructed from a real customer's ID.
    data = first_purchase.model_dump(mode="json")
    data["customer"] = {"kind": "returning", "customer_id": "123"}
    data["history"] = {"source": "manual_snapshot", "as_of": "2025-06-02",
        "prior_count": 10, "prior_total": 5000, "tenure_days": 400,
        "recency_days": 10, "prior_mean": 500, "prior_std": 100, "prior_min": 200,
        "prior_max": 900, "prior_mean_gap": 30, "prior_std_gap": 5,
        "count_30d": 1, "spend_30d": 100, "count_90d": 2, "spend_90d": 200,
        "count_180d": 3, "spend_180d": 300, "count_365d": 4, "spend_365d": 400}
    return PredictionRequest.model_validate(data)


@pytest.fixture
def pipeline_double():
    """Schema-only double. No fit or actual model prediction is called by unit tests."""
    cfg = delivery_config(load_config(), "logistic_regression", profile="finalists")
    pipeline = TaskPipeline(cfg, "classification", "logistic_regression")
    features = FittedTaskFeatures(cfg, "classification")
    features.numeric = NumericFeaturePreprocessor(cfg, "classification")
    features.numeric.features_ = cfg["preprocessing"]["feature_engineering"]["features"]
    features.numeric.medians_ = pd.Series(0., index=features.numeric.features_)
    pp = ImputationPreprocessor(cfg)
    # Reverse the schema to ensure the adapter uses the artifact order, not a literal order.
    pp.feature_columns_ = list(reversed([*PURCHASE_COLUMNS.values(), *HISTORY_COLUMNS.values()]))
    pp.categorical_ = ["payment_type", "salesperson", "commercial_zone", "transport_method", "warehouse", "document_series"]
    pp.numeric_ = [x for x in pp.feature_columns_ if x not in pp.categorical_]
    pp.date_, pp.customer_ = "purchase_date", "customer_id"
    pp.history_ = pd.DataFrame({"customer_id": pd.Series([123], dtype="int64"),
                                "purchase_date": pd.to_datetime(["2024-01-01"])})
    pp.medians_ = pd.Series(0., index=pp.numeric_)
    features.numeric.preprocessor = pp
    features.transformer = ColumnTransformer([])
    features.transformer.transformers_ = []
    features.transformer.get_feature_names_out = Mock(return_value=np.array(["numeric__Total a Pagar"]))
    features.columns = pp.feature_columns_.copy()
    features.selected_features_ = ["numeric__Total a Pagar"]
    features.selection_ = pd.DataFrame()
    features.anomaly = None
    pipeline.features = features
    pipeline.selected_features_ = features.selected_features_
    pipeline.model = LogisticRegression(solver="liblinear", max_iter=5000,
        C=cfg["classification_delivery"]["parameters"]["C"], random_state=cfg["random_state"])
    pipeline.model.classes_ = np.array([0, 1])
    pipeline.model.coef_ = np.zeros((1, 1))
    pipeline.model.intercept_ = np.zeros(1)
    pipeline.model.n_features_in_ = 1
    pipeline.model.feature_names_in_ = np.array(features.selected_features_)
    pipeline.predict = Mock(return_value=np.array([0.425]))
    return pipeline


@pytest.fixture
def ready(tmp_path, monkeypatch, pipeline_double):
    import joblib
    path = tmp_path / "unit-double.joblib"
    path.write_bytes(DEFAULT_ARTIFACT.read_bytes())
    loader = Mock(return_value=pipeline_double)
    monkeypatch.setattr(joblib, "load", loader)
    service = ClassificationService(path)
    service.initialize()
    assert service.available, service.reason
    return service, loader


def test_missing_corrupt_and_dependency_failures(tmp_path, monkeypatch):
    import joblib
    absent = ClassificationService(tmp_path / "absent.joblib")
    absent.initialize()
    assert absent.reason_code == "ARTIFACT_MISSING"
    path = tmp_path / "empty.joblib"
    path.write_bytes(b"")
    broken = ClassificationService(path)
    broken.initialize()
    assert not broken.available and broken.reason_code == "ARTIFACT_INCOMPATIBLE"
    path.write_bytes(DEFAULT_ARTIFACT.read_bytes())
    monkeypatch.setattr(joblib, "load", Mock(side_effect=ImportError("private path")))
    missing_dep = ClassificationService(path)
    missing_dep.initialize()
    assert missing_dep.reason_code == "DEPENDENCIES_UNAVAILABLE"
    assert "private path" not in missing_dep.reason


@pytest.mark.parametrize("problem", ["task", "estimator", "threshold", "regularization", "schema",
    "selection", "history_cutoff", "seed", "class_order", "missing_features"])
def test_reject_incompatible_artifacts(pipeline_double, problem):
    p = pipeline_double
    if problem == "task": p.task = "regression"
    elif problem == "estimator": p.model = SimpleNamespace()
    elif problem == "threshold": p.config["modeling"]["evaluation"]["classification_threshold"] = .5
    elif problem == "regularization": p.model.C = 1.
    elif problem == "schema": p.features.numeric.preprocessor.feature_columns_.append("repeat_purchase_90d")
    elif problem == "selection": p.features.selected_features_ = []
    elif problem == "history_cutoff": p.features.numeric.preprocessor.history_["purchase_date"] = pd.to_datetime(["2025-05-01"])
    elif problem == "seed": p.model.random_state = 7
    elif problem == "class_order": p.model.classes_ = np.array([1, 0])
    else: del p.features
    with pytest.raises((ValueError, AttributeError)):
        ClassificationService._check_pipeline(p)


def test_load_once_and_no_artifact_writes(ready, first_purchase):
    service, loader = ready
    before = service.path.read_bytes()
    service.initialize()
    for _ in range(3): service.predict(first_purchase)
    assert loader.call_count == 1
    assert service.path.read_bytes() == before
    assert service.model_id.endswith(sha256(before).hexdigest())


def test_raw_schema_new_facts_and_missing_values(ready, first_purchase):
    service, _ = ready
    frame, notes = service.raw_frame(first_purchase)
    assert list(frame.columns) == service.pipeline.features.numeric.preprocessor.feature_columns_ + ["purchase_date", "customer_id"]
    assert frame["customer_id"].isna().all()
    assert frame.prior_purchase_count.iloc[0] == 0
    assert frame.customer_tenure_days.iloc[0] == 0
    assert frame.prior_mean_purchase_value.isna().all()
    assert frame["Total Bruto"].isna().all() and frame.payment_type.isna().all()
    for window in (30, 90, 180, 365):
        assert frame[f"purchase_count_{window}d"].iloc[0] == 0
        assert frame[f"spend_{window}d"].iloc[0] == 0
    assert not {"ID", "random_noise", "repeat_purchase_90d", "spend_next_90d", "available_at_purchase"} & set(frame)
    assert notes


def test_returning_mapping_and_no_id_lookup(ready, returning, monkeypatch):
    service, _ = ready
    monkeypatch.setattr(pd, "read_csv", Mock(side_effect=AssertionError("No request-time CSV lookup")))
    frame, _ = service.raw_frame(returning)
    assert frame.customer_id.dtype == np.dtype("int64")
    assert frame.customer_id.iloc[0] == 123 and frame.prior_purchase_count.iloc[0] == 10
    assert frame.spend_180d.iloc[0] == 300 and frame.days_since_previous_purchase.iloc[0] == 10
    assert frame["Total a Pagar"].iloc[0] == 1250 and frame["N_ Detalhes"].iloc[0] == 8


def test_complete_public_contract_maps_to_all_raw_fields(ready, returning):
    service, _ = ready
    returning.purchase.gross_amount = 1400.
    returning.purchase.net_amount = 1200.
    returning.purchase.tax_amount = 50.
    returning.purchase.shipping_amount = 0.
    returning.purchase.global_discount = 100.
    returning.purchase.line_discount = 100.
    returning.purchase.cost = 900.
    returning.purchase.invoice_count = 2
    for name in ("payment_type", "salesperson", "commercial_zone", "transport_method", "warehouse", "document_series"):
        setattr(returning.purchase, name, "SYNTHETIC " + name)
    frame, _ = service.raw_frame(returning)
    expected = {
        "Total a Pagar": 1250., "Total Bruto": 1400., "Total Liquido": 1200., "Total Imp_": 50.,
        "Total Portes": 0., "Total Desc_ Global": 100., "Total Desc_ Linha": 100., "Custo": 900.,
        "N_ Detalhes": 8., "invoice_count_current_purchase": 2.,
        "days_since_previous_purchase": 10., "customer_tenure_days": 400., "prior_purchase_count": 10.,
        "prior_total_spend": 5000., "prior_mean_purchase_value": 500., "prior_std_purchase_value": 100.,
        "prior_min_purchase_value": 200., "prior_max_purchase_value": 900.,
        "prior_mean_gap_days": 30., "prior_std_gap_days": 5.,
        "purchase_count_30d": 1., "spend_30d": 100., "purchase_count_90d": 2., "spend_90d": 200.,
        "purchase_count_180d": 3., "spend_180d": 300., "purchase_count_365d": 4., "spend_365d": 400.,
        "payment_type": "SYNTHETIC payment_type", "salesperson": "SYNTHETIC salesperson",
        "commercial_zone": "SYNTHETIC commercial_zone", "transport_method": "SYNTHETIC transport_method",
        "warehouse": "SYNTHETIC warehouse", "document_series": "SYNTHETIC document_series",
        "purchase_date": pd.Timestamp("2025-06-02"), "customer_id": 123,
    }
    assert frame.iloc[0].to_dict() == expected


@pytest.mark.parametrize("change,field", [
    ("missing_fact", "history.spend_90d"), ("stale", "history.as_of"),
    ("bad_id", "customer.customer_id"), ("zero_count", "history.prior_count"),
    ("unconfirmed", "available_at_purchase"), ("unknown_history", "history.source"),
])
def test_required_facts_are_not_imputed(returning, change, field):
    data = returning.model_dump(mode="json")
    if change == "missing_fact": data["history"]["spend_90d"] = None
    elif change == "stale": data["history"]["as_of"] = "2025-06-01"
    elif change == "bad_id": data["customer"]["customer_id"] = "EXAMPLE-ONLY"
    elif change == "zero_count":
        for key in ["prior_count", "count_30d", "count_90d", "count_180d", "count_365d"]: data["history"][key] = 0
    elif change == "unconfirmed": data["available_at_purchase"] = False
    else: data["history"] = {"source": "not_provided"}
    with pytest.raises(InputError) as error:
        validate_purchase_context(PredictionRequest.model_validate(data))
    assert field in error.value.fields


def test_purchase_before_saved_prediction_start(ready, first_purchase):
    service, _ = ready
    first_purchase.purchase.purchase_date = date(2024, 1, 1)
    with pytest.raises(InputError): service.predict(first_purchase)
    service.pipeline.predict.assert_not_called()


@pytest.mark.parametrize("probability,decision", [(.424999, False), (.425, True), (.425001, True)])
def test_saved_threshold_boundary_unit_double(ready, first_purchase, probability, decision):
    service, _ = ready
    service.pipeline.predict.return_value = np.array([probability])
    value, _ = service.predict(first_purchase)
    assert value.decision is decision and value.threshold == service.threshold


@pytest.mark.parametrize("values", [np.array([np.nan]), np.array([1.1]), np.array([]), np.array([[.4]])])
def test_invalid_predictions_never_escape(ready, first_purchase, values):
    service, _ = ready
    service.pipeline.predict.return_value = values
    with pytest.raises(InferenceFailed): service.predict(first_purchase)


def test_http_success_and_failure_with_explicit_double(ready, first_purchase, monkeypatch):
    service, _ = ready
    monkeypatch.setattr(ClassificationService, "initialize", lambda self: self.__dict__.update(service.__dict__))
    with TestClient(create_app(service.path)) as client:
        response = client.post("/api/predict", json=first_purchase.model_dump(mode="json"))
        assert response.status_code == 200
        value = response.json()
        assert value["classification"]["probability"] == .425
        assert value["classification"]["decision"] is True
        assert value["regression"]["conditional_spend_90d"] is None
        assert value["combined_interpretation"] is None
        assert client.get("/api/capabilities").json()["classification"]["status"] == "available"
        service.pipeline.predict.side_effect = RuntimeError("private/internal/model/path")
        failed = client.post("/api/predict", json=first_purchase.model_dump(mode="json"))
        assert failed.status_code == 500 and failed.json()["error"]["code"] == "INFERENCE_FAILED"
        assert "private/internal" not in failed.text


def test_prediction_never_fits_and_request_is_not_mutated(ready, returning, monkeypatch):
    service, _ = ready
    before = returning.model_dump()
    pp = service.pipeline.features.numeric.preprocessor
    history = pp.history_.copy(deep=True)
    medians = pp.medians_.copy(deep=True)
    forbidden = Mock(side_effect=AssertionError("Prediction cannot fit"))
    for cls in (TaskPipeline, FittedTaskFeatures, NumericFeaturePreprocessor, ImputationPreprocessor, LogisticRegression):
        if hasattr(cls, "fit"): monkeypatch.setattr(cls, "fit", forbidden)
        if hasattr(cls, "fit_transform"): monkeypatch.setattr(cls, "fit_transform", forbidden)
    service.predict(returning)
    assert returning.model_dump() == before
    pd.testing.assert_frame_equal(history, pp.history_)
    pd.testing.assert_series_equal(medians, pp.medians_)
    forbidden.assert_not_called()


def test_output_contract_forbids_fake_ready_or_inconsistent_decision():
    with pytest.raises(ValueError): ClassificationPrediction(status="available")
    with pytest.raises(ValueError):
        ClassificationPrediction(status="available", probability=.4, decision=True, threshold=.5, model_id="unit")


def test_frontend_renderer_uses_returned_values_and_rejects_bad_contracts():
    """Node unit test with a tiny DOM double, not a visual/browser verification."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed for the isolated presentation unit test")
    source = (Path(__file__).resolve().parents[1] / "frontend/app.js").read_text(encoding="utf-8")
    functions = []
    for name in ("resetResult", "renderPrediction"):
        match = re.search(r"function " + name + r"\([^)]*\) \{.*?^\}", source, re.S | re.M)
        assert match
        functions.append(match.group())
    script = r'''
const vm = require('node:vm');
const assert = require('node:assert/strict');
const elements = {};
function element() { return {textContent:'', children:[],
  replaceChildren(...items) {this.children=items;}, append(item) {this.children.push(item);} }; }
const context = {document: {querySelector(id) { return elements[id] ||= element(); }, createElement: element},
  setResult() {}, renderProbabilityGauge() {}, revealValue() {}};
vm.createContext(context);
'''
    script += "\n".join(functions)
    script += r'''
const payload = {classification:{status:'available', probability:.61, threshold:.6,
  decision:true, model_id:'unit-double-only'}, regression:{status:'unavailable',conditional_spend_90d:null}, diagnostics:['Test-only diagnostic']};
context.renderPrediction(payload);
assert.equal(elements['#probability-value'].textContent, '61%');
assert.equal(elements['#threshold-note'].textContent, 'Return expected at 60% or higher');
payload.classification.threshold=.7;
payload.classification.decision=false;
payload.regression.status='not_applicable';
context.renderPrediction(payload);
assert.equal(elements['#decision-value'].textContent, 'No repeat purchase predicted');
payload.classification.decision=true;
assert.throws(() => context.renderPrediction(payload));
context.resetResult();
assert.equal(elements['#probability-value'].textContent.charCodeAt(0), 0x2014);
assert.equal(elements['#prediction-diagnostics'].children.length, 0);
'''
    # Define the production functions inside the VM context, not Node's module scope.
    script = script.replace("\n".join(functions), "vm.runInContext(" + json.dumps("\n".join(functions)) + ", context);")
    completed = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=20)
    assert completed.returncode == 0, completed.stderr


@pytest.fixture(scope="module")
def real_service():
    path = Path(os.environ.get("ETAI_CLASSIFIER_PATH", DEFAULT_ARTIFACT))
    if not path.is_file():
        pytest.skip("FINAL ARTIFACT ABSENT: real Classification equivalence is blocked; no model is trained by tests.")
    service = ClassificationService(path)
    service.initialize()
    assert service.available, service.reason_code
    return service


@pytest.mark.parametrize("kind", ["new", "returning"])
@pytest.mark.parametrize("category", [None, "SYNTHETIC UNSEEN CATEGORY FOR INTEGRATION TEST"])
def test_actual_artifact_direct_api_and_request_independence(real_service, first_purchase, returning, kind, category, monkeypatch):
    """Actual saved model, declared test purchases; no mocks, training or artifact writes."""
    import joblib
    service = real_service
    request = first_purchase if kind == "new" else returning
    request.purchase.payment_type = category
    request.purchase.transport_method = category
    frame, _ = service.raw_frame(request)
    digest = joblib.hash(service.pipeline)
    artifact_bytes = sha256(service.path.read_bytes()).hexdigest()
    direct = service.pipeline.predict(frame)[0]
    np.testing.assert_allclose(service.pipeline.predict(frame[frame.columns[::-1]]), [direct], rtol=0, atol=1e-12)
    # Deny all fit entry points while comparing actual fitted transforms/predictions.
    def forbidden(*args, **kwargs): raise AssertionError("No fit during saved inference")
    for cls in (TaskPipeline, FittedTaskFeatures, NumericFeaturePreprocessor, ImputationPreprocessor, LogisticRegression):
        for method in ("fit", "fit_transform"):
            if hasattr(cls, method): monkeypatch.setattr(cls, method, forbidden)
    with TestClient(create_app(service.path)) as client:
        response = client.post("/api/predict", json=request.model_dump(mode="json"))
        assert response.status_code == 200, response.text
        result = response.json()["classification"]
        assert result["probability"] == pytest.approx(direct, abs=1e-12, rel=0)
        assert result["decision"] == bool(direct >= service.threshold)
        assert result["threshold"] == service.threshold
        # A different request must not donate information to this one.
        other = returning if kind == "new" else first_purchase
        other_response = client.post("/api/predict", json=other.model_dump(mode="json"))
        assert other_response.status_code == 200, other_response.text
        again = client.post("/api/predict", json=request.model_dump(mode="json"))
        assert again.json()["classification"] == result
    double_frame = pd.concat([frame, frame], ignore_index=True)
    np.testing.assert_allclose(service.pipeline.predict(double_frame), [direct, direct], rtol=0, atol=1e-12)
    # Keep the saved customer-ID dtype: mixed new/returning raw batching is not
    # supported by the existing history join (the HTTP service predicts one row).
    neighbour = request.model_copy(deep=True)
    neighbour.purchase.amount_paid = 900
    other_frame, _ = service.raw_frame(neighbour)
    other_direct = service.pipeline.predict(other_frame)[0]
    mixed = pd.concat([frame, other_frame], ignore_index=True)
    np.testing.assert_allclose(service.pipeline.predict(mixed), [direct, other_direct], rtol=0, atol=1e-12)
    np.testing.assert_allclose(service.pipeline.predict(mixed.iloc[::-1]), [other_direct, direct], rtol=0, atol=1e-12)
    assert joblib.hash(service.pipeline) == digest
    assert sha256(service.path.read_bytes()).hexdigest() == artifact_bytes


def test_actual_artifact_mixed_customer_raw_batch_limitation(real_service, first_purchase, returning):
    """Record the existing dtype rejection, not support for a new batch API."""
    import joblib
    digest = joblib.hash(real_service.pipeline)
    artifact_bytes = sha256(real_service.path.read_bytes()).hexdigest()
    new_frame, _ = real_service.raw_frame(first_purchase)
    returning_frame, _ = real_service.raw_frame(returning)
    mixed = pd.concat([new_frame, returning_frame], ignore_index=True)
    assert mixed["customer_id"].dtype == np.dtype("float64")
    with pytest.raises(pd.errors.MergeError, match="incompatible merge keys"):
        real_service.pipeline.predict(mixed)
    assert joblib.hash(real_service.pipeline) == digest
    assert sha256(real_service.path.read_bytes()).hexdigest() == artifact_bytes
