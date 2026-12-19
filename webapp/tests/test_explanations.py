"""Real saved-artifact/actual-SHAP tests; DOM doubles are explicitly not a browser.

No classifier/preprocessor fitting, production artifact writes or research runs.
Temporary metadata copies exercise rejection and exclusive creation only.
"""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
from unittest.mock import Mock

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from webapp.backend.explanations import (
    ClassificationExplanationService, DEFAULT_REFERENCE, ExplanationFailed,
    TOLERANCE, build_reference, canonical, checked_values, feature_mapping,
    grouped_values, write_reference,
)
from webapp.backend.inference import ClassificationService, DEFAULT_ARTIFACT
from webapp.backend.main import create_app
from webapp.tests.test_inference import first_purchase, returning


@pytest.fixture(scope="module")
def actual():
    if not DEFAULT_ARTIFACT.is_file() or not DEFAULT_REFERENCE.is_file():
        pytest.skip("REAL MODEL/REFERENCE ABSENT: actual SHAP acceptance cannot be established")
    classifier = ClassificationService()
    classifier.initialize()
    service = ClassificationExplanationService(classifier)
    service.initialize()
    assert service.available, service.reason
    return service


def deny_fits(monkeypatch):
    """Guard actual fitted preparation and model entry points, not SHAP outputs."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import RobustScaler
    from src.imputation import TaskPipeline, ImputationPreprocessor
    from src.pipeline_preprocessing import FittedTaskFeatures
    from src.fold_preprocessing import NumericFeaturePreprocessor
    from src.feature_transformer import RareCategoryEncoder, FrequencyEncoder
    forbidden = Mock(side_effect=AssertionError("No fit during SHAP"))
    for cls in (LogisticRegression, ColumnTransformer, RobustScaler, TaskPipeline,
                ImputationPreprocessor, FittedTaskFeatures, NumericFeaturePreprocessor,
                RareCategoryEncoder, FrequencyEncoder):
        for name in ("fit", "fit_transform"):
            if hasattr(cls, name): monkeypatch.setattr(cls, name, forbidden)
    return forbidden


@pytest.mark.parametrize("kind", ["new", "returning"])
@pytest.mark.parametrize("category", [None, "UNSEEN XAI TEST CATEGORY"])
def test_actual_shap_reconstruction_api_and_immutability(actual, first_purchase, returning, kind, category, monkeypatch):
    request = first_purchase if kind == "new" else returning
    request.purchase.payment_type = category
    request.purchase.transport_method = category
    classifier = actual.classifier
    before = joblib.hash(classifier.pipeline)
    artifact = sha256(DEFAULT_ARTIFACT.read_bytes()).hexdigest()
    reference = sha256(DEFAULT_REFERENCE.read_bytes()).hexdigest()
    original_request = request.model_dump()
    forbidden = deny_fits(monkeypatch)
    result = actual.explain(request)
    x = classifier.explanation_context(request)
    model = classifier.pipeline.model
    analytical = model.coef_[0] * (x.to_numpy()[0] - actual.means)
    np.testing.assert_allclose([v.contribution for v in result.contributions], analytical, atol=TOLERANCE, rtol=0)
    assert result.baseline.log_odds == pytest.approx(float(model.intercept_[0] + model.coef_[0] @ actual.means), abs=TOLERANCE)
    assert result.log_odds == pytest.approx(model.decision_function(x)[0], abs=TOLERANCE)
    reconstructed = result.baseline.log_odds + sum(v.contribution for v in result.contributions)
    assert reconstructed == pytest.approx(result.log_odds, abs=TOLERANCE)
    assert sum(v.contribution for v in result.groups) == pytest.approx(sum(v.contribution for v in result.contributions), abs=TOLERANCE)
    assert expit(reconstructed) == pytest.approx(result.classification.probability, abs=TOLERANCE)
    assert result.classification.decision == (result.classification.probability >= result.classification.threshold)
    assert result.classification.threshold == .425
    assert [v.feature_id for v in result.contributions] == list(model.feature_names_in_)
    assert all(v.label and v.group_label for v in result.contributions)
    # Actual new/returning request interleaving must not alter explanations.
    actual.explain(returning if kind == "new" else first_purchase)
    assert actual.explain(request) == result
    with TestClient(create_app()) as client:
        prediction = client.post("/api/predict", json=request.model_dump(mode="json"))
        response = client.post("/api/explain/classification", json=request.model_dump(mode="json"))
        assert response.status_code == prediction.status_code == 200
        assert response.json()["classification"] == prediction.json()["classification"]
        assert response.json() == result.model_dump(mode="json")
    forbidden.assert_not_called()
    assert request.model_dump() == original_request
    assert joblib.hash(classifier.pipeline) == before
    assert sha256(DEFAULT_ARTIFACT.read_bytes()).hexdigest() == artifact
    assert sha256(DEFAULT_REFERENCE.read_bytes()).hexdigest() == reference


def test_actual_reference_reproducibility_and_no_leakage(actual, monkeypatch):
    """Inspect every transform input during real reference generation, without fits."""
    classifier = actual.classifier
    pipeline = classifier.pipeline
    before = joblib.hash(pipeline)
    original = pipeline.features.transform
    observed = []
    def guarded(self, frame):
        assert len(frame) == 5634
        assert pd.to_datetime(frame.purchase_date).lt("2024-01-01").all()
        assert not {pipeline.config["columns"][key] for key in ("classification_target", "regression_target")} & set(frame)
        assert "ID" not in frame
        observed.append(frame.copy())
        return original(frame)
    monkeypatch.setattr(type(pipeline.features), "transform", guarded)
    forbidden = deny_fits(monkeypatch)
    generated = build_reference(classifier)
    saved = json.loads(DEFAULT_REFERENCE.read_text(encoding="utf-8"))
    assert generated == saved  # All means, SHAP/global/group statistics and identity.
    assert len(observed) == 2
    values = original(observed[0])
    means = values.mean().to_numpy()
    phi, _, errors = checked_values(actual.explainer, pipeline.model, values, means, pipeline.predict(observed[0]))
    assert max(errors.values()) <= TOLERANCE
    ranked = {item["feature_id"]: item["mean_absolute_shap"] for item in saved["global"]["importance"]}
    for i, name in enumerate(values.columns): assert ranked[name] == pytest.approx(np.abs(phi[:, i]).mean(), abs=TOLERANCE)
    grouped = grouped_values(phi, actual.mapping)
    for item in saved["global"]["groups"]:
        assert item["mean_absolute_shap"] == pytest.approx(np.abs(grouped[item["group_id"]]["values"]).mean(), abs=TOLERANCE)
    forbidden.assert_not_called()
    monkeypatch.undo()
    assert joblib.hash(pipeline) == before


def test_grouping_sums_before_absolute_average_unit():
    """Synthetic cancellation proves this differs from summing absolute importances."""
    mapping = [{"group_id": "same", "group_label": "Same"}] * 2
    groups = grouped_values(np.array([[2., -2.], [-3., 1.]]), mapping)
    np.testing.assert_array_equal(groups["same"]["values"], [0., -2.])
    assert np.abs(groups["same"]["values"]).mean() == 1


@pytest.mark.parametrize("change", ["hash", "model", "source", "order", "mapping", "means", "version", "cohort", "baseline"])
def test_metadata_provenance_rejection(actual, tmp_path, change):
    payload = json.loads(DEFAULT_REFERENCE.read_text(encoding="utf-8"))
    if change == "hash": payload["reference_means"][0] += 1
    if change == "model": payload["model_sha256"] = "0" * 64
    if change == "source": payload["source_train_sha256"] = "0" * 64
    if change == "order": payload["selected_features"].reverse()
    if change == "mapping": payload["mapping"][0]["group_id"] = "wrong"
    if change == "means": payload["reference_means"].pop()
    if change == "version": payload["global"]["versions"]["shap"] = "wrong"
    if change == "cohort": payload["global"]["cohort"]["date_max"] = "2024-01-01"
    if change == "baseline": payload["global"]["baseline"]["log_odds"] += 1
    # Exercise semantic compatibility as well as an accidental content-hash failure.
    if change != "hash":
        payload["global"]["reference_id"] = "pending"
        payload["global"]["reference_id"] = "reference:sha256:" + sha256(canonical(payload)).hexdigest()
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    service = ClassificationExplanationService(actual.classifier, path)
    service.initialize()
    assert not service.available
    assert actual.classifier.available


def test_reference_exclusive_creation_and_load_once(actual, tmp_path, monkeypatch):
    path = tmp_path / "existing.json"
    path.write_text("protected", encoding="utf-8")
    builder = Mock(side_effect=AssertionError("Must fail before preparation"))
    monkeypatch.setattr("webapp.backend.explanations.build_reference", builder)
    with pytest.raises(FileExistsError): write_reference(actual.classifier, path)
    assert path.read_text() == "protected"
    builder.assert_not_called()
    service = ClassificationExplanationService(actual.classifier)
    service.initialize()
    assert service.available
    monkeypatch.setattr(Path, "read_text", Mock(side_effect=AssertionError("No per-request reload")))
    service.initialize()
    assert service.global_summary() == actual.global_summary()


def test_feature_mapping_alignment_fails_closed(actual):
    pipeline = actual.classifier.pipeline
    copy = deepcopy(pipeline)
    copy.model.feature_names_in_ = copy.model.feature_names_in_[::-1]
    with pytest.raises(ValueError, match="schema"): feature_mapping(copy)
    mapping = feature_mapping(pipeline)
    assert len(mapping) == len({row["feature_id"] for row in mapping}) == 38
    months = [row for row in mapping if row["group_id"] == "purchase_month"]
    assert len(months) == 4
    assert all(row["group_label"] == "Purchase month" for row in months)


def test_failed_reconstruction_is_sanitized_and_prediction_survives(actual, first_purchase, monkeypatch):
    with TestClient(create_app()) as client:
        explainer = client.app.state.explanations
        monkeypatch.setattr(explainer, "means", explainer.means + 1)
        response = client.post("/api/explain/classification", json=first_purchase.model_dump(mode="json"))
        assert response.status_code == 500
        assert response.json()["error"]["code"] == "EXPLANATION_FAILED"
        assert "Traceback" not in response.text and "contributions" not in response.json()
        assert client.post("/api/predict", json=first_purchase.model_dump(mode="json")).status_code == 200


@pytest.mark.parametrize("missing_model", [True, False])
def test_unavailable_explanations_and_invalid_inputs(actual, first_purchase, tmp_path, missing_model):
    model = tmp_path / "absent.joblib" if missing_model else DEFAULT_ARTIFACT
    with TestClient(create_app(model, tmp_path / "absent.json")) as client:
        valid = first_purchase.model_dump(mode="json")
        for response in (client.post("/api/explain/classification", json=valid), client.get("/api/explain/classification/global")):
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "EXPLANATION_UNAVAILABLE"
            assert "contributions" not in response.json()
        valid["available_at_purchase"] = False
        assert client.post("/api/explain/classification", json=valid).status_code == 422
        valid["purchase"]["amount_paid"] = -1
        assert client.post("/api/explain/classification", json=valid).status_code == 422
        caps = client.get("/api/capabilities").json()
        assert caps["explainability"]["classification_local"]["status"] == "unavailable"


def test_actual_global_api_exposes_only_aggregates(actual):
    with TestClient(create_app()) as client:
        response = client.get("/api/explain/classification/global")
        assert response.status_code == 200
        assert response.json() == actual.global_summary().model_dump(mode="json")
        assert response.json()["cohort"]["row_count"] == 5634
        assert "customer_id" not in response.text and "reference_means" not in response.text
        caps = client.get("/api/capabilities").json()
        assert caps["explainability"]["classification_global"]["status"] == "available"
        assert caps["explainability"]["regression_global"]["status"] == (
            "available" if client.app.state.regression_explanations.available else "unavailable")


def test_missing_shap_dependency_double_preserves_prediction(actual, first_purchase, monkeypatch):
    """Explicit dependency-failure double; never a source of SHAP value evidence."""
    monkeypatch.setattr("webapp.backend.explanations.make_explainer", Mock(side_effect=ImportError("private/path")))
    with TestClient(create_app()) as client:
        response = client.post("/api/explain/classification", json=first_purchase.model_dump(mode="json"))
        assert response.status_code == 503 and "private/path" not in response.text
        assert client.post("/api/predict", json=first_purchase.model_dump(mode="json")).status_code == 200


def test_corrupt_reference_preserves_prediction(actual, first_purchase, tmp_path):
    path = tmp_path / "corrupt.json"
    path.write_text("{broken", encoding="utf-8")
    with TestClient(create_app(reference_path=path)) as client:
        assert client.get("/api/explain/classification/global").status_code == 503
        assert client.post("/api/predict", json=first_purchase.model_dump(mode="json")).status_code == 200


@pytest.mark.parametrize("invalid", ["history", "date", "target"])
def test_explanation_reuses_purchase_contract(actual, returning, invalid):
    payload = returning.model_dump(mode="json")
    if invalid == "history": del payload["history"]["prior_total"]
    if invalid == "date": payload["purchase"]["purchase_date"] = payload["history"]["as_of"] = "2024-01-01"
    if invalid == "target": payload["purchase"]["repeat_purchase_90d"] = 1
    with TestClient(create_app()) as client:
        response = client.post("/api/explain/classification", json=payload)
        assert response.status_code == 422
        assert "contributions" not in response.json()


def test_actual_frontend_rendering_and_stale_state_dom_double(actual, first_purchase):
    """Execute production render/state functions against actual API data in a DOM double."""
    node = shutil.which("node")
    if not node: pytest.skip("Node unavailable: presentation unit test cannot run")
    local = actual.explain(first_purchase).model_dump(mode="json")
    global_ = actual.global_summary().model_dump(mode="json")
    source = (Path(__file__).resolve().parents[1] / "frontend/app.js").read_text(encoding="utf-8")
    names = ("invalidateExplanation", "explanationIsCurrent", "shapNumber", "renderShapList", "renderShapBars",
             "renderPlainDrivers", "renderLocalExplanation", "explainLastPrediction", "renderInsightRanking", "renderGlobalExplanation", "loadGlobalExplanation")
    functions = "\n".join(re.search(r"^(?:async )?function " + name + r"\([^)]*\) \{.*?^\}", source, re.S | re.M).group() for name in names)
    script = r'''
const vm=require('node:vm'); const assert=require('node:assert/strict');
const fixture=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const elements={}; function element(){return {textContent:'',hidden:true,disabled:false,children:[],attributes:{},
replaceChildren(...v){this.children=v;},append(v){this.children.push(v);},setAttribute(k,v){this.attributes[k]=v;}};}
let resolveRequest; let posted;
const context={fixture,AbortController,setTimeout,clearTimeout,registerScenarioFactors(){},document:{querySelector(id){return elements[id] ||= element();},
createElement:element,createElementNS:element},fetchJSON(url,options){posted=options;return new Promise(resolve=>{resolveRequest=resolve;});}};
vm.createContext(context);
vm.runInContext('let lastSuccessfulPrediction=null; let pendingExplanation=null; let explanationVersion=0; const scenarioFactors=new Map();',context);
'''
    script += "vm.runInContext(" + json.dumps(functions) + ",context);\n"
    script += r'''
(async()=>{
context.renderLocalExplanation(fixture.local,fixture.local.classification);
assert.equal(elements['#local-explanation'].hidden,false);
assert.match(elements['#explanation-prediction'].textContent,/decision threshold: 0.425/);
assert.equal(elements['#local-shap-details'].children.length,38);
assert.match(elements['#local-shap-details'].children[0].textContent,/log-odds/);
assert.equal(elements['#local-shap-chart'].children[0].attributes.role,'img');
const wrong={...fixture.local.classification,model_id:'wrong'};
assert.throws(()=>context.renderLocalExplanation(fixture.local,wrong));
context.renderGlobalExplanation(fixture.global);
assert.match(elements['#global-reference-info'].textContent,/5634/);
assert.equal(elements['#global-shap-details'].children.length,38);
vm.runInContext('lastSuccessfulPrediction={purchase:fixture.purchase,classification:fixture.local.classification}',context);
let request=context.explainLastPrediction();
assert.deepEqual(JSON.parse(posted.body),fixture.purchase);
context.invalidateExplanation(); // Edit/reset during the outstanding HTTP operation.
resolveRequest({response:{ok:true},data:fixture.local}); await request;
assert.equal(elements['#local-explanation'].hidden,true);
assert.equal(elements['#explain-last'].disabled,true);
assert.equal(elements['#local-shap-details'].children.length,0);
vm.runInContext('lastSuccessfulPrediction={purchase:fixture.purchase,classification:fixture.local.classification}',context);
request=context.explainLastPrediction();
resolveRequest({response:{ok:false},data:{error:{message:'Reference unavailable'}}}); await request;
assert.equal(elements['#local-explanation'].hidden,true);
assert.equal(elements['#local-explanation-status'].textContent,'Reference unavailable');
assert.equal(elements['#explain-last'].disabled,false);
assert(!fixture.source.includes('localStorage') && !fixture.source.includes('sessionStorage'));
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
    result = subprocess.run([node, "-e", script], input=json.dumps({"local": local, "global": global_,
        "purchase": first_purchase.model_dump(mode="json"), "source": source}), capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
