"""Actual saved-model comparisons; study selection is read-only, not a study run.

Boundary predictions and output-writer tests explicitly use synthetic doubles.
No test runs the real retrospective study or writes production research artifacts.
"""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from webapp.backend.inference import ClassificationService, DEFAULT_ARTIFACT, InputError
from webapp.backend.main import create_app
from webapp.backend.scenarios import (
    ClassificationScenarioService, DEFAULT_STUDY, ScenarioConflict, ScenarioFailed,
    compare_outputs, make_alternative, prepare_study, retained_categories,
    run_study, study_destination, summarize_arm,
)
from webapp.backend.schemas import ClassificationPrediction, ScenarioRequest
from webapp.tests.test_inference import first_purchase, returning
from webapp.tests.test_explanations import deny_fits


class WriterFeaturesDouble:
    """Stateless synthetic IO fixture; not a fitted feature transformer."""
    def transform(self, frame): return pd.DataFrame({"x":np.ones(len(frame))})


class WriterPipelineDouble:
    """Pickle-addressable unit double permits writer integrity checks without fit."""
    def __init__(self): self.features = WriterFeaturesDouble()
    def predict(self, frame): return np.full(len(frame),.4)


@pytest.fixture(scope="module")
def actual_scenarios():
    if not DEFAULT_ARTIFACT.is_file(): pytest.skip("REAL CLASSIFIER ABSENT: actual Scenario Lab acceptance is blocked")
    classifier = ClassificationService()
    classifier.initialize()
    service = ClassificationScenarioService(classifier)
    service.initialize()
    assert service.available, service.reason
    return service


def scenario_request(service, purchase, field=None, value=None, confirmed=True):
    return ScenarioRequest.model_validate({"baseline": purchase.model_dump(mode="json"),
        "expected_model_id": service.classifier.model_id,
        "modification": None if field is None else {"field": field, "value": value},
        "terms_unchanged_confirmed": confirmed})


def test_amount_scenario_reconciles_totals_and_gates_spend(first_purchase):
    baseline = first_purchase
    amounts = baseline.purchase
    amounts.amount_paid = 1250
    amounts.net_amount = 1000
    amounts.tax_amount = 250
    amounts.gross_amount = 1050
    amounts.line_discount = 50
    amounts.global_discount = 0
    amounts.shipping_amount = 12
    classifier = Mock(model_id="sample-classifier", threshold=.425)
    regression = Mock(available=True)
    regression.predict.return_value = [475.25]
    classifier.raw_frame.return_value = (pd.DataFrame(), [])
    classifier.explanation_context.side_effect = lambda request: pd.DataFrame({"amount": [request.purchase.amount_paid]})

    def prediction(request):
        returning = request.purchase.amount_paid > 1300
        return ClassificationPrediction(status="available", probability=.5 if returning else .4,
                                        decision=returning, threshold=.425, model_id=classifier.model_id), []

    classifier.predict.side_effect = prediction
    service = ClassificationScenarioService(classifier, regression)
    service.available = True
    service.categories = {}
    request = scenario_request(service, baseline, "amount_paid", 1599.99)
    alternative, changes = make_alternative(baseline, request.modification, True, {})
    assert alternative.purchase.amount_paid == 1599.99
    assert alternative.purchase.net_amount + alternative.purchase.tax_amount == pytest.approx(1599.99)
    assert alternative.purchase.gross_amount - alternative.purchase.line_discount == pytest.approx(alternative.purchase.net_amount)
    assert alternative.purchase.shipping_amount == 12 and alternative.purchase.cost is None
    assert alternative.customer == baseline.customer and alternative.history == baseline.history
    assert baseline.purchase.amount_paid == 1250 and changes
    result = service.compare(request, include_spend=True)
    assert result.threshold_crossing == "negative_to_positive"
    assert result.baseline_spend.status == "not_applicable" and result.delta_spend_eur is None
    assert result.alternative_spend.conditional_spend_90d == 475.25
    regression.predict.assert_called_once()
    both = service.compare(scenario_request(service, alternative, "amount_paid", 1700), include_spend=True)
    assert both.baseline_spend.status == both.alternative_spend.status == "available"
    assert both.delta_spend_eur == 0
    amounts.net_amount = 900
    with pytest.raises(InputError):
        make_alternative(baseline, request.modification, True, {})


def test_historical_order_scenario_updates_windows_and_keeps_purchase(actual_scenarios, returning, first_purchase):
    baseline = returning.model_dump(mode="json")
    request = ScenarioRequest.model_validate({
        "baseline": baseline, "expected_model_id": actual_scenarios.classifier.model_id,
        "modification": {"field": "prior_orders", "count": 2, "amount": 250, "days_before": 41},
        "terms_unchanged_confirmed": True,
    })
    alternative, changes = make_alternative(returning, request.modification, True, {})
    assert alternative.purchase == returning.purchase and alternative.customer == returning.customer
    assert alternative.history.as_of == returning.history.as_of
    assert alternative.history.count_30d == returning.history.count_30d
    assert alternative.history.spend_30d == returning.history.spend_30d
    assert alternative.history.count_90d == returning.history.count_90d + 2
    assert alternative.history.spend_365d == returning.history.spend_365d + 500
    assert alternative.history.prior_count == returning.history.prior_count + 2
    assert alternative.history.prior_total == returning.history.prior_total + 500
    assert alternative.history.recency_days == returning.history.recency_days
    assert returning.model_dump(mode="json") == baseline
    assert all(change.public_field.startswith("history.") for change in changes)
    comparison = actual_scenarios.compare(request)
    assert abs(comparison.delta_probability_pp) > 0.1
    assert comparison.selected_features_changed
    with pytest.raises(InputError):
        make_alternative(first_purchase, request.modification, True, {})


def test_factor_discount_and_date_scenarios_with_recorded_history():
    with TestClient(create_app()) as client:
        service = client.app.state.scenarios
        if not service.available:
            pytest.skip("Approved model unavailable")
        customer_id = "131189"
        draft = client.get(f"/api/portfolio/customers/{customer_id}/history", params={"as_of": "2025-05-24"}).json()
        original_order = {key: value for key, value in draft["reference"].items() if key != "source_date"}
        original = {"customer": {"kind": "returning", "customer_id": customer_id}, "purchase": original_order,
                    "history": draft["history"], "available_at_purchase": True}
        def compare(modification, baseline=original):
            return client.post("/api/scenarios/classification?include_spend=true", json={
                "baseline": baseline, "expected_model_id": service.classifier.model_id,
                "modification": modification, "terms_unchanged_confirmed": True,
            })
        result = compare({"field": "line_discount", "value": 10})
        result.raise_for_status()
        assert any(change["public_field"] == "purchase.line_discount" for change in result.json()["changes"])
        assert result.json()["delta_spend_eur"] != 0
        result = compare({"field": "purchase_date", "value": "2025-06-02"})
        result.raise_for_status()
        fields = {change["public_field"] for change in result.json()["changes"]}
        assert {"purchase.purchase_date", "history.as_of", "history.recency_days"} <= fields
        manual = deepcopy(original)
        manual["history"]["prior_count"] += 1
        assert compare({"field": "purchase_date", "value": "2025-06-02"}, manual).status_code == 422


def test_historical_spending_scenario_keeps_order_counts_and_rescales_totals(actual_scenarios, returning):
    target = returning.history.spend_365d * 1.25
    request = scenario_request(actual_scenarios, returning, "spend_365d", target)
    alternative, changes = make_alternative(returning, request.modification, True, {})
    assert alternative.purchase == returning.purchase
    assert alternative.history.spend_365d == target
    assert alternative.history.spend_90d == returning.history.spend_90d * 1.25
    assert alternative.history.prior_total == returning.history.prior_total * 1.25
    assert alternative.history.recency_days == returning.history.recency_days
    assert alternative.history.prior_count == returning.history.prior_count
    assert all(change.public_field.startswith("history.") for change in changes)
    assert abs(actual_scenarios.compare(request).delta_probability_pp) > 0.01


@pytest.mark.parametrize("kind", ["new", "returning"])
@pytest.mark.parametrize("locked_category", [None, "UNSEEN LOCKED CATEGORY TEST"])
@pytest.mark.parametrize("operation", ["identity", "payment", "transport_selected", "transport_equivalent"])
def test_actual_model_equivalence_and_locked_context(actual_scenarios, first_purchase, returning, kind, locked_category, operation, monkeypatch):
    service = actual_scenarios
    purchase = first_purchase if kind == "new" else returning
    purchase.purchase.payment_type = service.categories["payment_type"][0]
    unselected = [name for name in service.categories["transport_method"] if name not in ("Maybe Tomorrow Delivery 11", "Maybe Tomorrow Delivery 68")]
    purchase.purchase.transport_method = unselected[0]
    purchase.purchase.warehouse = locked_category
    field, value = None, None
    if operation == "payment": field, value = "payment_type", service.categories["payment_type"][1]
    if operation == "transport_selected": field, value = "transport_method", "Maybe Tomorrow Delivery 11"
    if operation == "transport_equivalent": field, value = "transport_method", unselected[1]
    request = scenario_request(service, purchase, field, value)
    original = request.model_dump()
    before_model = joblib.hash(service.classifier.pipeline)
    artifact = sha256(DEFAULT_ARTIFACT.read_bytes()).hexdigest()
    reference = Path("webapp/artifacts/classification_explanations.json")
    before_reference = sha256(reference.read_bytes()).hexdigest() if reference.exists() else None
    forbidden = deny_fits(monkeypatch)
    result = service.compare(request)
    alternative, changes = make_alternative(purchase, request.modification, True, service.categories)
    assert request.model_dump() == original
    for key in ("history", "customer", "available_at_purchase", "schema_version"):
        assert alternative.model_dump()[key] == purchase.model_dump()[key]
    expected_after = purchase.model_dump()
    if field: expected_after["purchase"][field] = value
    assert alternative.model_dump() == expected_after
    baseline_prediction, _ = service.classifier.predict(purchase)
    alternative_prediction, _ = service.classifier.predict(alternative)
    assert result.baseline == baseline_prediction and result.alternative == alternative_prediction
    assert result.changes == changes
    assert result.delta_probability_pp == 100 * (alternative_prediction.probability - baseline_prediction.probability)
    if operation != "transport_selected":
        assert not result.representation_changed and result.delta_probability_pp == 0
        assert result.threshold_crossing == "none"
    else:
        assert result.representation_changed
        assert result.selected_features_changed == ["rare_categorical__transport_method_Maybe Tomorrow Delivery 11"]
    assert result.threshold == .425
    # Interleave another customer request without donating rows/history.
    service.compare(scenario_request(service, returning if kind == "new" else first_purchase))
    assert service.compare(request) == result
    with TestClient(create_app(reference_path=Path("deliberately-absent-reference.json"))) as client:
        response = client.post("/api/scenarios/classification", json=request.model_dump(mode="json"))
        assert response.status_code == 200, response.text
        assert response.json() == result.model_dump(mode="json")
        for submitted, expected in ((purchase, result.baseline), (alternative, result.alternative)):
            raw, _ = service.classifier.raw_frame(submitted)
            assert service.classifier.pipeline.predict(raw)[0] == expected.probability
            pred = client.post("/api/predict", json=submitted.model_dump(mode="json"))
            assert pred.json()["classification"] == expected.model_dump(mode="json")
    forbidden.assert_not_called()
    assert before_model == joblib.hash(service.classifier.pipeline)
    assert artifact == sha256(DEFAULT_ARTIFACT.read_bytes()).hexdigest()
    if before_reference: assert before_reference == sha256(reference.read_bytes()).hexdigest()


@pytest.mark.parametrize("field", ["amount_paid", "history", "purchase_date", "customer_id", "line_count", "warehouse", "recency_ratio", "threshold"])
def test_strict_modification_whitelist(actual_scenarios, first_purchase, field):
    with pytest.raises(ValidationError): scenario_request(actual_scenarios, first_purchase, field, "invalid")


@pytest.mark.parametrize("invalid", ["missing_original", "unseen_original", "unseen_new", "unknown_new", "pooled_new", "confirmation"])
def test_invalid_scenarios_are_rejected(actual_scenarios, first_purchase, invalid):
    service = actual_scenarios
    first_purchase.purchase.payment_type = service.categories["payment_type"][0]
    target = service.categories["payment_type"][1]
    if invalid == "missing_original": first_purchase.purchase.payment_type = None
    if invalid == "unseen_original": first_purchase.purchase.payment_type = "UNSEEN"
    if invalid == "unseen_new": target = "UNSEEN"
    if invalid == "unknown_new": target = "Unknown"
    if invalid == "pooled_new": target = "Other"
    request = scenario_request(service, first_purchase, "payment_type", target, invalid != "confirmation")
    with pytest.raises(InputError): service.compare(request)
    with TestClient(create_app()) as client:
        assert client.post("/api/scenarios/classification", json=request.model_dump(mode="json")).status_code == 422


def test_noop_identity_conflict_and_unavailable(actual_scenarios, first_purchase, tmp_path):
    service = actual_scenarios
    first_purchase.purchase.payment_type = service.categories["payment_type"][0]
    request = scenario_request(service, first_purchase, "payment_type", first_purchase.purchase.payment_type)
    result = service.compare(request)
    assert result.changes == [] and not result.representation_changed and result.delta_probability_pp == 0
    request.expected_model_id = "stale-model"
    with pytest.raises(ScenarioConflict): service.compare(request)
    with TestClient(create_app()) as client:
        failed = client.post("/api/scenarios/classification", json=request.model_dump(mode="json"))
        assert failed.status_code == 409 and failed.json()["error"]["code"] == "SCENARIO_MODEL_CONFLICT"
        options = client.get("/api/scenarios/classification/options").json()
        assert options["categories"] == service.categories
        assert all("Unknown" not in values and "Other" not in values for values in options["categories"].values())
        assert client.get("/api/capabilities").json()["scenario_lab"]["status"] == "available"
    with TestClient(create_app(tmp_path / "absent.joblib")) as client:
        assert client.get("/api/scenarios/classification/options").status_code == 503
        assert client.post("/api/scenarios/classification", json=request.model_dump(mode="json")).status_code == 503


def test_operational_dates_and_failures_remain_safe(actual_scenarios, returning, monkeypatch):
    request = scenario_request(actual_scenarios, returning)
    request.baseline.purchase.purchase_date = request.baseline.history.as_of = pd.Timestamp("2023-12-01").date()
    with TestClient(create_app()) as client:
        assert client.post("/api/scenarios/classification", json=request.model_dump(mode="json")).status_code == 422
        request = scenario_request(actual_scenarios, returning)
        monkeypatch.setattr(client.app.state.classifier, "predict", Mock(side_effect=RuntimeError("private/path")))
        response = client.post("/api/scenarios/classification", json=request.model_dump(mode="json"))
        assert response.status_code == 500 and "private/path" not in response.text
        assert "alternative" not in response.json()


@pytest.mark.parametrize("before,after,crossing", [(.424,.425,"negative_to_positive"),(.425,.424,"positive_to_negative"),(.425,.426,"none"),(.424,.424,"none")])
def test_boundary_math_explicit_unit_double(before, after, crossing):
    """Explicit synthetic probability boundary test, not an actual model outcome."""
    def prediction(p): return ClassificationPrediction(status="available", model_id="unit", threshold=.425, probability=p, decision=p>=.425)
    delta, actual, _ = compare_outputs(prediction(before), prediction(after), pd.DataFrame({"x":[0.]}), pd.DataFrame({"x":[1.]}))
    assert actual == crossing and delta == 100 * (after-before)


def test_read_only_preflight_determinism_and_label_independence(actual_scenarios, monkeypatch, tmp_path):
    from src.data_loader import load_development_data
    classifier = actual_scenarios.classifier
    forbidden = Mock(side_effect=AssertionError("Preflight must never predict or transform"))
    monkeypatch.setattr(type(classifier.pipeline), "predict", forbidden)
    monkeypatch.setattr(type(classifier.pipeline.features), "transform", forbidden)
    # Preflight writes nothing. Use a unique pytest-derived child while preserving
    # the real workspace/output-root restrictions and existing production results.
    output = DEFAULT_STUDY.parent / f"test-preflight-{sha256(str(tmp_path).encode()).hexdigest()}"
    first, raw = prepare_study(classifier, output)
    data = load_development_data(classifier.pipeline.config)
    for name in (classifier.pipeline.config["columns"][key] for key in ("classification_target", "regression_target")):
        data[name] = "CHANGED LABELS THAT MUST NOT AFFECT SELECTION"
    monkeypatch.setattr("src.data_loader.load_development_data", lambda config: data.sample(frac=1, random_state=99))
    second, repeated = prepare_study(classifier, output)
    assert first["sample_fingerprint"] == second["sample_fingerprint"]
    pd.testing.assert_frame_equal(raw, repeated)
    assert first["sample_rows"] <= 300 and len(raw) == first["sample_rows"]
    assert first["source_rows"] == first["eligible_rows"] + sum(first["excluded"].values())
    assert pd.to_datetime(raw.purchase_date).lt("2024-01-01").all()
    assert not {"repeat_purchase_90d", "spend_next_90d", "ID"} & set(raw.columns)
    assert "customer_id" not in json.dumps(first)
    assert not output.exists()
    forbidden.assert_not_called()


def test_study_paths_and_aggregates_unit(tmp_path, monkeypatch):
    from webapp.backend import scenarios
    monkeypatch.setattr(scenarios, "STUDY_ROOT", tmp_path / "runs")
    with pytest.raises(ValueError): study_destination(tmp_path / "outside")
    root = tmp_path / "runs"
    root.mkdir()
    existing = root / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError): study_destination(existing)
    summary = summarize_arm([(0.,"none",False),(2.,"negative_to_positive",True),(-1.,"positive_to_negative",True)], 1)
    assert summary["mean_absolute_delta_pp"] == 1
    assert summary["threshold_crossing_rate"] == 2/3
    assert summary["unchanged_representation_rate"] == 1/3


def test_study_writer_synthetic_double_only(tmp_path, monkeypatch):
    """Tiny artificial fixture tests IO; never uses real historical study rows/model."""
    from webapp.backend import scenarios
    model = tmp_path / "unit-placeholder"
    model.write_bytes(b"not a trained model")
    classifier = SimpleNamespace(pipeline=WriterPipelineDouble(),path=model,model_id="explicit-unit-double",threshold=.425)
    sample = pd.DataFrame({"payment_type":["P1"],"transport_method":["T1"],"purchase_date":[pd.Timestamp("2020-01-01")],"customer_id":[123],"locked":[5]})
    original = sample.copy(deep=True)
    manifest = {"arms":{"identity":"same","payment_control":"next","transport_11":"T11","transport_68":"T68","transport_equivalent":"next"},"limitations":["unit fixture only"],"unselected_transport_categories":["T1","T2"]}
    monkeypatch.setattr(scenarios,"STUDY_ROOT",tmp_path / "runs")
    monkeypatch.setattr(scenarios,"prepare_study",lambda *args:(manifest,sample))
    monkeypatch.setattr(scenarios,"retained_categories",lambda pipeline:{"payment_type":["P1","P2"]})
    output = run_study(classifier,tmp_path / "runs" / "unit")
    assert sorted(p.name for p in output.iterdir()) == ["manifest.json","summary.json"]
    with pytest.raises(FileExistsError): run_study(classifier,output)
    pd.testing.assert_frame_equal(sample,original)


@pytest.mark.parametrize("kind", ["new", "returning"])
@pytest.mark.parametrize("operation", ["payment_type", "transport_method"])
def test_frontend_actual_results_snapshot_and_stale_dom_double(actual_scenarios, first_purchase, returning, kind, operation, tmp_path):
    node = shutil.which("node")
    if not node: pytest.skip("Node unavailable: presentation unit test blocked")
    service = actual_scenarios
    purchase = first_purchase if kind == "new" else returning
    purchase.purchase.payment_type = service.categories["payment_type"][0]
    purchase.purchase.transport_method = "Maybe Tomorrow Delivery 10"
    target = service.categories["payment_type"][1] if operation == "payment_type" else "Maybe Tomorrow Delivery 11"
    result = service.compare(scenario_request(service, purchase, operation, target)).model_dump(mode="json")
    identity = service.compare(scenario_request(service, purchase)).model_dump(mode="json")
    snapshot = {"purchase":purchase.model_dump(mode="json"),"classification":result["baseline"]}
    source = (Path(__file__).resolve().parents[1] / "frontend/app.js").read_text(encoding="utf-8")
    names = ("shapNumber","euro","renderShapList","freezeScenarioSnapshot","invalidateScenarioComparison","syncScenarioReadiness","resetScenarioBaseline","scenarioIsCurrent","useScenarioBaseline","scenarioOperationChanged","scenarioCategoryChanged","scenarioOperation","applyScenarioFactor","scenarioErrorMessage","loadPurchaseCategorySuggestions","renderScenarioComparison","compareScenario")
    functions = "\n".join(re.search(r"^(?:async )?function "+name+r"\([^)]*\) \{.*?^\}",source,re.S|re.M).group() for name in names)
    script = r'''
const vm=require('node:vm'); const assert=require('node:assert/strict');
const fixture=JSON.parse(require('node:fs').readFileSync(0,'utf8')); const elements={};
function element(){return {textContent:'',value:'identity',checked:false,disabled:false,hidden:true,children:[],
querySelector(selector){return elements[selector] ||= element();},
attributes:{},setAttribute(k,v){this.attributes[k]=v;},replaceChildren(...v){this.children=v;},append(v){this.children.push(v);}};}
let resolver;let posted;let calls=0;
const fields={};
const context={fixture,structuredClone,AbortController,setTimeout,clearTimeout,historyFields:[], renderProbabilityGauge(){}, revealValue(){}, document:{querySelector(id){if(!elements[id]){elements[id]=element();elements[id].id=id.slice(1);}return elements[id];},querySelectorAll(){return [];},createElement:element},
field(name){return fields[name] ||= element();},
fetchJSON(url,options){calls++;posted=options;return new Promise(resolve=>{resolver=resolve;});}};
vm.createContext(context);
vm.runInContext('let lastSuccessfulPrediction=fixture.snapshot; let scenarioBaseline=null; let scenarioOptions=null; let scenarioVersion=0; let pendingScenario=null; const scenarioFactors=new Map();',context);
'''
    script += "vm.runInContext("+json.dumps(functions)+",context);\n"
    script += r'''
(async()=>{
// Suggestions preserve both missing and existing input values; no auto-fill.
context.field('purchase.payment_type').value='';
context.field('purchase.transport_method').value='EXPLICIT MANUAL VALUE';
let suggestions=context.loadPurchaseCategorySuggestions();
resolver({response:{ok:true},data:fixture.options});await suggestions;
assert.equal(context.field('purchase.payment_type').value,'');
assert.equal(context.field('purchase.transport_method').value,'EXPLICIT MANUAL VALUE');
assert.equal(elements['#purchase-payment_type-suggestions'].children.length,fixture.options.categories.payment_type.length);
assert.equal(elements['#purchase-transport_method-suggestions'].children.length,fixture.options.categories.transport_method.length);
assert.equal(context.field('purchase.transport_method').attributes.list,'purchase-transport_method-suggestions');
assert(!JSON.stringify(fixture.snapshot).includes('EXPLICIT MANUAL VALUE'));
// Missing and unseen originals: every control transition must remain ineligible.
for (const original of [null,'UNSEEN ORIGINAL']) {
  vm.runInContext('lastSuccessfulPrediction=structuredClone(fixture.snapshot)',context);
  context.originalForTest=original;
  vm.runInContext('lastSuccessfulPrediction.purchase.purchase[fixture.operation]=originalForTest',context);
  let loading=context.useScenarioBaseline();
  resolver({response:{ok:true},data:fixture.options});await loading;
  elements['#scenario-operation'].value=fixture.operation;context.scenarioOperationChanged();
  assert.equal(elements['#scenario-category'].disabled,true);
  assert.equal(elements['#scenario-terms'].disabled,true);
  assert.equal(elements['#compare-scenario'].disabled,true);
  assert.match(elements['#scenario-requirements'].textContent,/known payment or delivery method/);
  elements['#scenario-terms'].checked=true;context.invalidateScenarioComparison();
  assert.equal(elements['#scenario-terms'].checked,false);
  assert.equal(elements['#compare-scenario'].disabled,true);
  const previousCalls=calls;await context.compareScenario();assert.equal(calls,previousCalls);
}
vm.runInContext('lastSuccessfulPrediction=fixture.snapshot',context);
let action=context.useScenarioBaseline();
resolver({response:{ok:true},data:fixture.options});await action;
assert.equal(elements['#scenario-operation'].value,fixture.snapshot.purchase.customer.kind==='returning'?'prior_orders':'line_count');
assert.equal(elements['#compare-scenario'].disabled,true);
assert.equal(vm.runInContext('Object.isFrozen(scenarioBaseline.purchase.purchase)',context),true);
elements['#scenario-operation'].value=fixture.operation;context.scenarioOperationChanged();
assert.equal(elements['#scenario-category'].disabled,false);
assert.equal(elements['#scenario-terms'].disabled,false);
assert.equal(elements['#scenario-category'].value,'');
assert.equal(elements['#scenario-category'].children[0].textContent,'Choose an alternative category');
assert.equal(elements['#scenario-category'].children[0].disabled,true);
assert.equal(elements['#compare-scenario'].disabled,true);
elements['#scenario-terms'].checked=true;context.invalidateScenarioComparison();
assert.equal(elements['#compare-scenario'].disabled,true); // No replacement yet.
elements['#scenario-category'].value=fixture.result.changes[0].after;
context.scenarioCategoryChanged();assert.equal(elements['#scenario-terms'].checked,false);
assert.equal(elements['#compare-scenario'].disabled,true);
elements['#scenario-terms'].checked=true;context.invalidateScenarioComparison();
assert.equal(elements['#compare-scenario'].disabled,false);
elements['#scenario-terms'].checked=false;context.invalidateScenarioComparison();
assert.equal(elements['#compare-scenario'].disabled,true);
elements['#scenario-terms'].checked=true;context.invalidateScenarioComparison();
// An explicit backend 422 remains visible after readiness is recomputed.
action=context.compareScenario();
assert.equal(elements['#compare-scenario'].disabled,true);
resolver({response:{ok:false,status:422},data:{error:{message:'Review the category',fields:{'modification.value':'Replacement not permitted'}}}});await action;
assert.match(elements['#scenario-status'].textContent,/modification.value: Replacement not permitted/);
assert.equal(elements['#scenario-result'].hidden,true);
assert.equal(elements['#compare-scenario'].disabled,false);
action=context.compareScenario();
assert.deepEqual(JSON.parse(posted.body).baseline,fixture.snapshot.purchase);
resolver({response:{ok:true},data:fixture.result});await action;
assert.equal(elements['#scenario-result'].hidden,false);
assert.match(elements['#scenario-delta'].textContent,/percentage points/);
assert.equal(elements['#scenario-representation'].textContent.includes('inputs used by the return model unchanged'),!fixture.result.representation_changed);
action=context.compareScenario();const cancelledSignal=posted.signal;
context.scenarioCategoryChanged(); // Replacement edit during request.
assert.equal(cancelledSignal.aborted,true);
resolver({response:{ok:true},data:fixture.result});await action;
assert.equal(elements['#scenario-result'].hidden,true);
assert.equal(elements['#compare-scenario'].disabled,true);
elements['#scenario-terms'].checked=true;context.invalidateScenarioComparison();
action=context.compareScenario();context.resetScenarioBaseline(); // Baseline replaced/reset.
resolver({response:{ok:true},data:fixture.result});await action;
assert.equal(elements['#scenario-result'].hidden,true);
assert.equal(elements['#compare-scenario'].disabled,true);
action=context.useScenarioBaseline();resolver({response:{ok:true},data:fixture.options});await action;
elements['#scenario-operation'].value=fixture.operation;context.scenarioOperationChanged();
elements['#scenario-category'].value=fixture.result.changes[0].after;context.scenarioCategoryChanged();
elements['#scenario-terms'].checked=true;context.invalidateScenarioComparison();
action=context.compareScenario();const operationSignal=posted.signal;
elements['#scenario-operation'].value='identity';context.scenarioOperationChanged();
assert.equal(operationSignal.aborted,true);
resolver({response:{ok:true},data:fixture.result});await action;
assert.equal(elements['#scenario-result'].hidden,true);
assert.equal(elements['#compare-scenario'].disabled,false);
action=context.useScenarioBaseline();resolver({response:{ok:true},data:fixture.options});await action;
elements['#scenario-operation'].value=fixture.operation;context.scenarioOperationChanged();
assert.equal(elements['#compare-scenario'].disabled,true);
elements['#scenario-operation'].value='identity';context.scenarioOperationChanged();
assert.equal(elements['#scenario-terms'].disabled,true);
assert.equal(elements['#compare-scenario'].disabled,false);
action=context.compareScenario();resolver({response:{ok:true},data:fixture.identity});await action;
assert.match(elements['#scenario-crossing'].textContent,/decision stayed the same/);
action=context.compareScenario();
resolver({response:{ok:false,status:409},data:{error:{message:'Run a fresh prediction'}}});await action;
assert.equal(elements['#scenario-result'].hidden,true);
assert.equal(elements['#compare-scenario'].disabled,true);
assert.equal(elements['#scenario-status'].textContent,'Run a fresh prediction');
action=context.useScenarioBaseline();context.resetScenarioBaseline();
resolver({response:{ok:true},data:fixture.options});await action;
assert.equal(elements['#scenario-operation'].disabled,true); // Stale options cannot revive a baseline.
assert(!fixture.source.includes('localStorage')&&!fixture.source.includes('sessionStorage'));
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
    script_path = tmp_path / "scenario_test.cjs"
    script_path.write_text(script, encoding="utf-8")
    completed = subprocess.run([node, str(script_path)],input=json.dumps({"snapshot":snapshot,"result":result,
        "identity":identity,"operation":operation,"options":service.options().model_dump(mode="json"),"source":source}),capture_output=True,text=True,timeout=30)
    assert completed.returncode == 0,completed.stderr
