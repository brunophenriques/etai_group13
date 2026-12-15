"""Maintained localhost acceptance from Phase 7B.2; HTTP is not browser acceptance."""

from contextlib import contextmanager
import csv
from hashlib import sha256
import json
from pathlib import Path
import socket
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import joblib
import pytest
import uvicorn

from webapp import preflight
from webapp.backend.main import create_app
from webapp.tests.test_inference import first_purchase, returning


@contextmanager
def serve(application):
    """Reserve our own localhost socket and stop only the server we created."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(application, host="127.0.0.1", port=port,
                            access_log=False, log_level="warning"))
    thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    try:
        thread.start()
        deadline = time.monotonic() + 30
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "Owned server failed to start"
            time.sleep(.05)
        yield "http://127.0.0.1:" + str(port)
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        listener.close()
        assert not thread.is_alive(), "Owned acceptance server did not stop"


def request(base, path, payload=None, expected=200):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    try:
        response = urlopen(req, timeout=20)
    except HTTPError as error:
        response = error
    with response:
        assert response.status == expected
        return json.loads(response.read())


@pytest.fixture(scope="module")
def actual_server():
    manifest = preflight.read_manifest(preflight.MANIFEST, preflight.ROOT)
    if any(not (preflight.ROOT / item["path"]).is_file() for item in manifest["artifacts"] if item["required"]):
        pytest.skip("REAL ARTIFACTS ABSENT: provisioned live acceptance cannot be established")
    result = preflight.check()
    assert result["ok"], result["errors"]  # Verify hashes before any deserialization.
    protected = {item["path"]: sha256((preflight.ROOT / item["path"]).read_bytes()).hexdigest()
                 for item in [*manifest["datasets"], *manifest["artifacts"]] if (preflight.ROOT / item["path"]).is_file()}
    application = create_app()
    with serve(application) as base:
        digest = joblib.hash(application.state.classifier.pipeline)
        yield base, application
        assert joblib.hash(application.state.classifier.pipeline) == digest
    for path, digest in protected.items():
        assert sha256((preflight.ROOT / path).read_bytes()).hexdigest() == digest


def test_live_capabilities_and_catalogue(actual_server):
    base, application = actual_server
    assert request(base, "/api/health")["status"] == "ok"
    caps = request(base, "/api/capabilities")
    for key in ("classification", "scenario_lab", "customer_explorer"):
        assert caps[key]["status"] == "available"
    assert caps["regression"]["status"] == ("available" if application.state.regressor.available else "unavailable")
    for key in ("classification_local", "classification_global"):
        assert caps["explainability"][key]["status"] == "available"
    for key in ("regression_local", "regression_global"):
        assert caps["explainability"][key]["status"] == ("available" if application.state.regression_explanations.available else "unavailable")
    with (preflight.ROOT / "Project_data/clientes.csv").open(encoding="utf-8", newline="") as stream:
        identifier = next(csv.DictReader(stream))["customer_id"]
    search = request(base, "/api/customers?query=" + identifier)
    assert any(item["customer_id"] == identifier for item in search["items"])
    profile = request(base, "/api/customers/" + identifier)
    assert profile["customer"]["customer_id"] == identifier
    assert not profile["source"]["history_available"] and not profile["source"]["metadata_used_by_classifier"]


@pytest.mark.parametrize("kind", ["new", "returning"])
def test_live_prediction_and_shap(actual_server, first_purchase, returning, kind):
    base, application = actual_server
    purchase = first_purchase if kind == "new" else returning
    direct, _ = application.state.classifier.predict(purchase)
    result = request(base, "/api/predict", purchase.model_dump(mode="json"))
    assert result["classification"] == direct.model_dump(mode="json")
    assert direct.threshold == .425
    assert direct.decision == (direct.probability >= direct.threshold)
    assert result["regression"]["conditional_spend_90d"] is None
    assert result["regression"]["status"] == "not_implemented"
    local = request(base, "/api/explain/classification", purchase.model_dump(mode="json"))
    assert local["classification"] == result["classification"] and len(local["contributions"]) == 38
    errors = local["reconstruction"]
    assert all(abs(value) <= errors["tolerance"] for key, value in errors.items() if key != "tolerance")
    global_ = request(base, "/api/explain/classification/global")
    assert len(global_["importance"]) == 38 and global_["cohort"]["row_count"] == 5634


@pytest.mark.parametrize("operation", ["identity", "payment", "transport_11", "equivalent"])
def test_live_scenario_controls(actual_server, first_purchase, operation):
    base, _ = actual_server
    options = request(base, "/api/scenarios/classification/options")
    baseline = first_purchase.model_dump(mode="json")
    baseline["purchase"]["payment_type"] = options["categories"]["payment_type"][0]
    unselected = [name for name in options["categories"]["transport_method"]
                  if name not in ("Maybe Tomorrow Delivery 11", "Maybe Tomorrow Delivery 68")]
    baseline["purchase"]["transport_method"] = unselected[0]
    changes = {"identity": None, "payment": {"field": "payment_type", "value": options["categories"]["payment_type"][1]},
               "transport_11": {"field": "transport_method", "value": "Maybe Tomorrow Delivery 11"},
               "equivalent": {"field": "transport_method", "value": unselected[1]}}
    result = request(base, "/api/scenarios/classification", {"baseline": baseline,
        "expected_model_id": options["model_id"], "modification": changes[operation], "terms_unchanged_confirmed": True})
    assert result["threshold"] == .425
    if operation == "transport_11":
        assert result["representation_changed"]
        assert result["selected_features_changed"] == ["rare_categorical__transport_method_Maybe Tomorrow Delivery 11"]
    else:
        assert not result["representation_changed"] and result["delta_probability_pp"] == 0
        assert result["threshold_crossing"] == "none"


def test_live_invalid_and_static(actual_server, first_purchase):
    base, _ = actual_server
    data = first_purchase.model_dump(mode="json")
    data["purchase"]["line_count"] = 0
    assert request(base, "/api/predict", data, 422)["error"]["code"] == "INVALID_REQUEST"
    for path, content in (("/", "purchase-form"), ("/static/app.js", "openCustomerPredictor"),
                          ("/static/customers.js", "createCustomerExplorer"), ("/static/styles.css", "predictor-layout")):
        with urlopen(base + path, timeout=10) as response:
            assert response.status == 200 and content in response.read().decode()


def test_live_explicitly_missing_classifier(tmp_path, first_purchase):
    """Missing-artifact HTTP startup, independent of whether the real model exists."""
    with serve(create_app(artifact_path=tmp_path / "absent.joblib")) as base:
        assert request(base, "/api/health")["status"] == "ok"
        caps = request(base, "/api/capabilities")
        assert caps["classification"]["status"] == "unavailable"
        assert caps["customer_explorer"]["status"] == "available"
        result = request(base, "/api/predict", first_purchase.model_dump(mode="json"), 503)
        assert result["predictions"]["classification"]["probability"] is None
