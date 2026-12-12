"""HTTP contracts with an explicitly missing artifact; no model training."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from webapp.backend.main import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "absent.joblib")) as session:
        yield session


@pytest.fixture
def purchase():
    # Explicit fictional UI input, never a prediction or real customer record.
    return {"schema_version": "1.0", "available_at_purchase": True, "customer": {"kind": "new"},
            "purchase": {"purchase_date": "2025-06-02", "amount_paid": 1250.0, "line_count": 8},
            "history": {"source": "none"}}


def test_health_and_startup(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "etai-webapp", "phase": 2}


def test_truthful_capabilities(client):
    data = client.get("/api/capabilities").json()
    assert data["schema_version"] == "1.0" and data["phase"] == 2
    assert data["classification"]["status"] == "unavailable"
    assert data["regression"]["status"] == "not_implemented"
    assert set(data["explainability"]) == {"classification_local", "classification_global", "regression_local", "regression_global"}
    assert all(data["explainability"][name]["status"] == "unavailable" for name in ("classification_local", "classification_global"))
    assert all(data["explainability"][name]["status"] == "not_implemented" for name in ("regression_local", "regression_global"))
    assert data["scenario_lab"]["status"] == "not_implemented"


def test_valid_purchase_returns_unavailable_without_numbers(client, purchase):
    response = client.post("/api/predict", json=purchase)
    assert response.status_code == 503
    data = response.json()
    assert data["error"]["code"] == "CLASSIFIER_UNAVAILABLE"
    assert "No prediction was generated" in data["error"]["message"]
    result = data["predictions"]
    assert result["classification"] == {"status": "unavailable", "probability": None,
                                         "decision": None, "threshold": None, "model_id": None}
    assert result["regression"]["conditional_spend_90d"] is None
    assert result["combined_interpretation"] is None
    assert purchase["history"] == {"source": "none"}


@pytest.mark.parametrize("value", [-1, True, "1250", None])
def test_invalid_amounts(client, purchase, value):
    purchase["purchase"]["amount_paid"] = value
    response = client.post("/api/predict", json=purchase)
    assert response.status_code == 422
    assert "purchase.amount_paid" in response.json()["error"]["fields"]


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_line_counts(client, purchase, value):
    purchase["purchase"]["line_count"] = value
    assert client.post("/api/predict", json=purchase).status_code == 422


@pytest.mark.parametrize("location,key", [("", "repeat_purchase_90d"), ("purchase", "recency_ratio"),
                                            ("history", "spend_next_90d")])
def test_forbid_targets_and_unrecognized_fields(client, purchase, location, key):
    (purchase[location] if location else purchase)[key] = 1
    assert client.post("/api/predict", json=purchase).status_code == 422


def test_missing_required_date_and_bad_json_are_structured(client, purchase):
    del purchase["purchase"]["purchase_date"]
    response = client.post("/api/predict", json=purchase)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"
    assert "purchase.purchase_date" in response.json()["error"]["fields"]
    response = client.post("/api/predict", content="{broken", headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_returning_reference_is_not_a_history_lookup(client, purchase):
    purchase["customer"] = {"kind": "returning", "customer_id": "123"}
    purchase["history"] = {"source": "not_provided"}
    assert client.post("/api/predict", json=purchase).status_code == 422
    purchase["history"] = {"source": "none"}
    assert client.post("/api/predict", json=purchase).status_code == 422
    purchase["history"] = {"source": "not_provided"}
    del purchase["customer"]["customer_id"]
    assert client.post("/api/predict", json=purchase).status_code == 422


def test_new_context_does_not_invent_or_accept_history(client, purchase):
    purchase["history"] = {"source": "none", "prior_count": 4}
    assert client.post("/api/predict", json=purchase).status_code == 422
    purchase["history"] = {"source": "manual_snapshot", "as_of": "2025-06-01"}
    assert client.post("/api/predict", json=purchase).status_code == 422


def test_manual_snapshot_date_and_count_consistency(client, purchase):
    purchase["customer"] = {"kind": "returning", "customer_id": "123"}
    purchase["history"] = {"source": "manual_snapshot", "as_of": "2025-06-02", "count_30d": 1, "spend_30d": 100,
                            "count_90d": 2, "spend_90d": 200, "count_180d": 3, "spend_180d": 300,
                            "count_365d": 5, "spend_365d": 500, "prior_count": 5,
                            "prior_total": 1000, "tenure_days": 400}
    assert client.post("/api/predict", json=purchase).status_code == 503
    purchase["history"]["as_of"] = "2025-06-03"
    assert client.post("/api/predict", json=purchase).status_code == 422
    purchase["history"]["as_of"] = "2025-06-02"
    purchase["history"]["count_90d"] = 0
    assert client.post("/api/predict", json=purchase).status_code == 422


def test_missing_data_never_echoes_submitted_values(client, purchase):
    purchase["customer"] = {"kind": "returning", "customer_id": "SENSITIVE-REFERENCE"}
    purchase["purchase"]["amount_paid"] = "SENSITIVE-AMOUNT"
    response = client.post("/api/predict", json=purchase)
    assert response.status_code == 422
    assert "SENSITIVE-REFERENCE" not in response.text and "SENSITIVE-AMOUNT" not in response.text


@pytest.mark.parametrize("url,mime", [("/", "text/html"), ("/static/styles.css", "text/css"),
                                      ("/static/app.js", "javascript")])
def test_frontend_serving(client, url, mime):
    response = client.get(url)
    assert response.status_code == 200 and mime in response.headers["content-type"]
    assert len(response.content) > 100


def test_static_paths_do_not_expose_repository(client):
    assert client.get("/static/../requirements.txt").status_code == 404
    assert client.get("/static/%2e%2e/%2e%2e/config.yaml").status_code == 404


def test_openapi_documents_unavailability(client):
    schema = client.get("/openapi.json").json()
    assert "503" in schema["paths"]["/api/predict"]["post"]["responses"]
    assert "PredictionRequest" in schema["components"]["schemas"]


def test_missing_artifact_path_never_imports_ml_or_trains():
    script = '''
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'src', 'joblib', 'sklearn', 'shap', 'lime'}:
        raise AssertionError('Missing artifacts must not import ML: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from fastapi.testclient import TestClient
from webapp.backend.main import create_app
from tempfile import TemporaryDirectory
from pathlib import Path
with TemporaryDirectory() as directory, TestClient(create_app(Path(directory) / "absent.joblib")) as client:
    assert client.get('/api/health').status_code == 200
    response = client.post('/api/predict', json={
        'available_at_purchase': True, 'customer': {'kind': 'new'}, 'purchase': {
            'purchase_date': '2025-06-02', 'amount_paid': 1250, 'line_count': 8},
        'history': {'source': 'none'}})
    assert response.status_code == 503
'''
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[2], timeout=30)
    assert result.returncode == 0, result.stderr


def test_schema_does_not_add_browser_generated_features(client, purchase):
    original = deepcopy(purchase)
    client.post("/api/predict", json=purchase)
    assert purchase == original
