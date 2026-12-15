import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from webapp.backend.main import create_app
from webapp.backend.regression_explanations import build_reference, TOLERANCE
from webapp.backend.schemas import PredictionRequest


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as instance:
        yield instance


def test_reference_and_global_are_reproducible(client):
    service = client.app.state.regression_explanations
    assert service.available
    rebuilt = build_reference(service.regression)
    assert rebuilt == service.payload
    result = client.get('/api/explain/regression/global')
    assert result.status_code == 200
    assert result.json()['cohort']['rows'] == 2997
    assert len(result.json()['global_importance_eur']) == 34


def test_local_reconstruction_batch_and_prediction(client):
    baseline = json.loads(Path('phase9b_baseline.json').read_text())
    classifier = client.app.state.classifier
    service = client.app.state.regression_explanations
    import pandas as pd
    frames = [classifier.raw_frame(PredictionRequest(**baseline[name]['request']))[0] for name in ('new', 'returning')]
    batch = service.explain_frame(pd.concat(frames, ignore_index=True))
    for frame, explanation in zip(frames, batch):
        single = service.explain_frame(frame)[0]
        for field in ('baseline_eur', 'raw_prediction_eur', 'conditional_spend_90d'):
            assert single[field] == pytest.approx(explanation[field], abs=TOLERANCE)
        assert single['groups'] == pytest.approx(explanation['groups'], abs=TOLERANCE)
        assert [x['contribution_eur'] for x in single['contributions']] == pytest.approx(
            [x['contribution_eur'] for x in explanation['contributions']], abs=TOLERANCE)
        assert abs(explanation['baseline_eur'] + sum(x['contribution_eur'] for x in explanation['contributions']) - explanation['raw_prediction_eur']) < TOLERANCE
        assert abs(explanation['raw_prediction_eur'] + explanation['clipping_adjustment_eur'] - explanation['conditional_spend_90d']) < TOLERANCE
        assert explanation['conditional_spend_90d'] == pytest.approx(float(service.regression.predict(frame)[0]), abs=TOLERANCE)
        assert [x['feature'] for x in explanation['contributions']] == service.payload['selected_features']
        assert explanation['currency'] == 'EUR'


def test_api_gate_and_missing_reference(client, tmp_path):
    baseline = json.loads(Path('phase9b_baseline.json').read_text())
    for name in ('new', 'returning'):
        request = baseline[name]['request']
        combined = client.post('/api/predict/combined', json=request).json()
        explained = client.post('/api/explain/regression', json=request).json()
        assert explained['classification'] == combined['classification']
        assert explained['status'] == combined['regression']['status']
        if explained['status'] == 'available':
            assert explained['explanation']['conditional_spend_90d'] == pytest.approx(combined['regression']['conditional_spend_90d'], abs=TOLERANCE)
        else:
            assert explained['explanation'] is None
    with TestClient(create_app(regression_reference_path=tmp_path / 'missing')) as missing:
        assert missing.get('/api/explain/regression/global').status_code == 503
        caps = missing.get('/api/capabilities').json()
        assert caps['classification']['status'] == 'available'
        assert caps['regression']['status'] == 'available'
        assert caps['explainability']['regression_local']['status'] == 'unavailable'
        assert caps['explainability']['regression_global']['status'] == 'unavailable'
        for name in ('new', 'returning'):
            response = missing.post('/api/explain/regression', json=baseline[name]['request']).json()
            assert response['status'] == ('unavailable' if response['classification']['decision'] else 'not_applicable')
            assert response['explanation'] is None


def test_tampered_reference_is_rejected(client, tmp_path):
    source = client.app.state.regression_explanations.path
    bad = tmp_path / 'bad.json'
    bad.write_bytes(source.read_bytes() + b' ')
    with TestClient(create_app(regression_reference_path=bad)) as other:
        assert other.get('/api/explain/regression/global').status_code == 503


def test_missing_regression_preserves_classification(tmp_path):
    baseline = json.loads(Path('phase9b_baseline.json').read_text())
    with TestClient(create_app(regression_path=tmp_path / 'missing')) as client:
        caps = client.get('/api/capabilities').json()
        assert caps['classification']['status'] == 'available'
        assert caps['regression']['status'] == 'unavailable'
        assert caps['explainability']['regression_local']['status'] == 'unavailable'
        for name in ('new', 'returning'):
            request = baseline[name]['request']
            result = client.post('/api/explain/regression', json=request).json()
            assert result['classification'] == baseline[name]['prediction']['classification']
            assert result['status'] == ('unavailable' if result['classification']['decision'] else 'not_applicable')
            assert result['explanation'] is None
        assert client.get('/api/explain/classification/global').status_code == 200
