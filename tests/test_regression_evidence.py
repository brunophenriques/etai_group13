"""Verify portable aggregate evidence against its recorded source fingerprints."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'scientific_evidence' / 'regression'


def test_exact_aggregate_copies_and_projected_source_provenance():
    provenance = json.loads((EVIDENCE / 'source_provenance.json').read_text(encoding='utf-8'))
    for name in ('historical_model_comparison.txt', 'historical_2024_summary.txt',
                 'phase8j_manifest.json', 'phase9h_verification.json'):
        assert sha256((EVIDENCE / name).read_bytes()).hexdigest() == provenance['source_sha256'][name]
    nested = json.loads((EVIDENCE / 'corrected_nested_aggregate.json').read_text(encoding='utf-8'))
    for name, fingerprint in nested['source_sha256'].items():
        assert provenance['source_sha256'][name] == fingerprint
    assert [fold['year'] for fold in nested['outer_folds']] == [2021, 2022, 2023]
    assert sum(fold['validation_rows'] for fold in nested['outer_folds']) == 1144
    assert nested['kind'].startswith('curated aggregate')


def test_shap_evidence_contains_aggregates_not_private_background():
    summary = json.loads((EVIDENCE / 'shap_aggregate.json').read_text(encoding='utf-8'))
    assert summary['private_source_sha256'] == '0cd759072d55a7b302e70ca7ccb6a777e4eee7c62bbcc47c5051d3b3408b10d9'
    assert summary['cohort']['rows'] == 2997
    assert len(summary['top_three_mean_absolute_group_shap_eur']) == 3
    assert 'reference_means' not in summary and 'customer_id' not in summary
