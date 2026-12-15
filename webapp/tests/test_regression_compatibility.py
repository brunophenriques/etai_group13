import hashlib,io
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.regression_cleaning import clean_invalid_values
from src.data_loader import load_config

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = ROOT / "etai_group13_regression_audit/phase8j_candidate/regression_candidate.joblib"
HASH = "5bf21c88d91bd653dd54dd1f8322a19b232c11cddc65e0ed7f14c61d4ff6ce95"


def test_invalid_cleaning_is_task_specific():
    cfg = load_config()
    legacy = pd.DataFrame({"value": [1.]})
    # Classification dispatch does not require the regression configuration.
    from src.imputation import ImputationPreprocessor
    assert "invalid_values" not in cfg["preprocessing"]
    assert getattr(ImputationPreprocessor(cfg, "classification"), "task") == "classification"
    assert clean_invalid_values(legacy, {"preprocessing": {"invalid_values": {"apply_to_tasks": ["regression"]}}}, "classification").equals(legacy)
    config = {"preprocessing": {"invalid_values": {"apply_to_tasks": ["regression"],
              "add_correction_indicator": True, "rules": [{"column": "value", "min_value": 0}]}}}
    result = clean_invalid_values(pd.DataFrame({"value": [-1., 2.]}), config, "regression")
    assert result.value.isna().tolist() == [True, False]


def test_verified_regression_candidate_preserves_audit_predictions():
    if not ARTIFACT.exists():
        pytest.skip("Verified audit candidate is not provisioned")
    payload = ARTIFACT.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == HASH
    model = joblib.load(io.BytesIO(payload))
    pp = model.preprocessor
    df = pd.DataFrame({col: [0., 0.] for col in pp.feature_columns_})
    for col in pp.categorical_:
        df[col] = ["Unknown", "Unknown"]
    df["purchase_date"] = pd.Timestamp("2025-05-24")
    df["customer_id"] = [-900001, -900002]
    df["prior_purchase_count"] = [0., 2.]
    df["prior_total_spend"] = [0., 100.]
    df["prior_mean_purchase_value"] = [np.nan, 50.]
    df["prior_min_purchase_value"] = [np.nan, 40.]
    df["prior_max_purchase_value"] = [np.nan, 60.]
    df["prior_std_purchase_value"] = [np.nan, 10.]
    df["prior_mean_gap_days"] = [np.nan, 30.]
    df["prior_std_gap_days"] = [np.nan, np.nan]
    df["days_since_previous_purchase"] = [np.nan, 20.]
    df["customer_tenure_days"] = [0., 100.]
    df.index = [27, 13]
    transformed = model.features.transform(df)
    assert transformed.index.equals(df.index)
    assert list(transformed.columns) == list(model.model.feature_names_in_) == model.selected_features_
    assert len(model.selected_features_) == 34
    assert len(model.features.numeric.features_) == 22
    prediction = model.predict(df)
    np.testing.assert_allclose(prediction, [498.42252956419816, 438.3670267488204], rtol=0, atol=1e-10)
    np.testing.assert_allclose(prediction[::-1], model.predict(df.iloc[::-1]), rtol=0, atol=1e-10)
    for i in range(len(df)):
        np.testing.assert_allclose(prediction[i:i+1], model.predict(df.iloc[[i]]), rtol=0, atol=1e-10)
    assert np.isfinite(prediction).all() and (prediction >= 0).all()
    assert hashlib.sha256(ARTIFACT.read_bytes()).hexdigest() == HASH
