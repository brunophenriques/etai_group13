"""Inflated prior_mean_purchase_value (mean above the historical maximum) is fixed for regression only."""

import numpy as np
import pandas as pd

from src.data_loader import load_config
from src.preprocessing import clean_invalid_values, recover_historical_mean


def _frame():
    return pd.DataFrame({
        "prior_purchase_count": [9.0, 4.0, 3.0, 5.0],
        "prior_total_spend": [11589.6, 727.5, 300.0, 500.0],
        "prior_mean_purchase_value": [13325.8, 181.875, -100.0, 1e9],
        "prior_max_purchase_value": [3349.7, 334.6, 150.0, 200.0],
        "days_since_previous_purchase": [10.0, 20.0, 30.0, 40.0],
        "spend_365d": [100.0, 100.0, 100.0, 100.0],
    })


def test_regression_replaces_inflated_negative_and_sentinel_means():
    config = load_config()
    cleaned = clean_invalid_values(_frame(), config, "regression")
    assert cleaned["prior_mean_purchase_value"].isna().tolist() == [True, False, True, True]
    assert cleaned["prior_mean_purchase_value_was_corrected"].tolist() == [1, 0, 1, 1]
    recovered = recover_historical_mean(cleaned, config)
    expected = recovered["prior_total_spend"] / recovered["prior_purchase_count"]
    assert np.allclose(recovered["prior_mean_purchase_value"], expected)


def test_classification_is_not_changed():
    config = load_config()
    frame = _frame()
    pd.testing.assert_frame_equal(clean_invalid_values(frame, config, "classification"), frame)
