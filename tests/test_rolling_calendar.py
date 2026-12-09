"""Boundary cases that matter for calendar distances and zero-count averages."""

import numpy as np
import pandas as pd
import pytest
from copy import deepcopy

from src.data_loader import load_config
from src.feature_engineering import (
    _days_until_event, add_engineered_features, configured_engineered_features,
)
from src.fold_preprocessing import NumericFeaturePreprocessor


def test_calendar_boundaries():
    cases = {
        "easter": (["2023-04-08", "2023-04-09", "2023-04-10", "2024-03-31"], [1, 0, 356, 0]),
        "christmas": (["2023-12-24", "2023-12-25", "2023-12-26"], [1, 0, 365]),
        "black_friday": (["2023-11-23", "2023-11-24", "2023-11-25", "2024-11-29"], [1, 0, 370, 0]),
    }
    for event, (dates, expected) in cases.items():
        assert _days_until_event(pd.Series(dates), event).tolist() == expected
    assert pd.isna(_days_until_event(pd.Series([None, "2023-12-25"]), "christmas").iloc[0])
    assert _days_until_event(pd.Series([None]), "easter").isna().all()
    assert _days_until_event(pd.Series(["2023-11-24 23:59:00"]), "black_friday").iloc[0] == 0


def test_average_missingness_and_independent_ratio():
    config = load_config()
    selected = ["avg_purchase_value_ratio", "avg_purchase_value_90d", "avg_purchase_value_365d"]
    config["preprocessing"]["feature_engineering"]["features"] = selected
    frame = pd.DataFrame({
        "prior_purchase_count": [0, 1, 2], "prior_total_spend": [0, 100, 200],
        "spend_90d": [0, 100, 0], "purchase_count_90d": [0, 2, 1],
        "spend_365d": [0, 200, 0], "purchase_count_365d": [0, 8, 2],
    })
    result = add_engineered_features(frame, config)
    assert result.loc[0, selected].isna().all()
    assert result.loc[1, selected].tolist() == [2, 50, 25]
    assert result.loc[2, "avg_purchase_value_90d"] == 0
    assert np.isnan(result.loc[2, "avg_purchase_value_ratio"])
    assert not set(selected).intersection(frame.columns)


@pytest.mark.parametrize("mode", ["individual", "all_features", "master"])
def test_switches_control_generation_and_fold_imputation(mode):
    from src.data_loader import load_development_data
    from src.preprocessing import prepare_rows

    config = load_config()
    settings = config["preprocessing"]["feature_engineering"]
    settings["features"]["days_until_christmas"] = True
    original = configured_engineered_features(config)
    if mode == "individual":
        settings["features"]["days_until_christmas"] = False
        disabled = ["days_until_christmas"]
    elif mode == "all_features":
        settings["features"] = dict.fromkeys(original, False)
        disabled = original
    else:
        settings["enabled"] = False
        disabled = original
    train = prepare_rows(load_development_data(config), config).iloc[:200]
    fitted = NumericFeaturePreprocessor(config).fit(train)
    transformed = fitted.transform(train)
    assert not set(disabled).intersection(transformed.columns)
    assert not set(disabled).intersection(fitted.medians_.index)
    assert fitted.features_ == configured_engineered_features(config)
    assert set(fitted.features_).issubset(transformed.columns)


def test_boolean_switches_preserve_previous_feature_values():
    from src.data_loader import load_development_data
    from src.preprocessing import prepare_rows

    config = load_config()
    legacy = deepcopy(config)
    legacy["preprocessing"]["feature_engineering"]["features"] = configured_engineered_features(config)
    train = prepare_rows(load_development_data(config), config).iloc[:200]
    current = NumericFeaturePreprocessor(config).fit(train).transform(train)
    previous = NumericFeaturePreprocessor(legacy).fit(train).transform(train)
    pd.testing.assert_frame_equal(current, previous)


def test_switches_require_yaml_booleans():
    config = load_config()
    config["preprocessing"]["feature_engineering"]["features"]["days_until_easter"] = "false"
    with pytest.raises(ValueError, match="true or false"):
        configured_engineered_features(config)
