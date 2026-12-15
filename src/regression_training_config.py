"""Load and validate the isolated audited Regression training profile."""
from pathlib import Path
import yaml

from src.data_loader import PROJECT_ROOT

PROFILE = PROJECT_ROOT / "regression_training.yaml"


def load_regression_config():
    with PROFILE.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    try:
        required = config["preprocessing"]["invalid_values"]
    except KeyError as error:
        raise ValueError("Regression invalid_values policy is required") from error
    expected_policy = {
        "apply_to_tasks": ["regression"],
        "add_correction_indicator": True,
        "rules": [
            {"column": "days_since_previous_purchase", "min_value": 0},
            {"column": "prior_mean_purchase_value", "min_value": 0,
             "sentinel_values": [1000000000], "max_column": "prior_max_purchase_value"},
            {"column": "spend_365d", "max_column": "prior_total_spend"},
        ],
    }
    if (required != expected_policy
            or config["validation"]["target_horizon_days"] != 90
            or config["regression_tuning"]["outer_cv_years"] != [2021, 2022, 2023]
            or config["validation"]["holdout_year"] != 2024):
        raise ValueError("Invalid audited Regression training profile")
    return config
