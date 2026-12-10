"""Engineer predictors and retain training-fitted numeric preparation state.

Feature formulas (developed by Joana) are deterministic. NumericFeaturePreprocessor
fits imputation and replacement medians only on the supplied training portion;
prepare_numeric_fold reuses that state for validation, including inside RFECV.
"""

from copy import deepcopy

import numpy as np
import pandas as pd
from dateutil.easter import easter

from src.imputation import ImputationPreprocessor


def configured_engineered_features(config):
    """Resolve boolean feature switches, retaining legacy list configurations."""
    settings = config["preprocessing"].get("feature_engineering", {})
    if not settings.get("enabled", False):
        return []
    features = settings["features"]
    if isinstance(features, dict):
        if any(type(enabled) is not bool for enabled in features.values()):
            raise ValueError("Engineered feature switches must be true or false.")
        return [name for name, enabled in features.items() if enabled]
    return list(features)


def _days_until_event(dates, event):
    """Calendar days to the next occurrence, including today (distance zero)."""
    dates = pd.to_datetime(dates, errors="raise").dt.normalize()

    def occurrence(year):
        if event == "easter":
            return pd.Timestamp(easter(year))
        if event == "christmas":
            return pd.Timestamp(year=year, month=12, day=25)
        # Black Friday follows the fourth Thursday of November.
        november = pd.Timestamp(year=year, month=11, day=1)
        return november + pd.Timedelta(days=(3 - november.dayofweek) % 7 + 22)

    years = dates.dt.year
    calendar = {int(year): occurrence(int(year)) for year in years.dropna().unique()}
    upcoming = pd.to_datetime(years.map(calendar))
    passed = upcoming.lt(dates)
    if passed.any():
        upcoming.loc[passed] = pd.to_datetime(years.loc[passed].map(
            {int(year): occurrence(int(year) + 1) for year in years.loc[passed].unique()}
        ))
    return (upcoming - dates).dt.days


def add_engineered_features(df, config):
    """Create only the features enabled in config.yaml."""

    settings = config["preprocessing"].get("feature_engineering", {})

    if not settings.get("enabled", False):
        return df.copy()

    selected = configured_engineered_features(config)
    if not selected:
        return df.copy()
    data = df.copy()

    # Historical average purchase value
    count = data["prior_purchase_count"].where(
        data["prior_purchase_count"] > 0
    )

    mean_value = (
        data["prior_total_spend"] / count
    ).where(lambda x: x > 0)

    # Feature formulas
    formulas = {
        "avg_purchase_value_90d": lambda: (
            data["spend_90d"] / data["purchase_count_90d"].where(data["purchase_count_90d"] > 0)
        ),
        "avg_purchase_value_365d": lambda: (
            data["spend_365d"] / data["purchase_count_365d"].where(data["purchase_count_365d"] > 0)
        ),
        "avg_purchase_value_ratio": lambda: (
            formulas["avg_purchase_value_90d"]()
            / formulas["avg_purchase_value_365d"]().where(lambda values: values > 0)
        ),
        "days_until_easter": lambda: _days_until_event(
            data[config["preprocessing"]["date_features"]["source_column"]], "easter"
        ),
        "days_until_christmas": lambda: _days_until_event(
            data[config["preprocessing"]["date_features"]["source_column"]], "christmas"
        ),
        "days_until_black_friday": lambda: _days_until_event(
            data[config["preprocessing"]["date_features"]["source_column"]], "black_friday"
        ),
        "recency_ratio": lambda: (
            data["days_since_previous_purchase"]
            / data["prior_mean_gap_days"].where(
                data["prior_mean_gap_days"] > 0
            )
        ),

        "purchases_per_year": lambda: (
            data["prior_purchase_count"]
            / (data["customer_tenure_days"].clip(lower=30) / 365)
        ),

        "value_vs_usual": lambda: (
            data["Total a Pagar"] / mean_value
        ),

        "recent_count_share": lambda: (
            data["purchase_count_90d"]
            / data["purchase_count_365d"].where(
                data["purchase_count_365d"] > 0
            )
        ),

        "discount_pct": lambda: (
            data["Total Desc_ Linha"]
            / data["Total Bruto"].where(
                data["Total Bruto"] > 0
            )
        ),

        "value_per_line": lambda: (
            data["Total Liquido"]
            / data["N_ Detalhes"].where(
                data["N_ Detalhes"] > 0
            )
        ),

        "value_cv": lambda: (
            data["prior_std_purchase_value"] / mean_value
        ),
    }

    # Validate config
    unknown = set(selected) - set(formulas)

    if unknown:
        raise ValueError(
            f"Unknown engineered features in config.yaml: {unknown}"
        )

    # Create only configured features
    for feature in selected:
        data[feature] = formulas[feature]()

    # Replace infinite values with NaN
    data[selected] = data[selected].replace(
        [np.inf, -np.inf], np.nan
    )

    return data


def apply_configured_feature_engineering(df, config):
    """Compatibility wrapper for the existing fold preprocessing."""
    return add_engineered_features(df, config)


class NumericFeaturePreprocessor:
    """Retain training-only imputation and engineered-feature replacement state."""

    def __init__(self, config, task=None):
        self.config = deepcopy(config)
        self.task = task

    def _engineer(self, prepared):
        result = apply_configured_feature_engineering(prepared, self.config)
        if self.features_:
            result[self.features_] = result[self.features_].replace(
                [np.inf, -np.inf], np.nan
            )
        return result

    def fit(self, train):
        self.preprocessor = ImputationPreprocessor(self.config, self.task).fit(train)
        self.features_ = configured_engineered_features(self.config)
        prepared = self._engineer(self.preprocessor.transform(train))
        self.medians_ = prepared[self.features_].median().fillna(0.0)
        return self

    def transform(self, frame):
        prepared = self._engineer(self.preprocessor.transform(frame))
        if self.features_:
            prepared[self.features_] = prepared[self.features_].fillna(self.medians_)
        return prepared


def prepare_numeric_fold(train_fold, val_fold, config, task=None):
    """Fit on training rows only and reuse the complete state for validation."""
    fitted = NumericFeaturePreprocessor(config, task).fit(train_fold)
    state = {"__preprocessor__": fitted.preprocessor,
             "__numeric_features__": fitted}
    if fitted.features_:
        state["__feature_engineering_medians__"] = fitted.medians_
    return fitted.transform(train_fold), fitted.transform(val_fold), state
