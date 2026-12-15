
"""Feature Engineering — ETAI Group 13.

Features developed by Joana.
Configuration is read from config.yaml.
"""

import numpy as np
import pandas as pd
from dateutil.easter import easter


def _enabled_features(features):
    """Names switched on in a feature block (dict of booleans or legacy list)."""
    if isinstance(features, dict):
        if any(type(enabled) is not bool for enabled in features.values()):
            raise ValueError("Engineered feature switches must be true or false.")
        return [name for name, enabled in features.items() if enabled]
    return list(features)


def configured_engineered_features(config, task=None):
    """Resolve boolean feature switches, retaining legacy list configurations.

    ``features`` are used by every task; ``regression_features`` are added
    only when ``task`` is "regression".
    """
    settings = config["preprocessing"].get("feature_engineering", {})
    if not settings.get("enabled", False):
        return []
    selected = _enabled_features(settings["features"])
    if task == "regression":
        selected += _enabled_features(settings.get("regression_features", {}))
    return selected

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
        return november + pd.Timedelta(days=(3 - november.day_of_week) % 7 + 22)

    years = dates.dt.year
    calendar = {int(year): occurrence(int(year)) for year in years.dropna().unique()}
    upcoming = pd.to_datetime(years.map(calendar))
    passed = upcoming.lt(dates)
    if passed.any():
        upcoming.loc[passed] = pd.to_datetime(years.loc[passed].map(
            {int(year): occurrence(int(year) + 1) for year in years.loc[passed].unique()}
        ))
    return (upcoming - dates).dt.days


def add_engineered_features(df, config, task=None):
    """Create only the features enabled in config.yaml for the given task."""

    settings = config["preprocessing"].get("feature_engineering", {})

    if not settings.get("enabled", False):
        return df.copy()

    selected = configured_engineered_features(config, task)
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

    # Helpers for the regression features (computed only when a formula needs them)
    history_mean = data["prior_total_spend"] / count

    def mean_gap():
        return data["prior_mean_gap_days"].where(data["prior_mean_gap_days"] > 0)

    def tenure_years():
        return data["customer_tenure_days"].clip(lower=30) / 365

    def avg_value_365d():
        return data["spend_365d"] / data["purchase_count_365d"].where(
            data["purchase_count_365d"] > 0
        )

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

         # Regression features
        "expected_spend_90d": lambda: (
            90 / mean_gap().clip(lower=7) * history_mean
        ),
        "spend_per_year": lambda: (
            data["prior_total_spend"] / tenure_years()
        ),
        "recent_count_x_value": lambda: (
            data["purchase_count_90d"] * avg_value_365d()
        ),
        "max_vs_mean": lambda: (
            data["prior_max_purchase_value"] / mean_value
        ),
        "min_vs_mean": lambda: (
            data["prior_min_purchase_value"] / mean_value
        ),
        "spend_trend": lambda: (
            data["spend_90d"]
            / (data["spend_365d"] / 4).where(data["spend_365d"] > 0)
        ),
        "recent_spend_share": lambda: (
            data["spend_90d"]
            / data["prior_total_spend"].where(data["prior_total_spend"] > 0)
        ),
        "margin_pct": lambda: (
            (data["Total Liquido"] - data["Custo"])
            / data["Total Liquido"].where(data["Total Liquido"] > 0)
        ),
        "gap_cv": lambda: (
            data["prior_std_gap_days"] / mean_gap()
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


def apply_configured_feature_engineering(df, config, task=None):
    """Compatibility wrapper for the existing fold preprocessing."""
    return add_engineered_features(df, config, task)
