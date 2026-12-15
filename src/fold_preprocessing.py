"""Stage 05 - Engineering and fitted numeric preparation.

Runs after stage 04 inside each training portion, including RFECV inner fits.

Engineer predictors and retain training-fitted numeric preparation state.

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
    """Resolve enabled engineered names while preserving configured order.

    Parameters:
        config: Configuration containing the feature-engineering master switch and
            features.

    Returns:
        list[str]: Enabled names, or an empty list when disabled.

    Notes:
        Boolean mappings must contain actual booleans. Legacy lists remain supported;
        formula-name validation occurs during generation.
    """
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
    """Calculate nonnegative calendar distance to the next annual event.

    Parameters:
        dates: Purchase-date values convertible to a pandas datetime Series.
        event: Internal event key: easter, christmas, or black_friday.

    Returns:
        Series: Days to the next occurrence, retaining missing dates.

    Notes:
        Normalizes time-of-day, includes the event day as zero, and advances to next
        year after the event. Uses known calendar facts, not future observed behavior.
    """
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
    """Derive only the configured features from prepared predictors.

    Parameters:
        df: Imputed transaction frame with inputs required by the enabled formulas.
        config: Feature-engineering switch and selected names.

    Returns:
        DataFrame: Copy with requested formulas; infinite engineered values become
        NaN.

    Notes:
        Zero/invalid denominators remain missing rather than inventing ratios.
        Training-fitted replacement belongs to NumericFeaturePreprocessor, not this
        row-wise calculation.
    """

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
    """Expose the preserved engineering API used by fold preparation.

    Parameters:
        df: Prepared predictor DataFrame.
        config: Feature-engineering configuration.

    Returns:
        DataFrame: Result of add_engineered_features.

    Notes:
        Retains the existing callable without introducing a second implementation.
    """
    return add_engineered_features(df, config)


class NumericFeaturePreprocessor:
    """Keep engineering formulas and their training-only replacement state together.

    Parameters:
        config: Configuration copied for fitted imputation and engineering.
        task: Optional task identifier passed through to the imputation interface.

    Attributes:
        preprocessor: Fitted ImputationPreprocessor. features_: Configured engineered
        names. medians_: Training replacement values, with zero for empty engineered
        columns.

    Notes:
        Both tasks fit this stage on the supplied training predictors before
        supervised eligibility filtering.
    """

    def __init__(self, config, task=None):
        self.config = deepcopy(config)
        self.task = task

    def _engineer(self, prepared):
        """Evaluate formulas without fitting their missing-value replacements.

        Parameters:
            prepared: Frame returned by the fitted imputer.

        Returns:
            DataFrame: Engineered predictors with nonfinite enabled features changed to
            NaN.

        Notes:
            Requires features_ initialized by fit; the separate fit/transform lifecycle
            prevents query-fitted medians.
        """
        if self.task == "regression":
            from src.regression_feature_engineering import add_engineered_features
            result = add_engineered_features(prepared, self.config, task="regression")
        else:
            result = apply_configured_feature_engineering(prepared, self.config)
        if self.features_:
            result[self.features_] = result[self.features_].replace(
                [np.inf, -np.inf], np.nan
            )
        return result

    def fit(self, train):
        """Fit imputation and engineered-feature medians on training rows.

        Parameters:
            train: Raw training frame containing the configured predictor schema.

        Returns:
            NumericFeaturePreprocessor: This fitted instance.

        Notes:
            Fits replacement medians after imputation and formula evaluation; does not
            filter to regression returners at this stage.
        """
        self.preprocessor = ImputationPreprocessor(self.config, self.task).fit(train)
        if self.task == "regression":
            from src.regression_feature_engineering import configured_engineered_features as regression_features
            self.features_ = regression_features(self.config, task="regression")
        else:
            self.features_ = configured_engineered_features(self.config)
        prepared = self._engineer(self.preprocessor.transform(train))
        self.medians_ = prepared[self.features_].median().fillna(0.0)
        return self

    def transform(self, frame):
        """Prepare queries using saved imputation and engineering replacements.

        Parameters:
            frame: Raw rows matching the training predictor schema; labels are
                unnecessary.

        Returns:
            DataFrame: Prepared rows with original indices and fitted engineered
            replacements.

        Notes:
            Never recomputes medians from query rows; transform requires a fitted
            instance.
        """
        prepared = self._engineer(self.preprocessor.transform(frame))
        if self.features_:
            prepared[self.features_] = prepared[self.features_].fillna(self.medians_)
        return prepared


def prepare_numeric_fold(train_fold, val_fold, config, task=None):
    """Prepare one train/validation pair with shared training-fitted state.

    Parameters:
        train_fold: Raw training rows.
        val_fold: Raw validation/query rows.
        config: Imputation and engineering configuration.
        task: Optional task passed to NumericFeaturePreprocessor.

    Returns:
        tuple: Prepared train, prepared validation, and fitted-state dictionary.

    Notes:
        State contains __preprocessor__ and __numeric_features__, plus
        __feature_engineering_medians__ when enabled. Despite its legacy name this
        also prepares categories; it does not encode or scale them.
    """
    fitted = NumericFeaturePreprocessor(config, task).fit(train_fold)
    state = {"__preprocessor__": fitted.preprocessor,
             "__numeric_features__": fitted}
    if fitted.features_:
        state["__feature_engineering_medians__"] = fitted.medians_
    return fitted.transform(train_fold), fitted.transform(val_fold), state
