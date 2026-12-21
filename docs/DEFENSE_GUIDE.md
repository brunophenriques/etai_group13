# Defense guide: project navigation

This guide follows the pipeline from data to application. Each section shows real code, explains what enters and leaves the stage, and links to the full implementation and evidence. The [historical guide](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/docs/DEFENSE_GUIDE.md) records the earlier technical audit.

## Related Source Files

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [data_loader.py](../src/data_loader.py) | Load configuration and development data | `load_config`, `load_development_data` |
| [validation.py](../src/validation.py) | Create temporal splits and inner folds | `temporal_split`, `make_inner_folds` |
| [imputation.py](../src/imputation.py) | Fit imputation and the task pipeline | `ImputationPreprocessor`, `TaskPipeline` |
| [pipeline_preprocessing.py](../src/pipeline_preprocessing.py) | Fit and reuse task-specific features | `FittedTaskFeatures` |
| [tune_models.py](../src/tune_models.py) | Tune classifiers and decision thresholds | `search_parameters`, `optimize_threshold` |
| [tune_regression.py](../src/tune_regression.py) | Run corrected temporal Regression tuning | `prepare_inner_folds`, `nested_evaluation` |
| [combined.py](../webapp/backend/combined.py) | Gate conditional spending with Classification | `combined_prediction` |
| [regression_explanations.py](../webapp/backend/regression_explanations.py) | Check and serve Regression SHAP | `checked_explanations`, `RegressionExplanationService` |

## Contents

- [1. Find a topic](#1-find-a-topic)
- [2. Load development data](#2-load-development-data)
- [3. Clean and prepare dates](#3-clean-and-prepare-dates)
- [4. Split chronologically](#4-split-chronologically)
- [5. Recover and impute missing values](#5-recover-and-impute-missing-values)
- [6. Engineer numerical features](#6-engineer-numerical-features)
- [7. Encode categories and scale numbers](#7-encode-categories-and-scale-numbers)
- [8. Optionally add an anomaly score](#8-optionally-add-an-anomaly-score)
- [9. Run feature selectors](#9-run-feature-selectors)
- [10. Combine selector votes](#10-combine-selector-votes)
- [11. Fit the shared model pipeline](#11-fit-the-shared-model-pipeline)
- [12. Prepare corrected Regression folds](#12-prepare-corrected-regression-folds)
- [13. Search model parameters](#13-search-model-parameters)
- [14. Optimize the classification threshold](#14-optimize-the-classification-threshold)
- [15. Calculate evaluation metrics](#15-calculate-evaluation-metrics)
- [16. Persist the final classifier](#16-persist-the-final-classifier)
- [17. Serve conditional predictions](#17-serve-conditional-predictions)
- [18. Explain the Regression prediction](#18-explain-the-regression-prediction)
- [19. Results at a glance](#19-results-at-a-glance)
- [20. Defense questions](#20-questions-a-professor-may-ask)
- [21. Document status](#21-document-status)

## 1. Find a topic

| Topic | What to explain | Detailed source |
| --- | --- | --- |
| Data and exploratory analysis | Targets, missingness, purchase history and limitations | [EDA findings](eda_findings.md) |
| Missing data | Recovery from earlier history and training-fitted imputation | [Imputation](imputation.md) |
| Temporal evaluation | Expanding windows, 90-day embargo and drift | [Temporal validation](temporal_validation.md) |
| Features and selection | Engineered variables, selectors and consensus | [Feature engineering and selection](feature_engineering_selection.md) |
| Optional anomaly score | Isolation Forest and LOF experiments | [Anomaly score](anomaly_score.md) |
| Classification | Model comparisons, regularization, thresholds and results | [Classification report](classification.md) |
| Regression | Conditional spending, corrected nested evaluation and candidate | [Regression report](regression.md) |
| Integrated application | Conditional predictions, explanations and live demonstration | [Demonstration guide](DEMONSTRATION_GUIDE.md), [webapp setup](../webapp/README.md) |
| Results and provenance | Saved runs, historical results and limitations | [Results inventory](../results/README.md), [scientific evidence](SCIENTIFIC_EVIDENCE.md) |
| Release and handoff | Artifact provisioning, open checks and distribution | [Release review](RELEASE_CONTENT_REVIEW.md), [submission checklist](SUBMISSION_CHECKLIST.md) |
| Repository map | Modules, experiments and execution paths | [Repository map](README.md) |

## 2. Load development data

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [data_loader.py](../src/data_loader.py) | Load configuration and development data | `load_config`, `load_development_data` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

**What and why.** Read training transactions while keeping the configured holdout out of development.

[View `load_development_data` in the source](../src/data_loader.py#L22-L32)

```python
def load_development_data(config):
    """Load pre-holdout training rows and retain undated rows.

    The config provides the training path, date column and holdout year. This
    function never opens competition test data; prepare_rows handles undated rows.
    """
    date = config["preprocessing"]["date_features"]["source_column"]
    holdout_year = config["validation"]["holdout_year"]
    train = pd.read_csv(PROJECT_ROOT / config["paths"]["train"])
    years = pd.to_datetime(train[date], errors="coerce").dt.year
    return train.loc[years.lt(holdout_year) | years.isna()].copy()
```

The configured date and holdout year define the filter. The function returns earlier rows plus undated rows; the next preparation step handles dates. It does not open the competition test data.

[EDA](eda_findings.md) | [configuration](../config.yaml) | [loader function](../src/data_loader.py)

## 3. Clean and prepare dates

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [preprocessing.py](../src/preprocessing.py) | Prepare dates and recover historical values | `prepare_rows`, `recover_recency` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

**What and why.** Normalize purchase dates before splitting so temporal boundaries use comparable timestamps.

[View `prepare_rows` in the source](../src/preprocessing.py#L18-L44)

```python
def prepare_rows(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Normalize purchase dates before chronological splitting.

    Parameters:
        df: Raw transaction DataFrame.
        config: Preprocessing settings naming the date column and missing-date policy.

    Returns:
        DataFrame: Copy with parsed dates and optionally undated rows removed.

    Notes:
        Learns no statistics, so this preparation is safe before splitting. Inference
        uses the fitted transform path to retain query rows.
    """
    data = df.copy()
    prep_config = config["preprocessing"]
    date_col = prep_config["date_features"]["source_column"]

    data[date_col] = pd.to_datetime(
        data[date_col],
        errors="coerce"
    )

    if prep_config["drop_rows_without_purchase_date"]:
        data = data.dropna(subset=[date_col]).copy()

    return data
```

The function copies the input, parses invalid dates as missing and optionally removes undated rows. It returns prepared rows and learns no statistics. Cleaning and history recovery are applied in later fitted preprocessing.

[Imputation and cleaning](imputation.md) | [date configuration](../config.yaml)

## 4. Split chronologically

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [validation.py](../src/validation.py) | Create temporal splits and inner folds | `temporal_split`, `make_inner_folds` |
| [diagnose_temporal_folds.py](../experiments/diagnose_temporal_folds.py) | Inspect fold composition and drift | `numeric_drift`, `main` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

**What and why.** Evaluate on later purchases while ensuring each training label is mature.

[View `temporal_split` in the source](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/src/validation.py#L18-L84)

```python
def temporal_split(
    df: pd.DataFrame,
    validation_start: str,
    validation_end: str,
    date_column: str = "purchase_date",
    horizon_days: int = 90,
    strategy: str = "expanding_window",
    train_years: int | None = None,
):
    """Separate purchases while excluding labels unavailable at validation start.

    Parameters:
        df: Transaction DataFrame with nonmissing parseable dates and disjoint row
            indices.
        validation_start: Inclusive validation start, convertible to Timestamp.
        validation_end: Inclusive validation end, convertible to Timestamp.
        date_column: Date column to split on.
        horizon_days: Nonnegative target-observation horizon.
        strategy: expanding_window or sliding_window.
        train_years: Positive calendar-year training length required in sliding mode.

    Returns:
        tuple[DataFrame, DataFrame]: Copies of training and validation rows.

    Notes:
        Training requires date + horizon < validation_start, strictly. Sliding adds a
        calendar-year lower bound. Invalid dates/settings and overlapping row indices
        fail rather than weaken the embargo.
    """
    if date_column not in df.columns:
        raise KeyError(f"Missing date column: {date_column}")

    dates = pd.to_datetime(df[date_column], errors="raise")
    if dates.isna().any():
        raise ValueError("Temporal splitting requires non-missing dates.")

    start = pd.Timestamp(validation_start)
    end = pd.Timestamp(validation_end)
    if start > end:
        raise ValueError("validation_start must be <= validation_end")
    if horizon_days < 0:
        raise ValueError("horizon_days must be non-negative")
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Unsupported validation strategy: {strategy}")

    train_mask = dates + pd.Timedelta(days=horizon_days) < start
    if strategy == "sliding_window":
        if isinstance(train_years, bool) or not isinstance(train_years, int) or train_years < 1:
            raise ValueError("sliding_window requires train_years >= 1")
        train_start = start - pd.DateOffset(years=train_years)
        train_mask &= dates >= train_start

    validation_mask = dates.between(start, end, inclusive="both")
    train_df = df.loc[train_mask].copy()
    validation_df = df.loc[validation_mask].copy()

    if not train_df.index.intersection(validation_df.index).empty:
        raise AssertionError("Train and validation rows overlap.")
    if not train_df.empty:
        latest_label_date = (
            pd.to_datetime(train_df[date_column]).max()
            + pd.Timedelta(days=horizon_days)
        )
        if not latest_label_date < start:
            raise AssertionError("Training contains labels unavailable at validation start.")

    return train_df, validation_df
```

The training mask requires purchase date plus the horizon to be strictly before validation starts. An optional sliding window adds a lower bound. Validation rows come from the requested inclusive interval; the code checks that the two sets do not overlap. Inner tuning has its own half-open validation windows.

[Temporal validation and results](temporal_validation.md) | [split settings](../config.yaml)

## 5. Recover and impute missing values

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [imputation.py](../src/imputation.py) | Fit imputation and the task pipeline | `ImputationPreprocessor`, `TaskPipeline` |
| [preprocessing.py](../src/preprocessing.py) | Prepare dates and recover historical values | `prepare_rows`, `recover_recency` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

`ImputationPreprocessor.fit(frame)` learns replacement values from training data so later rows cannot influence them. This is the complete method, shown in consecutive steps. [Open the full method](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/src/imputation.py#L134-L205).

```python
    def fit(self, frame):
        """Learn donor statistics without using either prediction target.

        Parameters:
            frame: Training purchases with required predictors and customer/date columns.

        Returns:
            ImputationPreprocessor: This fitted instance.

        Notes:
            Stores available training history, excludes structural donors, and fits
            optional scaled KNN/BayesianRidge imputation. Completely empty donor columns
            use zero; fit_on must be train_fold_only.
        """
        prep = self.config["preprocessing"]
        if prep["numeric_imputation"]["fit_on"] != "train_fold_only":
            raise ValueError("Imputers must be fitted on train folds only")
        self.date_ = prep["date_features"]["source_column"]
        self.customer_ = self.config["columns"]["customer_id"]
        excluded = set(prep["feature_selection"]["drop_columns"]) | {
            self.date_, self.customer_, self.config["columns"]["classification_target"],
            self.config["columns"]["regression_target"],
        }
        self.feature_columns_ = [c for c in frame if c not in excluded]
        encoding = prep["encoding"]
        self.categorical_ = [c for c in categorical_columns(encoding) if c in self.feature_columns_]
        self.numeric_ = [c for c in self.feature_columns_ if c not in self.categorical_]
        recover = prep["categorical_missing"]["recover_from_customer_history"]
        history_cols = list(dict.fromkeys([self.customer_, self.date_] + recover))
        self.history_ = frame[history_cols].copy().reset_index(drop=True)
        self.history_[self.date_] = pd.to_datetime(self.history_[self.date_], errors="coerce").astype("datetime64[ns]")
        self.history_ = self.history_.dropna(subset=[self.customer_, self.date_])
        self.history_ = self.history_.sort_values(self.date_, kind="stable")
```

The input is a raw training frame. The method checks the training-only policy, removes targets from predictors, separates numerical and categorical columns, and stores dated customer history.

```python
        data = self._deterministic(frame)
        donors = data[self.numeric_].astype(float).replace([np.inf, -np.inf], np.nan)
        for col, mask in structural_masks(data).items():
            donors.loc[mask, col] = np.nan
        self.empty_columns_ = [c for c in self.numeric_ if donors[c].notna().sum() == 0]
        self.medians_ = pd.Series({c: donors[c].median() if c not in self.empty_columns_ else 0.
                                   for c in self.numeric_})
        self.modes_ = {}
        for col in self.categorical_:
            mode = data[col].dropna().astype(str).mode()
            self.modes_[col] = mode.iloc[0] if len(mode) else prep["categorical_missing"]["fallback_value"]
        settings = prep["numeric_imputation"]
        self.strategy_ = settings["strategy"]
        if self.strategy_ not in {"median", "mean", "knn", "iterative"}:
            raise ValueError(f"Unsupported numeric strategy: {self.strategy_}")
        if self.strategy_ == "mean":
            self.medians_ = donors.mean().fillna(0.)
        self.target_columns_ = settings["columns"]
        self.multivariate_columns_ = [c for c in dict.fromkeys(
            self.target_columns_ + settings.get("knn", {}).get("reference_columns", [])
        ) if c not in self.empty_columns_]
```

Deterministic recovery runs first. Structural placeholders are excluded from numeric donors; the method stores medians, categorical modes and the chosen strategy.

```python
        self.imputer_ = None
        if self.strategy_ in {"knn", "iterative"} and self.multivariate_columns_:
            self.scaler_ = RobustScaler()
            values = self.scaler_.fit_transform(donors[self.multivariate_columns_])
            if self.strategy_ == "knn":
                knn = settings.get("knn", {})
                self.imputer_ = KNNImputer(n_neighbors=knn.get("n_neighbors", 5),
                                          weights=knn.get("weights", "distance"),
                                          keep_empty_features=True)
            else:
                opts = settings.get("iterative", {})
                self.imputer_ = IterativeImputer(estimator=BayesianRidge(),
                                                max_iter=opts.get("max_iter", 10),
                                                sample_posterior=False,
                                                random_state=self.config.get("random_state", 42),
                                                keep_empty_features=True)
            self.imputer_.fit(values)
        return self
```

For KNN or iterative imputation, the method fits a scaler and imputer on the eligible donors. It returns the fitted object; `transform` later reuses this state.

[Imputation experiment and settings](imputation.md) | [configuration](../config.yaml)

## 6. Engineer numerical features

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [fold_preprocessing.py](../src/fold_preprocessing.py) | Engineer features and fit numeric preparation | `add_engineered_features`, `NumericFeaturePreprocessor` |
| [regression_feature_engineering.py](../src/regression_feature_engineering.py) | Compute Regression-specific features | `configured_engineered_features`, `add_engineered_features` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

**What and why.** Summarize purchase behavior using quantities and values already available at prediction time.

[View these lines on GitHub](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/src/fold_preprocessing.py#L109-L129)

```python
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
```

The formulas calculate historical and rolling average values; invalid or zero denominators become missing rather than fabricated ratios. The numerical preprocessor computes these features after imputation and fits replacement medians on the training frame.

[Feature engineering and selection](feature_engineering_selection.md) | [numeric fit and transform](../src/fold_preprocessing.py) | [feature settings](../config.yaml)

## 7. Encode categories and scale numbers

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [feature_transformer.py](../src/feature_transformer.py) | Encode categories and scale features | `fit_feature_transformer`, `apply_feature_transformer` |
| [pipeline_preprocessing.py](../src/pipeline_preprocessing.py) | Fit and reuse task-specific features | `FittedTaskFeatures` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

**What and why.** Turn categories into numeric model inputs and apply configured numerical scaling.

[View these lines on GitHub](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/src/feature_transformer.py#L395-L410)

```python
    transformers = []

    if regular_categorical:
        transformers.append((
            "categorical",
            OneHotEncoder(
                handle_unknown=encoding["handle_unknown"],
                drop=(
                    "first"
                    if encoding["drop_first"]
                    else None
                ),
                sparse_output=False,
            ),
            regular_categorical,
        ))
```

For regular categorical columns, the code adds a one-hot encoder with configured unknown-category and dropped-level behavior. Other groups can use rare or frequency encoding; a ColumnTransformer combines them with the numerical scaler and fits the resulting transformer on training data.

[Transformer implementation](../src/feature_transformer.py) | [preprocessing configuration](../config.yaml) | [historical encoding reference](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/docs/DEFENSE_GUIDE.md#8-encoding-and-scaling)

## 8. Optionally add an anomaly score

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [outliers.py](../src/outliers.py) | Build and fit optional anomaly scores | `AnomalyScore`, `build_anomaly_scorer` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

**What and why.** Test whether an extra anomaly score helps without deleting unusual purchases.

[View `build_anomaly_scorer` in the source](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/src/outliers.py#L267-L294)

```python
def build_anomaly_scorer(config, method=None):
    """Construct an unfitted optional detector from configuration.

    Parameters:
        config: Anomaly settings and default seed.
        method: Optional method override, otherwise the configured method.

    Returns:
        AnomalyScore or None: Unfitted transformer, or None for the disabled stage.

    Notes:
        No data are inspected here; fitting remains the caller training-fold
        responsibility.
    """
    settings = anomaly_settings(config)
    method = settings["method"] if method is None else method
    if method not in METHODS:
        raise ValueError(f"Unknown anomaly method: {method}. Options: {list(METHODS)}")
    if method == "none":
        return None
    return AnomalyScore(
        method=method,
        n_estimators=settings["n_estimators"],
        n_neighbors=settings["n_neighbors"],
        columns=settings["columns"],
        exclude_columns=settings["exclude_columns"],
        random_state=config.get("random_state"),
    )
```

The factory checks the configured method. It returns no scorer for `none`; otherwise it constructs an unfitted scorer with configured parameters. The caller fits it on the training fold. The historical comparison did not make it the default.

[Anomaly experiments](anomaly_score.md) | [fold results](../results/outliers_classification/2026-11-27_13-22-15/fold_results.csv) | [settings](../config.yaml)

## 9. Run feature selectors

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [feature_selection.py](../src/feature_selection.py) | Run selectors and apply consensus | `run_feature_selection`, `apply_consensus_selection` |
| [regression_feature_selection.py](../src/regression_feature_selection.py) | Select Regression features and temporal RFECV | `select_rfecv`, `run_feature_selection` |
| [test_feature_selection.py](../tests/test_feature_selection.py) | Check feature-selection contracts | `test_consensus_threshold_two`, `test_temporal_inner_splits_respect_embargo` |

**What and why.** Compare complementary selection methods while retaining temporal order for RFECV.

[View these source lines](../src/feature_selection.py#L492-L519)

```python
    # A temporal ordering is required by RFECV.
    dates = pd.Series(pd.to_datetime(dates), index=X.index)
    order = dates.sort_values(kind="stable").index

    X = X.loc[order]
    y = y.loc[order]
    dates = dates.loc[order]

    if raw_train_fold is not None:
        raw_train_fold = raw_train_fold.loc[order]

    results = pd.DataFrame(index=X.columns)

    if methods["mrmr"]["enabled"]:
        results["mrmr"] = select_mrmr(
            X, y, methods["mrmr"], random_state
        )

    if methods["rfecv"]["enabled"]:
        results["rfecv"] = select_rfecv(
            X,
            y,
            dates,
            raw_train_fold,
            config,
            methods["rfecv"],
            random_state,
        )
```

Rows, targets and dates are ordered together. The enabled mRMR and RFECV methods then produce decisions indexed by feature; the same function also invokes Boruta and L1 when enabled. RFECV has its own temporal subfolds and refits the relevant preparation there.

[Selectors and comparison](feature_engineering_selection.md) | [full selector function](../src/feature_selection.py) | [configuration](../config.yaml)

## 10. Combine selector votes

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [feature_selection.py](../src/feature_selection.py) | Run selectors and apply consensus | `run_feature_selection`, `apply_consensus_selection` |
| [regression_feature_selection.py](../src/regression_feature_selection.py) | Select Regression features and temporal RFECV | `select_rfecv`, `run_feature_selection` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

**What and why.** Combine evidence from the enabled selectors rather than relying on one method.

[View these source lines](../src/feature_selection.py#L556-L571)

```python
    consensus = settings["consensus"]

    if consensus["enabled"]:
        threshold = consensus["rejection_threshold"]

        if not 1 <= threshold <= len(method_columns):
            raise ValueError(
                "Invalid consensus rejection threshold."
            )

        # Tentative decisions are not counted as rejections.
        results["remove_candidate"] = (
            results["rejected_votes"] >= threshold
        )
    else:
        results["remove_candidate"] = False
```

The rejection threshold must be valid for the number of enabled methods. A feature becomes a removal candidate when enough selectors reject it; tentative decisions are not treated as rejections. The selected columns are then applied to training and validation.

[Consensus results](feature_engineering_selection.md) | [consensus CV](../results/consensus_comparison_2026-11-24_18-44-46-681227/consensus_cv.csv)

## 11. Fit the shared model pipeline

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [imputation.py](../src/imputation.py) | Fit imputation and the task pipeline | `ImputationPreprocessor`, `TaskPipeline` |
| [pipeline_preprocessing.py](../src/pipeline_preprocessing.py) | Fit and reuse task-specific features | `FittedTaskFeatures` |
| [models.py](../src/models.py) | Construct configured estimators | `build_models`, `build_regression_models` |

**What and why.** Fit preprocessing, selection and the configured estimator as one reusable pipeline.

[View `fit` in the source](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/src/imputation.py#L442-L475)

```python
    def fit(self, train, *, model_parameters=None):
        # Local imports avoid the imputation/feature-selection dependency cycle.
        """Fit the shared feature lifecycle and configured estimator on eligible rows.

        Parameters:
            train: Raw training purchases containing the task labels and predictors.
            model_parameters: Optional estimator overrides applied after configured
                construction.

        Returns:
            TaskPipeline: This fitted instance.

        Notes:
            Eligibility comes from FittedTaskFeatures. Local imports avoid the
            imputation/selection cycle. Regression target-transform evaluation wrappers
            are not added implicitly.
        """
        from src.pipeline_preprocessing import FittedTaskFeatures
        from src.models import build_models

        self.config["modeling"]["task"] = self.task
        self.features = FittedTaskFeatures(self.config, self.task)
        X = self.features.fit_transform(train)
        # Keep existing public fitted-state attributes available to callers.
        self.preprocessor = self.features.numeric.preprocessor
        self.transformer, self.columns = self.features.transformer, self.features.columns
        self.anomaly = self.features.anomaly
        self.selected_features_ = self.features.selected_features_
        self.model = build_models(self.config)[self.model_name]
        if model_parameters:
            self.model.set_params(**model_parameters)
        target = self.config["columns"][f"{self.task}_target"]
        self.model.fit(X, train.loc[self.features.training_mask_, target])
        return self
```

`FittedTaskFeatures` returns training predictors and records eligible row positions. The model registry constructs the requested estimator, optional parameters are applied, and fitting uses the matching target rows. The fitted pipeline is then reusable for prediction.

[Repository execution paths](README.md#actual-execution-paths) | [model registry](../src/models.py) | [classification settings](../config.yaml) | [regression settings](../regression_training.yaml)

## 12. Prepare corrected Regression folds

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [tune_regression.py](../src/tune_regression.py) | Run corrected temporal Regression tuning | `prepare_inner_folds`, `nested_evaluation` |
| [regression_feature_selection.py](../src/regression_feature_selection.py) | Select Regression features and temporal RFECV | `select_rfecv`, `run_feature_selection` |
| [regression_training.yaml](../regression_training.yaml) | Frozen Regression training settings | Configuration |
| [test_regression_protocol.py](../tests/test_regression_protocol.py) | Check Regression protocol requirements | `test_protocol_stdout_only`, `test_original_2020_subfolds_still_fail` |

**What and why.** Select Regression hyperparameters without letting an inner validation window fit its own preprocessing or supervised selection.

[View `prepare_inner_folds` in the source](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/src/tune_regression.py#L101-L137)

```python
def prepare_inner_folds(config, rows):
    """Keep historical eligible-row boundaries, then fit each raw training portion.

    Numeric state uses all raw rows available at the inner cutoff, matching the
    outer-fit policy. Encoding/selection/model targets use known-spend returners.
    Validation labels are kept separate from predictor transformation.
    """
    classification = config["columns"]["classification_target"]
    target = config["columns"]["regression_target"]
    eligible = rows.loc[rows[classification].eq(1) & rows[target].notna()]
    folds = make_inner_folds(eligible, config)
    if len(folds) < 2:
        raise ValueError("Fewer than two valid inner folds; review hyperparameter_tuning.nested_cv.inner.")
    settings = config["hyperparameter_tuning"]["nested_cv"]["inner"]
    prepared = []
    for fold in folds:
        train, _ = temporal_split(
            rows, fold["validation_start"], fold["validation_end"],
            horizon_days=settings["target_horizon_days"], strategy=settings["strategy"],
            train_years=settings.get("train_years", config["validation"].get(
                "sliding_window", {}).get("train_years")),
        )
        features = FittedTaskFeatures(deepcopy(config), "regression")
        try:
            X_train = features.fit_transform(train)
        except ValueError as error:
            raise ValueError(
                f"Regression inner fold {fold['validation_start']:%Y-%m-%d} to "
                f"{fold['validation_end']:%Y-%m-%d} cannot fit features: {error}"
            ) from error
        validation = fold["val"]
        X_val = features.transform(validation.drop(columns=[classification, target]))
        prepared.append(RegressionInnerFold(
            X_train, train.loc[features.training_mask_, target].copy(),
            X_val, validation[target].copy(),
        ))
    return prepared
```

The code first identifies returners with observed spending and constructs temporal inner folds. For each boundary, it rebuilds the raw historical training portion and fits a new Regression feature pipeline. The remainder of the function transforms validation without its targets and packages both matrices.

[Regression methodology and results](regression.md) | [full fold function](../src/tune_regression.py) | [frozen profile](../regression_training.yaml)

## 13. Search model parameters

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [tune_models.py](../src/tune_models.py) | Tune classifiers and decision thresholds | `search_parameters`, `optimize_threshold` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

**What and why.** Compare candidate configurations using inner-fold performance, rather than choosing parameters from outer validation.

[View these lines on GitHub](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/src/tune_models.py#L540-L563)

```python
        sampler = optuna.samplers.TPESampler(seed=seed)

        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
        )
        if regularization:
            for params in regularization["models"][settings["model"]]["starting_trials"]:
                study.enqueue_trial(params)

        def objective(trial):
            params = suggest_optuna_parameters(
                trial, space
            )
            score = evaluate(params)
            if constrained and not trials[-1]["eligible"]:
                return regularization["train_f1_ceiling"] - trials[-1]["inner_train_f1_max"] - 1
            return score

        study.optimize(
            objective,
            n_trials=settings["optuna"]["n_trials"],
            n_jobs=1,
        )
```

A seeded Optuna sampler proposes parameters. The objective evaluates each candidate on the prepared inner folds; an optional constrained profile can penalize ineligible trials. The selected profile matters: finalist analysis and the earlier constrained run have different selection rules.

[Classification tuning and results](classification.md) | [search implementation](../src/tune_models.py) | [configuration](../config.yaml)

## 14. Optimize the classification threshold

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [tune_models.py](../src/tune_models.py) | Tune classifiers and decision thresholds | `search_parameters`, `optimize_threshold` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

`optimize_threshold` chooses a decision cutoff using inner validation, not outer validation. This is the complete function in three consecutive parts. [Open the full function](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/src/tune_models.py#L706-L798).

```python
def optimize_threshold(
    base_model,
    best_params,
    prepared_folds,
    config,
):
    """Choose a decision threshold using only inner validation predictions.

    Parameters:
        base_model: Classifier template.
        best_params: Parameters already selected by inner search.
        prepared_folds: Inner train/validation feature-label tuples.
        config: Threshold grid, default threshold, and enable/metric settings.

    Returns:
        tuple[float, float]: Selected threshold and mean inner F1; disabled returns
        default and NaN.

    Notes:
        Fits once per fold and reuses probabilities across thresholds. Ties prefer
        closeness to default. Reuses parameter-selection folds, so the returned score
        is a selection score, not unbiased performance.
    """

    settings = config["hyperparameter_tuning"][
        "threshold_optimization"
    ]

    default_threshold = config["modeling"][
        "evaluation"
    ]["classification_threshold"]

    if not settings["enabled"]:
        return float(default_threshold), float("nan")

    if settings["metric"] != "f1":
        raise ValueError("Only F1 threshold tuning is supported.")

    start = float(settings["min_threshold"])
    end = float(settings["max_threshold"])
    step = float(settings["step"])

    if step <= 0 or not 0 < start <= end < 1:
        raise ValueError("Invalid threshold search range.")

```

The method receives the model template, selected parameters, prepared inner folds, settings and a default threshold. It validates the search range and can return the default when threshold search is disabled.

```python
    # Fit one model per inner fold, not one per threshold.
    cached_predictions = []

    for x_train, x_val, y_train, y_val in prepared_folds:
        model = clone(base_model)
        model.set_params(**best_params)
        model.fit(x_train, y_train)

        probabilities = positive_probabilities(model, x_val)

        cached_predictions.append(
            (y_val, probabilities)
        )

```

It clones and fits one model per inner fold, then saves validation probabilities. The sweep can reuse these probabilities without fitting again.

```python
    thresholds = np.arange(
        start, end + step / 2, step
    )

    best_threshold = float(default_threshold)
    best_score = -1.0

    for threshold in thresholds:
        threshold = float(threshold)

        fold_scores = [
            f1_score(
                y_val,
                (probabilities >= threshold).astype(int),
                zero_division=0,
            )
            for y_val, probabilities in cached_predictions
        ]

        score = float(np.mean(fold_scores))

        # Prefer the threshold closer to the default on ties.
        if (
            score > best_score + 1e-12
            or (
                abs(score - best_score) <= 1e-12
                and abs(threshold - default_threshold)
                < abs(best_threshold - default_threshold)
            )
        ):
            best_score = score
            best_threshold = threshold

    return round(best_threshold, 4), best_score
```

It calculates mean validation F1 for each threshold. On a tie it prefers the threshold closest to the default, then returns the selected threshold and score. The caller applies it in the outer evaluation.

[Threshold experiment](classification.md) | [modeling notebook](../notebooks/classification_modeling.ipynb)

## 15. Calculate evaluation metrics

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [tune_models.py](../src/tune_models.py) | Tune classifiers and decision thresholds | `search_parameters`, `optimize_threshold` |
| [evaluate_models.py](../src/evaluate_models.py) | Evaluate and record model comparisons | `evaluate_predictions`, `evaluate_regression_predictions` |

**What and why.** Report classification decisions and probability ranking separately.

[View `classification_metrics` in the source](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/src/tune_models.py#L662-L703)

```python
def classification_metrics(y_true, probabilities, threshold):
    """Calculate all tuning classification scores at the given threshold.

    Parameters:
        y_true: Aligned binary labels.
        probabilities: Class-1 probabilities.
        threshold: Inclusive positive cutoff.

    Returns:
        dict[str, float]: F1, precision, recall, average precision, and ROC-AUC.

    Notes:
        Returns NaN ROC-AUC for a single observed class. pr_auc is average precision;
        differs from the configurable evaluation helper in edge-case handling.
    """

    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
        "roc_auc": (
            roc_auc_score(y_true, probabilities)
            if len(np.unique(y_true)) == 2
            else float("nan")
        ),
    }

    return {
        name: float(value)
        for name, value in metrics.items()
    }
```

The threshold turns probabilities into decisions for F1, precision and recall. Average precision and ROC-AUC use probabilities instead. ROC-AUC is undefined when the validation target has only one class. Regression reports EUR RMSE and MAE as well as R² in its own study.

[Classification results](classification.md) | [Regression results](regression.md) | [historical run inventory](../results/README.md)

## 16. Persist the final classifier

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [classification_delivery.py](../src/classification_delivery.py) | Fit and save classifier; write predictions | `train_classifier`, `write_submission` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

**What and why.** Save a fitted classifier together with the feature pipeline it needs for later predictions.

[View `train_classifier` in the source](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/src/classification_delivery.py#L140-L176)

```python
def train_classifier(config, *, output=None):
    """Refit and save the selected classifier using labels available before test start.

    Parameters:
        config: Selected delivery profile, training path, targets, and horizon/start
            settings.
        output: Optional destination, relative to the working directory or absolute.
            Defaults to the configured project-root model path. Must not exist.

    Returns:
        Path: Saved complete TaskPipeline artifact.

    Notes:
        Reads full training data, prepares dates, and retains valid labels with date +
        horizon < prediction_start. Fits preparation and model together; submission
        refitting may include former holdout rows but creates no new evaluation score.
    """
    path = require_new_output(output if output is not None else model_path(config))
    delivery = config["classification_delivery"]
    start = pd.Timestamp(delivery["prediction_start"])
    horizon = pd.Timedelta(days=config["validation"]["target_horizon_days"])
    date = config["preprocessing"]["date_features"]["source_column"]
    target = config["columns"]["classification_target"]

    raw_train = pd.read_csv(PROJECT_ROOT / config["paths"]["train"])
    train = prepare_rows(raw_train, config)
    eligible = (train[date] + horizon < start) & train[target].isin([0, 1])
    train = train.loc[eligible]
    if train[target].nunique() != 2:
        raise ValueError("Eligible training data must contain both classification labels.")

    pipeline = TaskPipeline(config, "classification", delivery["model"])
    pipeline.fit(train, model_parameters=delivery.get("parameters"))
    write_atomic(path, lambda temporary: joblib.dump(pipeline, temporary))
    print(f"Trained on {len(train)} purchases through {train[date].max():%Y-%m-%d}.")
    print(f"Saved classifier: {path}")
    return path
```

The prediction date and target horizon define mature training rows. The code prepares the data, checks the eligible labels, fits `TaskPipeline`, and writes it atomically to a new artifact path. Refit is not a new independent evaluation.

[Delivery implementation](../src/classification_delivery.py) | [artifact requirements](RELEASE_CONTENT_REVIEW.md) | [training settings](../config.yaml)

## 17. Serve conditional predictions

The terminal path is [regression_delivery.py](../src/regression_delivery.py): it verifies trusted artifact hashes, loads fitted pipelines and writes gated batch outputs without launching the webapp. See the [terminal commands](../README.md#regression-commands). The webapp path below remains pinned to the approved candidate.

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [main.py](../webapp/backend/main.py) | Expose prediction and explanation endpoints | `create_app`, `predict_combined` |
| [combined.py](../webapp/backend/combined.py) | Gate conditional spending with Classification | `combined_prediction` |
| [test_combined.py](../webapp/tests/test_combined.py) | Check gating and combined predictions | `test_gate_boundary_and_unavailable`, `test_combined_missing_regressor_keeps_classification` |

**What and why.** Combine return and spending predictions without presenting a spending estimate for predicted non-returners.

[View `combined_prediction` in the source](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/webapp/backend/combined.py#L5-L23)

```python
def combined_prediction(classifier, regressor, purchase):
    classification, diagnostics = classifier.predict(purchase)
    if not classification.decision:
        regression = {"status": "not_applicable", "conditional_spend_90d": None,
                      "currency": "EUR", "model_id": None}
    elif not regressor.available:
        regression = {"status": "unavailable", "conditional_spend_90d": None,
                      "currency": "EUR", "model_id": None}
    else:
        frame, _ = classifier.raw_frame(purchase)
        try:
            spend = float(regressor.predict(frame)[0])
            regression = {"status": "available", "conditional_spend_90d": spend,
                          "currency": "EUR", "model_id": "regression/lasso:sha256:" + EXPECTED_HASH}
        except Exception:
            regression = {"status": "unavailable", "conditional_spend_90d": None,
                          "currency": "EUR", "model_id": None}
    return {"schema_version": "1.0", "classification": classification.model_dump(mode="json"),
            "regression": regression, "diagnostics": diagnostics}
```

Classification runs first. A non-return receives `not_applicable` and null spending; an unavailable regressor receives `unavailable`. Otherwise the service builds the input frame and predicts conditional spending in EUR. The API route calls this shared function.

[API route](../webapp/backend/main.py) | [demonstration](DEMONSTRATION_GUIDE.md) | [batch implementation](../webapp/combined_delivery.py)

## 18. Explain the Regression prediction

**Related source files**

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [regression_explanations.py](../webapp/backend/regression_explanations.py) | Check and serve Regression SHAP | `checked_explanations`, `RegressionExplanationService` |
| [explanations.py](../webapp/backend/explanations.py) | Check and serve Classification SHAP | `checked_values`, `ClassificationExplanationService` |

**What and why.** Attribute the fitted Lasso prediction to transformed features relative to its fixed reference.

[View `checked_explanations` in the source](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/webapp/backend/regression_explanations.py#L62-L77)

```python
def checked_explanations(pipeline, values, means, explainer):
    import numpy as np
    if list(values.columns) != list(pipeline.model.feature_names_in_):
        raise ValueError("Feature order mismatch")
    result = explainer(values)
    phi = np.asarray(result.values, dtype=float)
    raw = np.asarray(pipeline.model.predict(values), dtype=float)
    baseline = float(explainer.expected_value)
    analytical = (values.to_numpy() - means) * pipeline.model.coef_
    errors = {
        "analytical": float(np.max(np.abs(phi - analytical))),
        "raw_reconstruction": float(np.max(np.abs(baseline + phi.sum(axis=1) - raw))),
    }
    if phi.shape != values.shape or not np.isfinite(phi).all() or not np.isfinite(raw).all() or max(errors.values()) > TOLERANCE:
        raise ValueError("Regression SHAP reconstruction failed")
    return phi, raw, baseline, errors
```

The code checks feature order, obtains SHAP values and compares them with the linear analytical contributions. It also checks that baseline plus contributions reconstructs the raw prediction. Nonnegative clipping is accounted for separately; these attributions are not causal effects.

[Regression results and SHAP background](regression.md) | [SHAP implementation](../webapp/backend/regression_explanations.py) | [aggregate evidence](../scientific_evidence/regression/shap_aggregate.json)

### 18.1 Classification explanations

Classification has its own fitted reference and feature mapping. Its SHAP values explain model **log-odds**, not EUR or probability percentage points.

[View `checked_values` in the source](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/webapp/backend/explanations.py#L125-L152)

```python
def checked_values(explainer, model, values, means, expected_probability):
    """Compute actual SHAP and reject disagreement with independent mathematics.

    Parameters:
        explainer: SHAP LinearExplainer for this fitted estimator and reference.
        model: Actual fitted binary LogisticRegression.
        values: Selected transformed DataFrame in estimator order.
        means: Ordered reference means.
        expected_probability: Authoritative pipeline/service class-1 probabilities.
    Returns:
        tuple: SHAP matrix, decision scores and scalar reconstruction diagnostics.
    """
    import numpy as np
    from scipy.special import expit
    result = explainer(values)
    phi = np.asarray(result.values, dtype=float)
    analytical = model.coef_[0] * (values.to_numpy() - means)
    baseline = float(explainer.expected_value)
    expected_baseline = float(model.intercept_[0] + model.coef_[0] @ means)
    score = model.decision_function(values)
    errors = {"analytical_max_absolute_error": float(np.max(np.abs(phi - analytical))),
              "log_odds_residual": float(np.max(np.abs(baseline + phi.sum(axis=1) - score))),
              "probability_residual": float(np.max(np.abs(expit(baseline + phi.sum(axis=1)) - expected_probability)))}
    if (phi.shape != values.shape or not np.isfinite(phi).all()
            or not np.isfinite([baseline, expected_baseline, *errors.values()]).all()
            or abs(baseline - expected_baseline) > TOLERANCE or max(errors.values()) > TOLERANCE):
        raise ValueError("Explanation reconstruction mismatch")
    return phi, score, errors
```

The check compares SHAP with analytical linear contributions, reconstructs the decision score and converts it to a probability for comparison with the saved classifier. Global importance averages absolute contributions across the reference cohort; grouping first sums signed components within each purchase. See the [Classification report](classification.md) and [full implementation](../webapp/backend/explanations.py).

## 19. Results at a glance

| Result | Finding | Qualification |
| --- | --- | --- |
| Classification | Logistic Regression: mean validation F1 0.7391 in 2020–2023 with selected thresholds. | Development result; 2024 was previously examined. |
| Regression | Nested 2021–2023: pooled RMSE EUR 2,194.86, MAE EUR 1,297.14 and R² 0.4641. | The score evaluates a selection procedure, not the final alpha-100 candidate on an independent test. |
| Final Regression candidate | Lasso alpha 100; 34 transformed columns and 11 nonzero coefficients. | Numerically reproduced; reproduction does not establish future predictive performance. |
| Integrated application | Conditional predictions and local/global model-specific SHAP. | Approved runtime artifacts are included; verify the installed environment and capabilities. |

Consult the [Classification](classification.md) and [Regression](regression.md) reports for experiments, baselines, decision rationale and limitations.

## 20. Questions a professor may ask

**Why use temporal validation?** It tests later purchases using information available earlier and avoids treating future observations as training data. See [temporal validation](temporal_validation.md).

**Does a small train–validation gap prove generalization?** No. It is a useful diagnostic, but the validation level, year-to-year variation and population changes also matter. See [classification](classification.md).

**Why is Regression conditional?** It models spending for actual returners with observed spend. The classifier determines whether the estimate is presented. See [regression](regression.md).

**Is the Regression nested score the final candidate's test score?** No. It evaluates a selection procedure across 2021–2023. The final candidate has alpha 100; 2024 was previously examined and is not an untouched independent test.

**Are SHAP values causal effects?** No. They describe model attributions relative to a reference population. Regression explanations reconstruct the raw Lasso output in EUR; clipping is reported separately.


## 21. Document status

| Type | Documents | How to use them |
| --- | --- | --- |
| Current result summaries | [Classification](classification.md), [Regression](regression.md) | Start with final results; check each experiment's dates and limitations. |
| Detailed technical references | [Repository and technical reference](README.md), [temporal validation](temporal_validation.md), [imputation](imputation.md), [features](feature_engineering_selection.md), [anomalies](anomaly_score.md) | Consult for implementation, assumptions and full evidence. |
| Historical and audit records | [Refactor handoff](REFACTOR_HANDOFF.md), [Regression handoff](REGRESSION_HANDOFF.md), [requirements audit](REQUIREMENTS_AUDIT.md), [release review](RELEASE_CONTENT_REVIEW.md), [results inventory](../results/README.md) | Read as dated records; do not assume past availability or proposed actions describe current status. |
| Delivery guides | [Demonstration](DEMONSTRATION_GUIDE.md), [submission checklist](SUBMISSION_CHECKLIST.md), [webapp README](../webapp/README.md) | Check artifact availability and outstanding release gates before use. |

The local model artifacts and customer-level evidence require separate distribution review. A saved historical result or a numerical reproduction does not establish independent future performance.
