# ETAI technical defense study guide

This guide combines the final local integration checkpoint with earlier Classification research. The complete project is **not yet ready for final submission**: see the [official requirements audit](REQUIREMENTS_AUDIT.md), [Regression report](regression.md) and [evidence index](SCIENTIFIC_EVIDENCE.md). Each member must understand the entire project. Some sections below preserve explicitly historical verification records; their older branch, file-count and availability claims describe those checkpoints, not the current integration branch.

## Contents

1. [Status and evidence rules](#1-status-and-evidence-rules)
2. [Repository and function map](#2-repository-and-function-map)
3. [End-to-end lifecycle](#3-end-to-end-lifecycle)
4. [Raw data and observation contract](#4-raw-data-and-observation-contract)
5. [Temporal validation](#5-temporal-validation)
6. [Cleaning, recovery, and imputation](#6-cleaning-recovery-and-imputation)
7. [Engineered features](#7-engineered-features)
8. [Encoding and scaling](#8-encoding-and-scaling)
9. [Optional anomaly scoring](#9-optional-anomaly-scoring)
10. [Feature selection](#10-feature-selection)
11. [Classification algorithms and metrics](#11-classification-algorithms-and-metrics)
12. [Tuning and caching](#12-tuning-and-caching)
13. [Classification evidence and decisions](#13-classification-evidence-and-decisions)
14. [Final refit and prediction](#14-final-refit-and-prediction)
15. [Regression: conditional spending and corrected evidence](#15-regression-conditional-spending-and-corrected-evidence)
16. [Diagnostics and explainability status](#16-diagnostics-and-explainability-status)
17. [Verification, compatibility, and limitations](#17-verification-compatibility-and-limitations)
18. [Professor questions](#18-professor-questions)
19. [Brief presentation route and future additions](#19-brief-presentation-route-and-future-additions)

## 1. Status and evidence rules

| Component | Status on this branch | What can accurately be defended |
| --- | --- | --- |
| Classification | Completed modelling in PR #12 | Temporal model comparisons, selection/tuning studies, five finalist profiles, documented holdout follow-up, and recorded Kaggle submissions. |
| Shared preprocessing and validation | Implemented and covered by contracts | Training-only learned state, task-specific masks, label-free transformation, temporal embargo, and serialization checks. |
| Regression | Integrated conditional Lasso, alpha 100 | Corrected 2021-2023 nested study and separate mature candidate; their roles are distinct. See [Regression](regression.md). |
| Local delivery and application | Implemented and tested locally | Separate Classification and Regression training, saved-model batch inference, combined API, Predictor and customer interface. Local operation is not public deployment. |
| Explainability | Local/global SHAP for both fitted models | Classification in log-odds and conditional Regression in EUR; neither is causal. Private compatible references are required. |
| Combined prediction | Implemented | Classifier threshold gates nonnegative conditional spend; non-return is null, not zero or probability-weighted spend. |
| Release | Blocked | Submission allowlist fails on `regression_training.yaml`; scientific evidence and private artifacts need reviewed portable inclusion, permissions and external-clone testing. |

Sources of truth are [configuration](../config.yaml), the linked implementation,
saved CSV/TXT/JSON artifacts, and executed notebook cells. The
[classification report](classification.md) records public Kaggle scores; they
cannot be recomputed from unlabeled competition data here. Tables below label those
as reported external scores, not locally revalidated metrics. No new algorithm or
model-selection decision is implied by the structural refactor.

## 2. Repository and function map

The three consolidations reduced the total from 53 to **50 Python files**. The
subsequent separation keeps that total: **14 in `src/`, 10 in `experiments/`, 25 in
`tests/`, and `results/organize_results.py`**. No forwarding files or duplicate
implementations were added. Core CLI modules remain in place; standalone research
entry points now use `experiments.*` instead of `src.*`.

### Stage IDs versus guide chapters

The guide's chapter numbers **1-19** organize study material. Source headers use a
separate conceptual responsibility system: **00-12**, shared orchestrator **O1**,
and experiment IDs such as **E08.1**. Neither numbering is Python import order or
an instruction to execute every file sequentially. The [numbered repository map](README.md#numbered-navigation-responsibilities-not-execution-order)
assigns every source module and shows actual controller-specific call paths.

Read **01** as loading, **02** as deterministic/domain preparation, **03** as time
partitioning, **04** as fitted imputation, **05** as engineering/numeric state,
**06** as encoding/scaling, **07** as anomaly scoring, **08** as classification
selection, **09** as estimators, **10** as comparison/reporting, **11** as tuning,
and **12** as final refit/batch prediction. **00** is package navigation. **O1**
owns shared fitted stages **04-08**; `TaskPipeline` in 04 additionally orchestrates
model fitting/prediction. This deliberate overlap reflects the code rather than
forcing one module into one execution position.

| Stage role | Responsibility | Important implementation | Interaction / retained fitted state |
| --- | --- | --- | --- |
| **01** | Read configuration and data | [`data_loader.py`](../src/data_loader.py): `PROJECT_ROOT`, `load_config`, `load_development_data`, `load_data` | Configuration and raw DataFrames enter the lifecycle. Development loader excludes years >= holdout year; full loader also opens test/customer files. |
| **02; reused in 04/06** | Domain preparation | [`preprocessing.py`](../src/preprocessing.py): `prepare_rows`, `prepare_model_features`, recovery/cleaning helpers | Deterministic dates, forbidden-feature exclusion, domain rules, and caller-supplied historical recovery. |
| **03** | Time splits | [`validation.py`](../src/validation.py): `temporal_split`, `temporal_cv`, `make_inner_folds` | Outer/yearly and tuning-inner folds share embargo rules but retain different window construction. |
| **04** | Fitted imputation | [`imputation.py`](../src/imputation.py): `ImputationPreprocessor`, `structural_masks` | Stores training history, donor medians/modes, optional multivariate imputer/scaler, and feature schema. |
| **05** | Engineering and numeric fold state | [`fold_preprocessing.py`](../src/fold_preprocessing.py): `configured_engineered_features`, `add_engineered_features`, `NumericFeaturePreprocessor`, `prepare_numeric_fold` | Applies formulas after imputation and learns engineered replacement medians on training only. |
| **06** | Encoding/scaling | [`feature_transformer.py`](../src/feature_transformer.py): `RareCategoryEncoder`, `FrequencyEncoder`, `fit_feature_transformer`, `apply_feature_transformer` | Retains category groups, frequency maps, scaler statistics, input columns, and encoded output names. |
| **07** | Optional anomaly feature | [`outliers.py`](../src/outliers.py): `AnomalyScore`, `build_anomaly_scorer` | Stores a training-fitted detector; appends one score, removes no rows. |
| **08** | Selection | [`feature_selection.py`](../src/feature_selection.py): `run_feature_selection`, `select_rfecv`, `apply_consensus_selection` | Produces votes on training columns; applies a frozen subset without refitting. |
| **O1: 04-08** | Complete feature lifecycle | [`pipeline_preprocessing.py`](../src/pipeline_preprocessing.py): `FittedTaskFeatures` | Owns numeric preparation, transformer, detector, training mask, selection table, and selected names. |
| **04-09; used by 12** | Complete model lifecycle | [`imputation.py`](../src/imputation.py): `TaskPipeline.fit`, `predict` | Owns copied configuration, fitted features, and estimator. Classification `predict` returns probabilities. |
| **09** | Estimators | [`models.py`](../src/models.py): `build_models`, `build_regression_models`, `oblique_random_forest`, `with_target_transform` | Constructs configured models; does not fit preprocessing. |
| **10** | Model comparison | [`evaluate_models.py`](../src/evaluate_models.py): `run_evaluation`, `run_regression_evaluation`, metric helpers, `save_results` | Fits per-fold models, aggregates metrics, and saves timestamped reports. |
| **11** | Search | [`tune_models.py`](../src/tune_models.py): `prepare_matrices`, `search_parameters`, `optimize_threshold`, `configure_regularization`, `run_tuning`, `TuningCache` | Separates fitting/search from outer evaluation; stores reusable prepared matrices. |
| **12** | Local delivery | [`classification_delivery.py`](../src/classification_delivery.py): `delivery_config`, `train_classifier`, `write_submission` | Final eligibility filter, persisted pipeline, saved threshold, sample-ID ordering. |

### Operational code, experiments, and tests

`src/` owns the operational/shared ML implementation and its evaluation, tuning,
and delivery controllers. Top-level `experiments/` owns ten standalone comparisons
and diagnostics that consume `src.*`. No operational module depends on a moved
runner. Existing stage IDs and E experiment IDs describe responsibilities across
these directories; they remain conceptual labels rather than an execution order.

`tests/` owns automated verification and existing legacy checks. The four
`check_*.py` diagnostic scripts remain explicitly identified legacy exceptions;
this migration does not claim that they are pytest tests or move them silently.
The scripts with executable assertions remain part of the existing verification
contract. Research experiment output is evidence, not an automated correctness test.

All ten runner basenames, algorithms, function/class docstrings, output filenames,
and numbered headers are retained. Run them as `python -m experiments.<runner>`
from the root; old `src.<runner>` paths are not forwarded. A namespace package keeps
the Python file count unchanged. Embedded historical comparison runners in
`imputation.py` and `outliers.py` remain beside their operational classes in `src/`;
this scope does not extract them or change their existing CLI commands.

[`docs/README.md`](README.md) lists all ten standalone experiment/diagnostic modules
with new paths and the exact root-level commands.
They remain separate academic experiments. Some manually assemble an older model
matrix; do not assume they are identical to the final shared lifecycle. In
particular, `diagnose_rfecv.py` is not the current `select_rfecv` implementation.

`preprocessing.py` retains older standalone imputer APIs used by legacy checks.
`imputation.py` retains comparison factories and reports beside the reusable
classes. These are preserved work, not new competing production implementations.

## 3. End-to-end lifecycle

The diagram below orders data preparation and model fitting, not every function
call. In actual classification comparison, controller **10** constructs unfitted
**09** estimators *before* loading data, then loads/prepares/splits (**01-03**),
invokes **O1** per fold, fits/predicts (**09**), and scores (**10**). That does not
contradict the stage IDs: construction and fitting are different operations.

Controller **11** repeats splitting, preparation, fitting, and scoring for nested
search. RFECV within **08** performs its own inner split and rebuilds **04-07**
before RFE; it does not recursively run the full consensus procedure. Cached
matrices can skip a repeated fit only when the split/preparation fingerprint matches.

Controller **12** has separate refit and prediction paths. Its CSV reads are direct
pandas calls, not calls to `load_development_data`; `load_config` still comes from
**01**. Refit applies **02** and the label-availability filter before fitting
`TaskPipeline`, without automatically rerunning CV. Prediction first validates and
orders test IDs, then uses frozen **04-08**, predicts with **09**, and writes
thresholded labels through **12**. Applying selected names is not selector fitting.

The following is the Classification example; Regression uses the same fitted lifecycle with its own eligible-target mask and selection path described in section 15.

```text
config.yaml + raw transactions
  -> load development population (exclude 2024 and later)
  -> prepare_rows (dates only; no learned statistics)
  -> temporal outer training/validation split with label embargo
  -> fit FittedTaskFeatures on outer training rows
       ImputationPreprocessor: domain rules + training-only donors/history
       NumericFeaturePreprocessor: formulas + training-only replacement medians
       task eligibility mask
       fitted category grouping / encoding / scaling
       optional training-fitted anomaly score
       classification-only consensus selection
  -> transform outer validation with frozen feature state
  -> fit configured estimator; predict probabilities; evaluate
```

Tuning inserts inner temporal splits **inside the outer training portion**, repeats
the complete feature fit on each inner training set, and selects settings before
outer evaluation. RFECV adds another inner preparation lifecycle during feature
selection. These nested fits cost time but prevent validation statistics entering
the selection process.

Final submission training is a different phase. It refits the chosen profile on
all labeled purchases whose outcomes were available before the configured test
start. It saves features and model together. Prediction loads this state and never
calls a fit method.

**Defense distinction:** choosing the model, evaluating the selection procedure,
evaluating a holdout, and refitting for submission are separate activities. Do not
describe the submission refit as another independent evaluation.

### How to study a function contract

Important top-level functions/classes and non-constructor class methods now have
source docstrings describing parameters, returned/yielded values or side effects,
and the methodological reasons that constrain their use. Class docstrings own
constructor parameter descriptions and important fitted attributes; constructors
are not filled with duplicate explanations. Small nested helpers are explained by
the enclosing contract where a separate description would repeat it.

For an oral walkthrough, open these contracts in this order:

| Open | Contract to explain | Why the boundary matters |
| --- | --- | --- |
| **01** | `load_development_data` | Returns pre-holdout training rows without opening competition test data. |
| **02/03** | `prepare_rows`, `temporal_split`, `make_inner_folds` | Deterministic dates precede splitting; strict label availability and differing endpoints remain explicit. |
| **04/05** | `ImputationPreprocessor.fit/transform`, `NumericFeaturePreprocessor.fit/transform` | Separates fitting donors/history/replacements from query-only application. |
| **06** | `fit_feature_transformer`, `apply_feature_transformer` | The fit returns a transformer and input names; application returns a named numeric DataFrame. |
| **O1** | `FittedTaskFeatures.fit_transform/transform` | Training restricts supervised rows; query transformation does not inspect labels or filter them. |
| **08** | `select_rfecv`, `run_feature_selection`, `apply_consensus_selection` | Refit inner statistics, preserve tentative votes, then apply stored rejection decisions. |
| **09/10** | `build_models`, `evaluate_predictions`, `run_evaluation` | Construction is unfitted; classification scores combine threshold decisions and probability rankings. |
| **11** | `score_candidate`, `search_parameters`, `optimize_threshold`, `TuningCache` | Paired train/validation lists feed different selection policies; only matching prepared matrices are cached. |
| **04/12** | `TaskPipeline.fit/predict`, `train_classifier`, `write_submission` | Complete fitted state is saved; predict returns probabilities and delivery applies the stored threshold/order. |

Docstrings also flag accepted but unused compatibility parameters rather than
claiming they change methodology. `ImputationPreprocessor.task`, for example, does
not itself alter imputation; task-specific eligibility is implemented by **O1**.
No missing regression method, final result, or production service is introduced by
these descriptions. Experimental function contracts identify their historical
matrix path and output artifacts so they are not confused with current controllers.

## 4. Raw data and observation contract

**Implementation:** `load_config`, `load_development_data`, `load_data`, and
`prepare_rows`. Configuration: `paths`, `columns`,
`preprocessing.date_features`, `drop_rows_without_purchase_date`, and
`validation.holdout_year`.

An observation represents a purchase, not one unique customer. Its classification
target is `repeat_purchase_90d`; its spending target is `spend_next_90d`.
`customer_id` links historical recovery but is excluded from estimator inputs.
`ID` is preserved for submission alignment, not used as a predictor. Data already
contains historical counts/spend windows; this project does not recompute the
entire raw transaction-history feature store.

The development loader reads the training CSV and filters dates to years before
2024, retaining missing dates until deterministic row preparation handles them.
It never opens the competition test CSV. `prepare_rows` parses dates with coercion
and drops undated rows when the configured switch is true. It learns no global
medians, categories, or coefficients, so it can safely precede temporal splitting.

The broader loader opens training, test, and customer metadata. It remains useful
for historical analysis but is not the development-only contract. Customer
metadata is configured disabled and is not joined by the shared fitted lifecycle.
Having a configuration block or an exploratory join does not establish an enabled
production feature path.

Historical imputation metadata records 5,634 dated development rows, 65 missing-date
rows in the raw input, and 119 returners with unknown spending. These are population
facts for that experiment, not counts to force into every later task/fold.
Source: [metadata](../results/imputation_selection/metadata.json).

**Challenge:** does removing identifiers prove all features are leakage-free?
No. It prevents direct identifiers/targets entering the estimator, but supplied
history windows must also have been constructed using only information available
at the purchase. Temporal splits cannot independently certify upstream provenance.

## 5. Temporal validation

**Implementation:** `validation.temporal_split`, `temporal_cv`, and
`make_inner_folds`; RFECV uses `feature_selection.temporal_inner_splits`.

### Outer comparison

Default configuration is expanding-window validation in 2020, 2021, 2022, and 2023.
For validation starting at time `S`, training must satisfy:

```text
purchase_date + Timedelta(days=90) < S
```

The inequality is strict. Training purchases immediately before validation cannot
have known 90-day outcomes. Chronological order alone is insufficient without this
label-availability embargo. Validation ranges include both configured endpoints.
Empty folds, missing dates, and overlapping indices produce errors rather than
silently relaxing the policy.

In sliding mode, purchases must also be on/after `S - DateOffset(years=train_years)`.
This is a calendar-year window, not a fixed `365 * years` approximation. Default
sliding length is three years, but expanding remains the selected default.

Historical fold verification:

| Year | Training rows | Validation rows | Last-purchase to first-validation gap |
| --- | ---: | ---: | ---: |
| 2020 | 2,578 | 670 | 95 days |
| 2021 | 3,234 | 782 | 91 days |
| 2022 | 4,004 | 628 | 91 days |
| 2023 | 4,705 | 767 | 91 days |

Source: [temporal diagnostics](temporal_validation.md). These are historical split
counts; supervised eligibility filtering can further restrict a model's training rows.

### Tuning inner validation

`make_inner_folds` only receives the outer training portion. Defaults under
`hyperparameter_tuning.nested_cv.inner` are up to three 180-day validation windows,
stepped by 180 days, with minimum 500 training and 100 validation rows. Inner
windows are `[start, end)`. Valid folds are returned in chronological order. Inner
and outer horizon settings must agree. Insufficient history fails explicitly.

RFECV instead places candidate cutoffs at positions between 45% and 80% of ordered
training rows. Its sample requirements and number of splits come from
`preprocessing.feature_selection.methods.rfecv`. This is a different selection
problem; the two inner splitters are not interchangeable.

### Why not random CV or only recent history?

Random CV mixes future purchasing conditions into training and can use labels not
yet available at the validation date. It does not match predicting later purchases.
A three-year sliding alternative was actually tested; the recorded comparison did
not improve overall performance. See [window experiment](../results/temporal_window_comparison_2026-11-24_22-50-43-681526/strategy_summary.csv)
and [interpretation](temporal_validation.md). Do not claim sliding windows are
universally worse or that the experiment proves the absence of temporal drift.

Dates and `purchase_date` assumptions are not uniformly generalized: the yearly
and inner splitters use that column internally. Changing only a source-column
configuration value is not proof that arbitrary date schemas are supported.

## 6. Cleaning, recovery, and imputation

**Implementation:** domain helpers in `preprocessing.py`; fitted orchestration in
`ImputationPreprocessor`. Output feeds engineering, not the estimator directly.

### Operation order and meaning

`fit` derives a predictor schema excluding configured identifiers, both targets,
and the source date from numeric donors. It stores available training customer/date
history. Its deterministic preparation then:

1. Converts dates and records original missingness.
2. Converts invalid 365-day spending, inconsistent historical maxima, and negative
   historical gaps to missing values.
3. Fills structural missingness caused by insufficient prior purchases.
4. Recovers a historical mean from prior total spend / prior purchase count.
5. Recovers missing recency from the latest strictly earlier training purchase.
6. Retains missingness, recovery, correction, and insufficient-history indicators.

Structural absence is different from an unexpected missing measurement. For
example, a purchase with no previous purchases has no historical recency; a zero
placeholder encodes that domain condition. It should not become a donor suggesting
an established customer's unknown gap is zero.

`structural_masks` excludes these placeholders from numeric donor statistics. The
fitted implementation supports median, mean, KNN, and iterative strategies. Empty
donor columns use zero and a dedicated flag. Targets are never imputed.

`transform` reuses training state. KNN/iterative estimates fill missing configured
target columns, with nonnegative estimates, while remaining numeric missing values
receive fitted fallback statistics. Here "target columns" means columns being
imputed, **not prediction labels**. Observed valid values are preserved.

Historical recovery uses `merge_asof` with backward direction and
`allow_exact_matches=False`; same-day records cannot donate to one another.
Other query rows never extend the saved history. This makes prediction invariant
to query batch composition, but can leave history stale in a continuing stream.
The latest earlier available training purchase is assumed to be the true previous
purchase; this assumption is documented, not guaranteed by incomplete extracts.

### Active settings and alternatives

Active configuration uses median numerical imputation and categorical `Unknown`.
History recovery for categories is an available alternative, not the active default.
Mode is another supported strategy. The recovery candidate list contains payment,
warehouse, and salesperson; `transport_method` is kept unknown when missing.

Important controls are under `preprocessing`: `historical_gaps`,
`historical_purchase_values`, `recency`, `spend_365d`, `numeric_imputation`, and
`categorical_missing`. `numeric_imputation.fit_on` must be `train_fold_only`.
Some historical rules are hard-coded, such as thresholds in `structural_masks`;
do not assume every descriptive YAML option dynamically controls every helper.
Imputation indicators are generated, but current model framing excludes them via
`feature_selection.include_imputation_indicators: false`.

KNN and iterative inputs use a training-fitted `RobustScaler`. Iterative uses
BayesianRidge, `sample_posterior=False`, and seed 42: it is single imputation, not
multiple imputation and not a random-forest imputer.

### What the actual comparison showed

The saved comparison evaluated five candidate combinations with two fixed models
per task over four folds: 80 model fits. It used historical three-year sliding
windows; that differs from today's default expanding comparison.
Its KNN candidates used uniform weights, whereas the operational KNN alternative
defaults to distance weights in YAML. Preserve that distinction when reproducing it.

| Candidate | Mean classification F1 | Preliminary conditional-regression MAE |
| --- | ---: | ---: |
| Median + Unknown | 0.715440 | 1438.552329 |
| Median + mode | 0.718601 | 1438.170465 |
| KNN k=5 + Unknown | 0.715112 | 1440.312388 |
| KNN k=10 + Unknown | 0.718827 | 1437.891648 |
| Iterative BayesianRidge + Unknown | 0.717033 | 1440.017401 |

Source: [selection summary](../results/imputation_selection/selection_summary.csv).
Median + Unknown met the declared tolerance of 0.005 F1 from the classification
best and 1% MAE from the regression best; the simpler option was selected.
These are selection scores and preliminary regression evidence, not unbiased final
performance or a finalized regression model. The fixed comparison estimators and
tolerances remain in `imputation.py`; they are not the delivery model factory.

**Challenge:** why not choose the highest F1 imputer? The observed difference fell
inside the predeclared practical tolerance; simplicity was the stated selection
rule. This does not prove equal performance in every future population.

## 7. Engineered features

**Implementation:** `fold_preprocessing.configured_engineered_features`,
`add_engineered_features`, `_days_until_event`, and `NumericFeaturePreprocessor`.
Configuration: `preprocessing.feature_engineering.enabled` and `features`.

Imputation first creates usable domain predictors. Formulas then derive purchase
frequency, relative value, recency, and calendar relationships. Zero/invalid
denominators create missing values rather than fabricated ratios. The numeric
preprocessor converts infinities to missing, fits replacement medians using the
training portion only, and reuses them on validation. An entirely unavailable
engineered column falls back to zero.

Let `historical_mean = prior_total_spend / prior_purchase_count`, retained only
when positive. The formulas are:

| Feature | Formula / meaning | Default |
| --- | --- | --- |
| `recency_ratio` | `days_since_previous_purchase / positive(prior_mean_gap_days)` | On |
| `purchases_per_year` | `prior_purchase_count / (max(customer_tenure_days, 30) / 365)` | On |
| `value_vs_usual` | `Total a Pagar / positive(historical_mean)` | On |
| `recent_count_share` | `purchase_count_90d / positive(purchase_count_365d)` | On |
| `discount_pct` | `Total Desc_ Linha / positive(Total Bruto)` | On |
| `value_per_line` | `Total Liquido / positive(N_ Detalhes)` | On |
| `value_cv` | `prior_std_purchase_value / positive(historical_mean)` | On |
| `avg_purchase_value_90d` | `spend_90d / positive(purchase_count_90d)` | Off |
| `avg_purchase_value_365d` | `spend_365d / positive(purchase_count_365d)` | Off |
| `avg_purchase_value_ratio` | 90-day average / positive(365-day average) | Off |
| `days_until_easter` | Days to the next Easter, including today as zero | Off |
| `days_until_christmas` | Days to the next 25 December | Off |
| `days_until_black_friday` | Days to Friday after November's fourth Thursday | Off |

Calendar dates are normalized; when the current year's event has passed, use the
following year's occurrence. These are known calendar facts, not future observed
customer behavior. Ratios are fractions; the name `discount_pct` does not mean the
code multiplies by 100. The finalist profile explicitly offers all thirteen
candidates even though the ordinary configuration enables seven.

The features express hypotheses rather than causal effects: spending relative to
usual behavior may predict return, and tenure-adjusted frequency may summarize
engagement. Experiments, not those plausible stories alone, determine usefulness.
The purchase-average ratio was not retained in the recorded four-fold finalist
outer selections. All feature definitions remain available regardless.

The [four-variant experiment](../results/rolling_calendar_2026-12-09_01-52-21/comparison.csv)
compared original, averages, calendar, and combined candidates. Leading mean F1s
were 0.7381, 0.7397, 0.7366, and 0.7359 respectively, with different leading forest
models. A small gain for one model does not establish a universal improvement.
See [classification analysis](classification.md) for paired model comparisons and
[retention evidence](../results/rolling_calendar_2026-12-09_01-52-21/selected_new_features.csv).

**Challenge:** does engineering use all data? Formula evaluation uses each row's
available predictors. Replacement values are learned only from training. Any
upstream historical-window provenance still needs its own justification.

## 8. Encoding and scaling

**Implementation:** `prepare_feature_frame`, `fit_feature_transformer`, and
`apply_feature_transformer` in `feature_transformer.py`. Output is a named numeric
DataFrame for anomaly scoring and selection.

Date preparation extracts year, month, and day of week. Month/day of week are
configured categories; year remains numeric. The raw date, identifiers, both
targets, and `random_noise` are excluded. Explicit forbidden-feature checks provide
a second guard against label/ID leakage. Generated imputation indicators are
removed under the active configuration.

`ColumnTransformer` fits training-only transformations:

- Ordinary categories use dense one-hot encoding, no dropped first level, and
  unknown categories ignored.
- Configured rare groups use training counts. Current count thresholds are 20 for
  transport/payment, 30 for salesperson, and 60 for commercial zone. `Unknown`
  remains distinct. A genuine frequent `Other` category is protected from a
  collision with the generated grouped label.
- Classification frequency-encodes `payment_type`; regression frequency-encodes
  `transport_method`. Values are relative training frequencies; unseen unmatched
  levels map to zero. This uses no target statistics.
- Numeric values use `RobustScaler` by default; standard and passthrough are
  implemented alternatives. The candidates list is not an automatic scaler search.

Controls: `preprocessing.encoding` (including `frequency_columns_by_task`,
`rare_categories`, `handle_unknown`, `drop_first`) and `preprocessing.scaling`.
Passing no task intentionally uses the legacy one-hot baseline. Therefore an old
taskless notebook/diagnostic need not reproduce the current task-specific matrix.

`apply_feature_transformer` checks the expected input-column set, restores training
order, applies the fitted transformer, preserves row indices/output names, and
rejects remaining missing or nonfinite values. This is how inference stays aligned
with the estimator's training schema.

**Challenge:** why scale tree inputs? The shared matrix also serves linear and
distance-based methods; scaling is a configured common preparation choice, not a
claim that every tree needs it. A scaler is never refitted on validation/test data.
The categorical notebook explores encoding alternatives; do not invent a numerical
benefit for frequency encoding without checking its recorded outputs.

## 9. Optional anomaly scoring

**Implementation:** `AnomalyScore` after encoding/scaling and before selection.
`anomaly.method` currently equals `none`. Available methods are Isolation Forest
and novelty-mode Local Outlier Factor (LOF).

The detector fits only the current training matrix and adds one `anomaly_score`.
No row is removed. Isolation Forest stores the negated `score_samples` value;
LOF uses a log transform to reduce extreme-score magnitude. LOF's training
`fit_transform` uses `negative_outlier_factor_`, whereas unseen rows use novelty
scoring. Replacing the training call with a generic `fit().transform()` would alter
behavior. RFECV rebuilds an enabled score on each inner training split.

Configuration controls detector size/neighbors, all versus continuous columns,
and excluded fields. `purchase_year` is excluded by default because calendar drift
can otherwise make future purchases appear unusual for that reason alone.

The preserved classification comparison (three models, no feature selection)
reported mean F1 of 0.7148 without a score, 0.7177 with Isolation Forest, and 0.7152
with LOF. The differences were small relative to fold variation; the score remains
disabled. Source: [anomaly study](anomaly_score.md) and its
[saved classification artifacts](../results/outliers_classification/).
These results do not prove anomalies are errors or that deletion would help.

**Challenge:** why retain a disabled stage? It preserves an implemented, tested
alternative and the academic experiment. A configurable option is not a claim it
belongs in the selected model.

## 10. Feature selection

**Implementation:** `run_feature_selection`, four `select_*` functions,
`temporal_inner_splits`, and `apply_consensus_selection`.
Configuration: `preprocessing.feature_selection.methods` and `consensus`.

Selection operates on encoded columns, not necessarily whole original variables.
The caller supplies raw training rows, labels, and dates as well as the transformed
matrix. The runner stably orders training rows chronologically and retains aligned
labels/raw rows. It rejects duplicate names and nonfinite inputs.

| Method | Actual implementation | Important settings / limitation |
| --- | --- | --- |
| mRMR | `mrmr_classif`, after constant-column exclusion | Up to 30 columns; target relevance balanced against redundancy. |
| Temporal RFECV | Explicit search over feature counts using sklearn `RFE` on independently prepared inner splits | 150-tree forest, minimum leaf 5, step 0.15, minimum 10 features, up to three temporal cutoffs, minimum 500/100 rows. |
| Boruta | `BorutaPy` with forest importance and randomized shadow features | 100 iterations maximum, depth 5, automatic tree count; confirmed/rejected/tentative outcomes. |
| Logistic L1 | `LogisticRegression` with `liblinear`, `l1_ratio=1`, C=0.1 | Coefficient magnitudes above 1e-6 are retained; max_iter=5000. |

RFECV here is not simply `sklearn.RFECV.fit` on one preprocessed matrix. For each
inner split it refits imputation, engineering medians, encoders/scalers, and optional
anomaly detection. Encoded inner matrices are reindexed to the outer training
column universe with zeros for absent levels. Each candidate feature count is
evaluated with selectors fitted on inner training only. Under the conservative
rule, it keeps the **largest** feature set within 0.005 F1 of the best mean inner
score. A final RFE is then fitted on the full outer training portion.

This safeguards learned statistics, but the outer training feature-name universe
is still used for alignment. It is more precise to state that limitation than to
claim complete independence of every inner preprocessing design choice.

Each active method votes selected, rejected, or tentative. Boruta tentative votes
are neither confirmed nor rejected. The vote totals are built only from method
columns. At current threshold 2, a feature is removed if **at least two methods
reject it**. It is not a rule requiring two positive selections. Thresholds for
reported removal candidates and actual application are separate configuration
fields (`rejection_threshold` and `apply_threshold`).

`FittedTaskFeatures` applies consensus only for classification when both selection
and consensus are enabled. Regression never runs these classification selectors.
Prediction applies saved selected names; it does not rerun selection.

### Recorded selection comparison

| Random Forest strategy | Mean F1 | Mean average precision | Mean columns |
| --- | ---: | ---: | ---: |
| No selection | 0.73489 | 0.83567 | 96.5 |
| Reject 4/4 | 0.73434 | 0.83631 | 84.5 |
| Reject at least 3/4 | 0.73494 | 0.83632 | 51.5 |
| Reject at least 2/4 | 0.73811 | 0.83533 | 32.0 |

Source: [consensus artifacts](../results/consensus_models_2026-11-24_18-54-13-520084/consensus_models_summary.csv)
and [selection report](feature_engineering_selection.md). The principal evidence
is about reducing dimensionality by 66.8% with comparable performance. The small
F1 increase and slight average-precision decrease do not establish definitive
generalization improvement. Choosing the consensus on the same development folds
introduces selection optimism. Different selectors provide different relevance
criteria, not independent causal evidence.

## 11. Classification algorithms and metrics

**Implementation:** `models.MODEL_REGISTRY`, `build_models`, and
`evaluate_models.run_evaluation`. Controls: `modeling.models`, `random_state`, and
`modeling.evaluation`.

The registry contains 11 classifiers plus the dummy reference:

| Family | Models | Technical role and caution |
| --- | --- | --- |
| Constant baseline | DummyClassifier (`prior`) | Reports class-prior probabilities; at threshold 0.5 it predicts the majority class. In these folds that is repeat purchase. |
| Linear | Logistic Regression | Regularized additive log-odds; C controls inverse regularization strength. Coefficients depend on transformed units/correlations. |
| Single tree | Decision Tree | Nonlinear splits; minimum leaves reduce overly specific rules. |
| Bagged trees | Random Forest; Oblique Random Forest | Reduce tree variance. The oblique implementation bags sparse-random-projection/tree pipelines, not a custom optimizer of arbitrary oblique splits. |
| Conditional density | Gaussian Naive Bayes | Simple probabilistic reference; conditional-independence/Gaussian assumptions can be restrictive. |
| Boosting | Gradient Boosting, Histogram Gradient Boosting, AdaBoost, XGBoost, LightGBM, CatBoost | Sequential ensembles with different losses/implementations and regularization controls. All receive the prepared numeric matrix here. |

CatBoost is not receiving raw categorical columns in this shared path; its native
categorical capability is not the preprocessing strategy used by this code.
For forests, tree count, depth, and minimum leaves control complexity. For boosting,
iterations, learning rate, and tree size matter. Exact configured values, not a
generic default story, determine each experiment.

`build_models` uses enabled flags and configured parameters, adding a seed when
the estimator exposes `random_state` and one is not already set. Estimators are
cloned per fold. `FittedTaskFeatures` learns unsupervised numeric state from the
supplied training portion, then restricts classification supervised training to
valid labels 0/1. Evaluation requires valid binary validation labels and both
classes. Positive probabilities are selected by locating class `1`, not assuming
a fixed class-column order everywhere.

For threshold `t`, predicted positive means `probability >= t`:

- Precision = TP/(TP+FP): how many predicted repeat purchases occur.
- Recall = TP/(TP+FN): how many actual repeat purchases are detected.
- F1 = 2PR/(P+R): the selected threshold-dependent primary metric.
- `pr_auc` is implemented as **average precision**, not trapezoidal PR-curve area.
- ROC-AUC measures ranking over positive/negative pairs, independent of one threshold.

The comparison also records training F1, validation F1, their paired gap, and
retained engineered-feature names. Fold metrics are aggregated equally using
mean/std, not pooled across all rows. A gap can indicate overfitting but also
population differences; small gap alone is not model quality. The dummy's recorded
mean F1 is already 0.7097, so claims must compare against that nontrivial baseline.
F1 was selected to match the classification objective; it is not automatically a
monetary business utility.

## 12. Tuning and caching

**Implementation:** `prepare_matrices`, `score_candidate`, `search_parameters`,
`optimize_threshold`, `configure_regularization`, and `run_tuning` in `tune_models.py`.
This engine explicitly supports **classification and F1 only**.

### Ordinary nested tuning

1. Build outer folds from `validation`, excluding the development holdout.
2. Within each outer training set, build tuning inner windows.
3. Fit/cache complete feature matrices separately for each inner split.
4. Search configured model parameters using mean inner validation F1.
5. If enabled, choose a threshold using those same inner validation folds.
6. Refit preprocessing and models on outer training; evaluate once on outer validation.
7. Save baseline, tuned fixed-threshold, and tuned optimized-threshold rows.

Grid uses `ParameterGrid`; randomized search uses `ParameterSampler`. These are
candidate generators for the custom temporal loop, not an ordinary random-CV
`GridSearchCV` call. Optuna uses a seeded TPE sampler with 15 trials and one trial
worker by default. Search spaces are validated before computing fold matrices.

`optimize_threshold` fits once per inner fold, caches its probabilities, and tests
0.20 through 0.80 in steps of 0.025. It maximizes mean F1 and prefers the threshold
closest to the default on ties. Both parameter and threshold selection use inner
validation, so their inner scores are selection scores, not unbiased estimates.
The outer folds evaluate the procedure. Development-driven design choices made
after seeing those folds can still introduce optimism across experiments.

### Distinct opt-in profiles

| Mode | Selection policy | Features / threshold |
| --- | --- | --- |
| Ordinary | Highest inner validation F1, then optional inner threshold search | Current configured features; threshold search when enabled. |
| `--regularization` | Trial eligible only if every inner training F1 <= 0.80; among validation scores within 0.005 of eligible best, prefer smaller mean absolute paired gap, then higher F1, then earlier trial | Seven original features; fixed threshold 0.50. No eligible trial uses baseline fallback. |
| `--finalist-analysis` | Highest inner validation F1; does not impose the constrained training ceiling/gap selection | All thirteen candidates; fixed threshold 0.50 in this runner. |
| `--finalist-analysis --exploratory-holdout` | Explicit 2024 follow-up using full training CSV and holdout year as the outer year | Exploratory, not an untouched holdout claim. |

`configure_regularization` deep-copies configuration, selects model-specific search
spaces/starting trials, and disables threshold optimization for these profiles.
The later threshold experiment in the classification notebook is separate from
the fixed-threshold finalist runner. Do not confuse the two experiments.

Outer strategy actually comes from `validation.strategy`; the nested outer YAML
description is not an independently executed splitter configuration. The historical
`run_all_tuning` helper remains explicit and is not the default CLI action.

### Matrix cache

`TuningCache` now lives beside tuning. It persists computed fold matrices using
joblib; it does not persist the cache manager as part of the prediction pipeline.
The key hashes outer/inner identifiers, preprocessing, target-column definitions,
anomaly/validation settings, random seed, actual train/validation DataFrames, and
the supplied code version. The code version hashes relevant source files and the
installed sklearn version. Moving definitions requires fingerprinting their new
owners; old cache files remain preserved but new source hashes prevent reuse.

This amortizes expensive selectors across parameter candidates without sharing
fitted state across different data splits. Cache hits do not mean validation fitted
the preprocessing. Atomic replacement avoids exposing a partially written cache
file. The source hash is conservative: comments can invalidate caches too.
It is not a complete fingerprint of every installed dependency.

## 13. Classification evidence and decisions

These are recorded results, not newly invented conclusions. Exact reproduction
requires the saved run's configuration, population, library versions, and profile.
Never compare a seven-feature run with a thirteen-feature baseline as if only
hyperparameters changed.

### How to defend the evidence and its provenance

[PR #12](https://github.com/brunophenriques/etai_group13/pull/12) completed the
classification modelling workflow. Its 77 added result files remain unchanged.
The [result inventory](../results/README.md) provides exact paths for all five
finalist development runs, all five exploratory 2024 runs, and earlier diagnostics.
That Classification checkpoint alone did not establish the later integrated Regression work or public deployment.

Follow this evidence chain when explaining why we recommend a model:

1. **Baseline:** [November comparison](../results/2026-11-28_13-00-22-945575/classification_cv.csv)
   and its summary establish the original models/settings. The [December rerun](../results/rolling_calendar_2026-12-09_01-52-21/fold_results.csv)
   adds training gaps and four feature variants. Filter `variant=baseline` before
   discussing the original-feature rerun. These are separate records: XGBoost F1
   is 0.7134 in November and 0.7121 in December; do not overwrite either result.
2. **Feature candidates:** [selection by fold](../results/rolling_calendar_2026-12-09_01-52-21/selected_new_features.csv)
   and the four saved `*_config.yaml` snapshots distinguish offered features from
   retained features. A column being offered is not proof every model used it.
   The best averages variant scored 0.7397 with oblique RF but retained a large
   gap (0.2603); a small F1 gain alone did not settle the model choice.
3. **Regularization:** the five linked summaries below compare each tuned model
   against its own thirteen-candidate baseline. `outer_results.csv` preserves
   years, train/validation sizes, parameters, and selected trial; `trials.csv`
   records the search. Earlier `tuning_regularization_*` runs enforce a training
   ceiling/gap rule. Finalist analysis instead maximizes inner validation F1;
   these procedures cannot be described as the same search.
4. **Thresholds:** stored outputs of notebook code cell 12 (zero-based cell index)
   compare 0.50 with inner-selected thresholds on the same fitted models. Parameters
   and preprocessing are not reselected using outer-year outcomes. This isolates
   the decision-rule comparison from refitting differences, while repeated research
   choices can still adapt to the overall development record. A lower threshold
   changes the precision/recall trade-off, not the ranking metric for fixed scores.
5. **2024:** the `tuning_finalist_holdout_*` CSVs contain fixed-0.50 results.
   Notebook code cell 14 records the later selected-threshold comparison. The
   5,403 training purchases precede the 757 evaluated purchases, with the embargo;
   nevertheless prior review of 2024 means the later comparison is exploratory.
   Temporal separation prevents direct label leakage but cannot undo analyst
   adaptation to a previously inspected holdout.
6. **Kaggle:** five `kaggle_submission_finalists_<model>.csv` files contain labels,
   not local evaluation truth or probabilities. Public scores are reported in the
   notebook/report and cannot be recomputed from those files alone. Refit uses
   6,469 eligible labels before the prediction period; it creates predictions,
   not another unbiased evaluation. The original three submissions remain separate.

The original and rerun baseline support an RF F1 lead, whereas the gap and
threshold comparisons support regularized Logistic Regression as the company
recommendation. Interpretability here means accessible model coefficients, not a
completed explanation of coefficient effects or causal business value. CatBoost
at 0.450 is the five-finalist Kaggle recommendation (reported 0.80303). The earlier
oblique 0.81025 record uses different settings and has overfitting concerns; it is
not evidence that the final oblique model achieved that score.

**Likely challenge:** "Is the 2024 winner your independently validated best model?"
Answer: Histogram Gradient Boosting led the recorded exploratory 2024 comparison
at its selected threshold, but that year was revisited. Our evidence includes
multiple development years, training gaps, threshold sensitivity, and reported
Kaggle performance; none establishes universally best future performance.

**Likely challenge:** "Where is the final threshold result in this CSV?"
Answer: first identify the run and its `experiment`/`threshold` columns. Finalist
runner CSVs use 0.50. Later threshold results are preserved in executed notebook
outputs; the inventory and report explicitly separate them. Do not invent a
missing CSV or rerun training merely because an old diagnostic expects another path.

### Initial comparison: seven engineered candidates, threshold 0.50

Selected rows from the [recorded rerun](../results/rolling_calendar_2026-12-09_01-52-21/fold_results.csv)
and [classification report](classification.md):

| Model | Mean train F1 | Mean validation F1 | Mean gap |
| --- | ---: | ---: | ---: |
| Random Forest | 0.9035 | 0.7381 | 0.1654 |
| Oblique Random Forest | 1.0000 | 0.7338 | 0.2662 |
| Histogram Gradient Boosting | 0.8616 | 0.7219 | 0.1397 |
| CatBoost | 0.8269 | 0.7219 | 0.1050 |
| Logistic Regression | 0.7367 | 0.7165 | 0.0202 |
| Dummy | 0.7156 | 0.7097 | 0.0059 |

The large forest gaps motivated regularization studies. Logistic Regression was a
simpler low-gap reference, not the initial F1 winner.

### Five-finalist analysis: thirteen candidates, fixed threshold 0.50

| Model | Tuned train F1 | Tuned validation F1 | Tuned gap |
| --- | ---: | ---: | ---: |
| Random Forest | 0.7571 | 0.7377 | 0.0195 |
| Oblique Random Forest | 0.7742 | 0.7350 | 0.0391 |
| CatBoost | 0.7826 | 0.7337 | 0.0489 |
| Logistic Regression | 0.7333 | 0.7302 | 0.0032 |
| Histogram Gradient Boosting | 0.7971 | 0.7293 | 0.0677 |

Primary saved summaries: [RF](../results/tuning_finalist_analysis_2026-12-09_03-28-01-070092/comparison_summary.csv),
[oblique](../results/tuning_finalist_analysis_2026-12-09_03-29-35-168661/comparison_summary.csv),
[CatBoost](../results/tuning_finalist_analysis_2026-12-09_12-55-32-106430/comparison_summary.csv),
[logistic](../results/tuning_finalist_analysis_2026-12-09_12-57-01-967165/comparison_summary.csv),
[histogram](../results/tuning_finalist_analysis_2026-12-09_12-54-54-664755/comparison_summary.csv).
The tuned forests had much smaller gaps than their same-feature baselines.
That is evidence about the explored settings, not proof that low gaps guarantee
future performance.

The notebook's subsequent inner-only threshold experiment produced mean outer F1
0.7471 for Random Forest, 0.7391 for Logistic Regression, 0.7363 for CatBoost,
0.7268 for Histogram Gradient Boosting, and 0.7250 for Oblique Random Forest.
The threshold improved some models and harmed others. Source:
[executed classification notebook](../notebooks/classification_modeling.ipynb)
and its [reported interpretation](classification.md).

### 2024 follow-up and submission recommendations

The later comparison used 757 purchases from 2024 and 5,403 purchases eligible for
pre-2024 training. Threshold selection used inner windows of the eligible training
data. Nevertheless, the project had already reviewed 2024: this is an exploratory
follow-up, **not a fresh untouched final holdout**.

| Model | Frozen threshold | 2024 F1 at that threshold | Reported public Kaggle score |
| --- | ---: | ---: | ---: |
| Histogram Gradient Boosting | 0.450 | 0.7906 | 0.78802 |
| Logistic Regression | 0.425 | 0.7836 | 0.79136 |
| CatBoost | 0.450 | 0.7824 | 0.80303 |
| Random Forest | 0.425 | 0.7807 | 0.77750 |
| Oblique Random Forest | 0.500 | 0.7758 | 0.76530 |

Source: notebook and [classification report](classification.md). The saved
`tuning_finalist_holdout_*/comparison_summary.csv` files report the fixed-0.50
stage; they do not themselves contain every later optimized-threshold score.
Keep that provenance distinction when presenting these numbers.

CatBoost is the recorded Kaggle recommendation among these five finalists.
Regularized Logistic Regression is the recorded company recommendation, balancing
validation F1, a smaller train/validation gap, and the potential to inspect
coefficients. The latter is not a completed coefficient interpretation study.
Random Forest still has the highest reported threshold-tuned mean development F1.
An earlier oblique submission reportedly reached 0.81025, but it belongs to a
different configuration/round with substantial overfitting concerns; it is not the
same as the five-finalist oblique result above.

**Challenge:** why don't the winners agree? Different periods, thresholds, selected
features, and evaluation populations measure different things. Public-leaderboard
selection adds another source of adaptation; no single score establishes universal
superiority or a causal business benefit.

## 14. Final refit and prediction

**Implementation:** `classification_delivery.py` and `imputation.TaskPipeline`.
Configuration: `classification_delivery`, `columns`, paths, and target horizon.

Run from the root with dependencies installed:

```bash
python -m src.classification_delivery train --profile finalists --model catboost
python -m src.classification_delivery predict --profile finalists --model catboost
```

The same profile supports `logistic_regression`, `hist_gradient_boosting`,
`random_forest`, and `oblique_random_forest`. Legacy commands remain supported;
omitting `--profile` selects legacy. Finalists require an explicit model name.

`delivery_config` copies the base configuration, offers the frozen thirteen-feature
list, overrides the selected estimator settings and threshold, and gives each
finalist separate artifact filenames. Parameters not explicitly overridden are
inherited from the base model configuration; the YAML profile is not a standalone
complete estimator specification.

| Finalist | Important frozen overrides | Threshold |
| --- | --- | ---: |
| Histogram Gradient Boosting | max_leaf_nodes=4, min_samples_leaf=60, max_iter=50 | 0.450 |
| Logistic Regression | C=0.0010286911464514252 | 0.425 |
| CatBoost | depth=4, iterations=100, l2_leaf_reg=13.572064879302673 | 0.450 |
| Random Forest | max_depth=3, min_samples_leaf=37 | 0.425 |
| Oblique Random Forest | estimator__tree__max_depth=3, estimator__tree__min_samples_leaf=25 | 0.500 |

`train_classifier` reads the training CSV, prepares dates, and requires valid
binary labels plus `purchase_date + 90 days < 2025-05-24`. The recorded submission
refit population is 6,469 purchases. This can include the former holdout because
selection/evaluation is over and the purpose is submission training. It is not
leakage into an evaluation that is still claimed independent.

`TaskPipeline.fit` builds `FittedTaskFeatures`, obtains its eligible training mask,
constructs the configured estimator, applies overrides, and fits the estimator.
Local imports deliberately avoid the imputation/selection dependency cycle.
`TaskPipeline.predict` returns class-1 probabilities, or nonnegative spending
predictions for its implemented regression path. It requires a compatible complete
fitted layout; older incomplete layouts fail with a retraining instruction.

The saved object contains a configuration snapshot, imputer/history, engineering
medians, encoders, scaler, optional detector, selected column names, and estimator.
Saving only the estimator would lose the training feature contract.

`write_submission`:

1. Loads the persisted pipeline and uses its stored threshold/start/target settings.
2. Reads test and sample IDs as strings; checks uniqueness, missing IDs, exact
   membership, and expected sample columns.
3. Rejects test dates earlier than the saved prediction start; missing dates are
   handled by the fitted preparation rather than automatically dropping prediction rows.
4. Reorders test rows to sample order and predicts without labels or refitting.
5. Requires one finite probability per ID, thresholds with `>=`, and writes atomically.

Finalist paths are `models/classification_finalists_<model>.joblib` and
`results/kaggle_submission_finalists_<model>.csv`. Recorded submissions contain
986 predictions. Current output paths come from the invoked configuration, while
the learned prediction contract comes from the saved model configuration.

These commands implement Classification batch delivery. The current integration also has a local API and browser interface, conditional Regression and combined batch CLI. Provisioned artifacts are private and ignored by Git; a source-only clone needs an approved distribution mechanism.

## 15. Regression: conditional spending and corrected evidence

The full [Regression report](regression.md) separates the original team's work, corrected tuning, historical 2024 and the final candidate. The target is observed next-90-day EUR spend among actual returners with known spend. Numeric preparation can use all mature historical purchases; supervised selection, categorical fitted state and estimator use eligible returners. Strict temporal folds require each training purchase plus 90 days to precede the next validation start. Inner features and Regression RFECV encoders are fit locally: no inner validation predictors or labels fit those stages. The first two 2020 nested fits lacked the required two RFECV subfolds, so the corrected predeclared outer evaluation uses 2021-2023.

The corrected nested procedure pooled 1,144 outer-validation rows: RMSE EUR 2,194.86, MAE EUR 1,297.14 and R2 0.4641, with alpha selected separately in each outer fold. It is not a score for the final candidate. A later pre-2024 inner study chose alpha 100 (mean RMSE EUR 2,073.55 versus EUR 2,077.51 for 28.4846). The mature final fit used 6,469 raw purchases, of which 3,425 eligible returners trained Lasso; 34 columns survived selection and 11 coefficients are nonzero. Phase 9H reproduced its fitted state and predictions numerically; joblib byte hashes differ. The older 2024 result was previously consulted and is not an independent final evaluation.

Classification and Regression training entry points are [classification_delivery.py](../src/classification_delivery.py) and [train_regression_candidate.py](../src/train_regression_candidate.py), respectively. The former uses the frozen finalist profile; the latter uses [regression_training.yaml](../regression_training.yaml). Each saves fitted preprocessing and estimator. [combined_delivery.py](../webapp/combined_delivery.py) and [combined.py](../webapp/backend/combined.py) load the saved models: probability >= 0.425 triggers a conditional EUR prediction; otherwise spend is null. A predicted return is not the same population as an actual returner, and conditional spend is not multiplied by probability.

## 16. Diagnostics and explainability status

[Classification SHAP](../webapp/backend/explanations.py) uses a fixed 5,634-purchase pre-2024 reference and explains model log-odds. [Regression SHAP](../webapp/backend/regression_explanations.py) uses 2,997 observed returner purchases through 2023, independently explains the 34 selected transformed Lasso columns in EUR, and checks raw baseline plus contributions. A separate adjustment reconciles clipping to zero. Global grouped importance sums signed encoded contributions per purchase before taking absolute values and averaging. Both are model- and reference-dependent, not causal or independent evaluation scores. The fitted models also used later mature purchases than these historical reference cohorts.

Historical [temporal diagnostics](temporal_validation.md) and permutation/native feature importance remain useful supporting work. Threshold/calibration diagnostics do not establish calibrated probabilities. Scenario Lab changes selected permitted purchase categories against a locked snapshot; sensitivity is not causal uplift and commercial feasibility is not inferred. Customer Explorer is a read-only coded catalogue: registration year and territory do not establish tenure or geography. Neither feature changes the saved models.

## 17. Verification, compatibility, and limitations

Use the explicit commands in [tests/README.md](../tests/README.md). The principal
pytest selection covers shared pipeline contracts, consensus, cache invalidation,
calendar boundaries, and regularization policy. Standalone modules cover full
temporal preparation, imputation, anomalies, and temporal windows. The legacy
`python -m tests` runner launches scripts, including holdout/full-data checks, but
does not execute ordinary pytest functions; it is not the development test command.

### Saved-results consistency audit (current checkpoint)

The branch contains PR #12's merge `9ee7c78`; remote `main` was verified at that
commit during the audit. The 77 added result files and the complete tracked result
artifact set are preserved; only `results/README.md` is updated as documentation.
Configuration, operational `src/` modules, model choices, and regression code are
outside the seven-file fix scope. No historical training, notebook execution,
submission regeneration, or new leaderboard verification is part of this audit.

The read-only inventory found 244 tracked result files, including 162 CSVs. The
32 score CSVs with unique fold/model keys support the auditor's pivots; multi-run
files with repeated keys must remain separate. Ten finalist summary F1 means were
checked against their outer rows. All eight submissions have 986 binary labels
in sample-ID order. Raw development loading excludes 2024 and later; validation
remains expanding 2020-2023 with the strict 90-day label-availability rule.

The pre-fix audit executed 47 pytest tests and two subtests, plus inner-CV,
sliding-window, categorical-temporal-safety, and imputation contract modules.
These include shared regression eligibility and serialization checks, not a final
regression experiment. Current-fix verification adds explicit auditor validation
and score-only CLI checks: **56 tests and two subtests passed**. All 32 compatible
existing score CSVs passed the actual score-only audit. Root CLI invocations passed
for both original and rerun baseline CSVs; the combined four-variant CSV failed
with the intended ambiguity error. No historical results were rewritten.
The nine auditor-specific tests also passed when repeated after the final test
assertion review. Content-hash comparisons (accounting for Git line endings)
confirmed all 243 protected tracked result files unchanged, including all 77
PR #12 additions. Changed-document local file links resolve. The optional
feature-inspection calculations have an identical AST to the pre-fix version.

All 24 source/experimental modules imported successfully after the fix;
operational delivery/evaluation/tuning and experimental rolling/calendar/audit CLI
help also passed. These checks are distinct from the earlier migration's main-body
and Windows spawn checks below, which were not newly repeated here.

At that historical checkpoint there was no provisioned `models/` directory. Finalist paths were
configured outputs; matrix caches are not delivery objects.
Prior reload/reproduction claims describe historical checks. Current delivery
prediction and byte-for-byte regeneration are not verified without compatible
binaries; no training was authorized for this saved-results audit.

To inspect existing scores without fitting preparation:

```bash
python -m experiments.audit_models --results results/2026-11-28_13-00-22-945575/classification_cv.csv --scores-only
```

The source is mandatory and printed. Missing columns/keys, empty data, repeated
fold/model pairs, and nonnumeric/nonfinite/out-of-range scores fail explicitly.
No automatic discovery, schema relabelling, aggregation, or result writes occur.
Without `--scores-only`, preserved feature preparation is separately labelled as
current-config inspection; its fitted feature counts do not describe the selected
historical run. That paragraph described the old classification-only checkpoint; the current integrated status is in sections 1, 15 and 16.

### Standalone-experiment migration verification

Ten standalone runners were moved from `src/` to top-level `experiments/` without
forwarders or an extra initializer. All fourteen remaining core files were
byte-for-byte identical to commit `09d0554`; every source owner used by the tuning
fingerprint stayed in place and unchanged. The moved executable ASTs and function
docstrings were preserved, apart from updating the missing-prediction-file error
instruction to the new experimental command. Numbered headers remain unchanged;
the rolling/calendar module's command example now uses `experiments.*`.

Every moved entry point was exercised from the repository root, not merely
imported. Nine main bodies used controlled development inputs, temporary outputs,
and substituted expensive estimator/selector work. Their 22 generated CSV tables
matched the pre-move reference implementations; the audit, which prints rather
than writes a result table, reached its final feature-count output in both runs.
These are entry-point/output-contract smoke checks, **not full historical numerical
experiment reruns**. They do not establish new scientific findings.

The rolling/calendar comparison used its actual CLI with two real Windows
`spawn` workers over four fixture-backed resumed variants. The three generated
aggregate tables (192 fold/model rows, 48 comparison rows, 96 feature-retention
rows) matched the pre-move script after sorting row order. This verifies importable
worker functions, pickle/spawn execution, the module guard, and cached-resume
aggregation; it does not claim a fresh four-variant training run was completed.

The operational pytest selection passed **47 tests and two subtests**. All four
saved classification fold matrices transformed identically, and five complete
persisted finalist pipelines loaded normally with identical labels and probability
differences <=1e-12 (the familiar forest roundoff was 3.33e-16). Operational CLI
help/options remained available. No delivered model class was relocated, no model
parameter/configuration changed, and all verification artifacts were temporary.

Seven standalone verification modules also passed: full temporal preprocessing,
anomaly contracts, inner CV, imputation/persistence contracts, sliding windows,
cache reuse, and categorical temporal safety. Full temporal preprocessing covers
classification and regression over all four years. Numerical-library thread counts
were limited in the subprocess environment for these checks; no configured model
parameters or algorithm settings were changed. Tests and notebook code were not
modified by the migration.

At the migration checkpoint, the default `experiments.audit_models` invocation reached the
expected score-file read but could not complete because `results/classification_cv.csv`
was absent. That pre-existing input-path assumption has since been replaced by
explicit `--results` selection (see the saved-results audit above). The migration
fixture-backed complete entry point passed. Other research commands
also require their experiment-specific data/settings; successful import or `--help`
alone would not establish a successful research run.

External imports/commands using the old ten `src.<runner>` paths must change to
`experiments.<runner>`; no forwarding aliases are supplied. Core `src.*` commands
are unchanged. Future regression integration must account for the runner move,
particularly changes to `run_feature_selection.py`; no colleague branch or
regression implementation was modified. Earlier verification records below refer
to the repository layout and checks at their respective historical checkpoints.

### Earlier documentation/navigation verification

The subsequent documentation-only pass adds conceptual headers to all 24 source
modules and complete contracts for 143 top-level definitions/non-constructor class
methods. An AST comparison against commit `b354d9a`, excluding only docstrings,
confirmed identical executable statements, imports, signatures, and defaults.
Constructor parameters are documented on classes. The Python file count stays 50.

The existing pytest selection passed **47 tests and two subtests**. Four standalone
checks also passed: inner temporal CV, sliding windows, cache reuse, and categorical
temporal safety. Imports and the map/guide link targets were checked. No model
retraining or historical experiment rerun was needed for unchanged executable
code; the earlier structural-refactor evidence below remains separately labeled.
Source-text fingerprints intentionally change with these docstrings, invalidating
old prepared caches. Generated CLI help reflects the new descriptions; option
parsing and algorithm behavior are unchanged.

### Structural refactor verification evidence

The explicit pytest suite passed **47 tests and two subtests** (the original
baseline passed 44 tests and two subtests; three cases were added by parameterizing
the existing fingerprint check over the consolidated source owners). All 115
original top-level source function/class definitions were compared structurally;
their bodies are preserved apart from documentation. Notebook outputs, metadata,
and calculations were preserved; only affected imports changed.

Seven standalone contract modules also passed: `test_full_temporal_preprocessing`,
`test_outliers`, `test_inner_cv`, `test_imputation_contract`, `test_sliding_window`,
`test_tuning_cache`, and `test_categorical_temporal_safety`. The first checks both
tasks across all four years; the others exercise anomaly rebuilding, imputation
variants, persistence, strict historical recovery, temporal boundaries, and cache
reuse. Longer checks emitted sklearn parallel-configuration propagation warnings;
no library implementation was changed to suppress them. Every remaining source
module imported successfully, and help checks passed for the six argparse CLIs.

The legacy full-data aggregate runner and every historical experiment/full tuning
study were not rerun. Original delivered model binaries were absent from this
checkout; the compatibility check below uses pipelines captured with the
pre-refactor implementation, rather than claiming arbitrary historical binaries
were tested. Configuration, dependencies, datasets, and recorded artifacts were
left unchanged. All new model/cache/submission verification outputs were temporary.

A fresh pre-refactor reference captured real selector decisions and all twelve
classifiers on all four development folds. The consolidated implementation produced
exactly equal selected train/validation DataFrames and identical metric dictionaries;
prediction probabilities matched within absolute tolerance 1e-12. Expanding/sliding
outer and tuning-inner indices, boundaries, and a fixed-version cache key also
matched exactly. Reference models and generated artifacts were held outside the
repository in temporary storage.

All five finalist pipelines captured with the pre-refactor implementation also
loaded under the consolidated modules and predicted without labels. Their
thresholded labels were identical. Random Forest probabilities differed by at most
3.33e-16; repeated predictions by the same restored forest showed the same scale
of variation. An initial zero-tolerance assertion therefore failed; the persistence
check uses 1e-12 absolute probability tolerance plus exact label equality. The other
four pipelines reproduced their stored probabilities exactly in that check.

The actual CatBoost finalist train/save/reload/predict path was also exercised on
6,469 eligible purchases. Its 986-row submission was **byte-for-byte identical** to
the recorded `kaggle_submission_finalists_catboost.csv`. This is a local output
reproduction, not a new verification of the public leaderboard score.

Historical reproduction has a separate caveat: the fresh **pre-refactor** reference
did not match all metrics in the December four-variant run. Differences above 1e-12
occurred in 44 of 240 metric values, involving Histogram Gradient Boosting, XGBoost,
LightGBM, and some Logistic Regression probability metrics. The largest absolute
metric difference was about 0.02242; the Random Forest mean F1 reproduced
0.738108530484829. These differences predate consolidation. Their cause was not
established, so do not attribute them to a particular library/threading effect or
claim every historical score was reproduced. The controlled before/after comparison
and exact CatBoost submission check are the evidence for unchanged refactor behavior.

The structural changes preserve function/class bodies, configured algorithms, and
fitted model class locations. Imports change as follows:

```text
src.feature_engineering.* -> src.fold_preprocessing.*
src.tuning_validation.make_inner_folds -> src.validation.make_inner_folds
src.tuning_cache.TuningCache -> src.tune_models.TuningCache
```

External scripts with old imports need updates. No forwarding files or import hooks
are supplied. Existing delivered model class paths remain unchanged. A separately
pickled moved function or `TuningCache` manager would need explicit migration;
the inspected model-saving path does not serialize those as standalone objects.
Historical `TaskPipeline` layouts already rejected before this refactor remain
rejected. Compatibility is not a promise to load arbitrary versions of sklearn
objects across environments.

Remaining limitations worth stating without prompting:

- Earlier EDA saw full training data; later development-only safeguards do not
  retroactively erase that exposure.
- Later 2024 follow-up is exploratory because that holdout had already been reviewed.
- Reusing development scores to choose features, consensus, models, and search
  directions can make the final reported development estimate optimistic.
- Same customers can appear at later dates; this estimates later-purchase
  prediction, not a customer-disjoint cold-start generalization guarantee.
- Source historical windows are supplied; splitting alone does not audit their
  complete construction/provenance.
- Query rows never donate history, preserving batch independence but potentially
  omitting new history in a live stream.
- Diagnostic calibration plots do not establish calibrated probabilities.
- Some YAML fields describe historical intent rather than active orchestration;
  trace the consuming function before claiming a switch changes behavior.
- Historical result configurations differ from the current defaults; keep the run
  context with any number presented.
- Local Regression and SHAP are implemented; independent evaluation, distribution, operational hosting and final release are not established.

For extending the guide, add new evidence with its configuration, population,
selection/evaluation role, and artifact paths. Do not overwrite historical findings
or convert preliminary evidence into a final result without a new validation basis.

## 18. Professor questions

| Challenge | Accurate answer and code to open |
| --- | --- |
| Why is a chronological split not enough? | A recent purchase's 90-day label may depend on future events. `validation.temporal_split` applies a strict label-availability embargo. |
| Why not fit the scaler or imputer once? | Their fitted statistics would include later validation predictors. `FittedTaskFeatures` and RFECV refit on each training portion. |
| Do validation rows update customer history? | No. `ImputationPreprocessor` stores training-only history; queries cannot donate to each other. |
| Are all zeros missing values? | No. Structural placeholders encode insufficient history; observed zeros can be valid. `structural_masks` controls donor exclusion. |
| Are labels imputed? | No. Both targets are excluded from predictors/donors. Unknown spending labels are excluded from conditional supervised regression. |
| What does 2/4 consensus mean? | At least two rejection votes remove a column. Tentative Boruta outcomes are not rejections. Open `apply_consensus_selection`. |
| Is your RFECV ordinary sklearn RFECV? | The final selector explicitly evaluates RFE feature counts with independently prepared temporal inner splits. The older diagnostic uses sklearn RFECV differently. |
| Does an anomaly remove a customer? | No. It is an optional additional feature, currently off; LOF has distinct training/new-row scoring. |
| Why thirteen features in delivery but seven in config defaults? | Frozen finalist profiles override the offered feature list. Selection still decides retained encoded columns on the refit population. |
| Why prefer logistic if RF has higher development F1? | The recorded company recommendation weighs its smaller gap and interpretability potential. It is a trade-off, not a claim logistic wins every metric. |
| Did threshold tuning use 2024 outcomes? | The stated selection uses pre-2024 inner windows, but the later 2024 comparison is still exploratory because the holdout had already been inspected. |
| Are PR-AUC and average precision identical in general? | No. This code's `pr_auc` key calls `average_precision_score`; name the actual implementation. |
| Is CatBoost using native categories? | No. In the shared pipeline it receives the encoded numeric matrix. |
| Is the oblique model a special tree library? | It is `BaggingClassifier` over sparse random projection plus decision tree pipelines in `models.oblique_random_forest`. |
| Why train on former holdout data for Kaggle? | After selection/evaluation, refit uses all labels available before the test period; it does not create another unbiased score. |
| What does `TaskPipeline.predict` return? | Classification probabilities. `write_submission` applies the stored threshold and sample ordering. |
| Does a smaller gap prove generalization? | No. It can reflect complexity or temporal population differences; validation level and later evidence also matter. |
| Is regression finished? | Conditional Lasso training, combined inference and SHAP are implemented and reproduced locally. Independent later evaluation, portable evidence and release remain open. |
| Is the project deployed? | A local FastAPI service, UI and batch CLIs exist. Public hosting, access control, private provisioning and release acceptance are separate unresolved matters. |
| Are importance results causal? | No. SHAP and historical importance describe a fitted model relative to a reference distribution; they do not establish the effect of an intervention. |

## 19. Brief presentation route and future additions

Any student can use this end-to-end ten-minute route: objective/data/status (1 min),
temporal split and label availability (1 min), cleaning/engineering/encoding (2 min),
selection and shared fitted state (1.5 min), models/tuning/evidence (2 min),
saved prediction contract (1 min), and limitations/unfinished components (1.5 min).
This is a navigation aid, not a division of knowledge among students. Everyone
should be able to open the core functions in section 2 and defend the whole path.

Keep the integrated status and provenance updated when reviewed release evidence becomes available. Keep classification's historical experiments
and the distinction between exploratory and independent evaluation intact.


## 20. Regression defense questions

| Question | Concise answer and evidence |
| --- | --- |
| Why Lasso rather than Random Forest or CatBoost? | The original team found competitive temporal RMSE, relative stability and interpretability; historical tree tuning was inconsistent. Corrected equal-budget tree comparisons have not been run, so superiority is not established. [Evidence](regression.md). |
| What is R2? | One minus the model squared error divided by the evaluated target's squared deviation from its mean. It can be negative and depends on target variance. |
| Why not compare 0.464 with 0.593 as like-for-like? | 0.464 is pooled corrected nested 2021-2023, with per-fold alpha choice; 0.593 is a previously consulted 2024 historical follow-up using a different fit, population and protocol. |
| What caused nested leakage and how was RFECV fixed? | Outer-fit imputation, encoding and supervised feature selection had seen inner validation rows/labels. Each inner fold now fits independently; Regression RFECV uses its own encoder and local schema. [Code](../src/tune_regression.py). |
| Why alpha 100? | Pre-2024 inner mean RMSE was EUR 2,073.55 versus EUR 2,077.51 for 28.4846. The EUR 3.95 gap is small and not proof of material superiority. |
| Why 34 features but 11 nonzero coefficients? | Consensus retains 34 transformed columns; Lasso's L1 penalty can set fitted coefficients of some retained columns exactly to zero. |
| How is temporal leakage prevented? | Label maturity is strictly before each cutoff; fold-local fitted state uses training history and no validation labels. Supplied rolling-history provenance and earlier full-data EDA remain caveats. |
| Why train on observed returners? | The target is conditional on actual return and known spend. Unknown targets are not zero and are not imputed. |
| Why is non-return spend null? | The classifier did not trigger a conditional Regression prediction; null avoids misrepresenting an inapplicable output as a zero model estimate. |
| How does Regression SHAP reconstruct EUR? | Fixed-reference baseline plus signed contributions equals raw Lasso output; separately report the adjustment to nonnegative clipped spend. |
| Why underpredict high spenders? | Observed high-band bias is negative in saved folds. Scarce tail examples, regularization and drift are hypotheses; the evidence does not establish a unique cause. |
| How is Classification preserved? | A saved independent classifier produces the same probability and threshold decision; Regression is gated after it. Prior 9H checks matched all 986 saved probabilities and decisions. |
| What can be claimed about holdouts? | 2024 was previously inspected, 2021-2023 guided development, and unlabeled competition data cannot yield local test RMSE/MAE/R2. No independent later estimate is established. |
