# ETAI Group 13 --- Regression: Results, Decisions and Next Steps

**Target:** `spend_next_90d` (90-day horizon) · **Primary metric:** RMSE (also MAE, R²) · **Validation:** expanding window, folds 2020–2023, 90-day embargo · **Holdout:** 2024 (not used yet) · **Last update:** 11 December 2026

**Main runs:** initial benchmark `2026-11-28_19-25-14-665234`; Experiments A and B `2026-11-30_11-16-25-401046` and `2026-11-30_11-17-33-769682`; baseline v2 `2026-12-09_11-46-22-668398`; feature selection 9–10 December (Section 5).

------------------------------------------------------------------------

## 1. Objective and scope

The goal is to predict how much a customer will spend in the 90 days after a purchase. Only customers who returned and have a known future spend are used to train and validate the regressor, so it estimates spending **conditional on returning**. At prediction time the classifier decides who is expected to return, and the regressor is applied only to those customers.

## 2. Current state in one table

| Topic | Decision or result | Section |
|---|---|---|
| Target form | Euros. The log target did not improve RMSE for any model | 4 |
| Data cleaning | Rule for inflated `prior_mean_purchase_value` (regression only) | 3 |
| Linear models | `alpha` chosen by cross-validation inside each training fold (`ridge_cv`, `lasso_cv`) | 3, 4 |
| Feature selection | Consensus selection (2 of 4 selectors reject), fitted per fold on `log(1 + spend)` | 5 |
| `warehouse`, `commercial_zone`, `document_series` | Candidates; discarded by the selection in every fold | 5.3 |
| Leakage and availability | Audited; no leakage found; automated in `tests/test_leakage_audit.py` | 6 |
| Best model so far | Lasso CV (RMSE EUR 2,045), tied with Ridge CV, Random Forest and CatBoost within the noise | 4, 5.2 |
| Not done yet | Tuning, final model, 2024 holdout, error analysis of the final model, delivery, client interface, SHAP and LIME, README | 7 |

------------------------------------------------------------------------

## 3. Setup and data preparation

### 3.1 Validation

Expanding-window temporal cross-validation with a 90-day embargo. Preprocessing, feature engineering, selection and models are fitted on each training fold only. The 2024 holdout is excluded from all development work.

| Fold | Training rows | Validation rows |
|---|---:|---:|
| 2020 | 1,362 | 393 |
| 2021 | 1,706 | 419 |
| 2022 | 2,159 | 295 |
| 2023 | 2,503 | 430 |

### 3.2 Metrics and target

RMSE is the primary metric; MAE and R² are secondary. The target is strongly right-skewed (mean EUR 1,921.53, median EUR 985.74, tail above EUR 25,000). The large values are real customers and were not removed; they make RMSE sensitive to a few observations.

### 3.3 Regression-specific preparation

-   **Inflated `prior_mean_purchase_value`:** 46 training rows had a mean 8.5 to 24.8 times too high (7 in the test set). A mean cannot exceed the historical maximum, so these values are treated as missing and recomputed as total spend divided by purchase count. The rule applies to regression only; classification is unchanged.
-   **`spend_365d`:** values above `prior_total_spend` (including the placeholder 1,000,000,000) are handled by the `invalid_values` rule.
-   **Engineered features:** the shared set plus nine regression-only features (`expected_spend_90d`, `spend_per_year`, `recent_count_x_value`, `max_vs_mean`, `min_vs_mean`, `spend_trend`, `recent_spend_share`, `margin_pct`, `gap_cv`) and six features that classification switched off globally (they are re-enabled for regression through `regression_features`).

------------------------------------------------------------------------

## 4. Baseline v2 results and target transformation

Run `2026-12-09_11-46-22-668398`, mean of the four folds, target in euros, before feature selection.

| Model | RMSE | RMSE std | MAE | R² |
|---|---:|---:|---:|---:|
| **Lasso, `alpha` by CV** | **2,064.54** | 338.9 | 1,323.20 | 0.3685 |
| Ridge, `alpha` by CV | 2,069.76 | 299.4 | 1,335.94 | 0.3646 |
| CatBoost | 2,098.35 | 510.3 | **1,295.23** | **0.3814** |
| Random Forest | 2,105.93 | 522.7 | 1,301.30 | 0.3627 |
| Lasso, `alpha` = 1.0 | 2,121.03 | 289.2 | 1,379.93 | 0.3172 |
| HistGradientBoosting | 2,147.52 | 492.6 | 1,335.95 | 0.3449 |
| LightGBM | 2,199.57 | 471.3 | 1,387.77 | 0.3117 |
| XGBoost | 2,199.84 | 495.5 | 1,361.47 | 0.3159 |
| AdaBoost | 2,219.21 | 512.1 | 1,524.84 | 0.3003 |
| Dummy (mean) | 2,694.66 | 658.5 | 1,759.02 | -0.0158 |

-   Choosing `alpha` by cross-validation improved Lasso from RMSE EUR 2,121.03 to EUR 2,064.54 (MAE from EUR 1,379.93 to EUR 1,323.20).
-   The first four models are tied: the gap is about EUR 40 against fold-to-fold standard deviations of EUR 300 to 520. The best model changes with the fold (linear models in 2021 and 2023, tree models in 2020 and 2022). The linear models are the most stable.
-   All real models beat the dummy baseline (CatBoost reduces the RMSE of the mean predictor by 22%).
-   CatBoost and LightGBM are outside the lectures: any reported result with them must be explainable in the defense.

**Target transformation.** A `log1p` target (with the back-transformation clipped to the training range) did not improve RMSE for any model. For linear models it was clearly worse (Lasso CV EUR 2,496.85 against EUR 2,064.54). For tree models it only trades RMSE for MAE (Random Forest MAE EUR 1,248.69 against EUR 1,301.30, RMSE EUR 2,262.96 against EUR 2,105.93), because it predicts closer to the median. The bias correction (`log_smeared`) made results worse. **Decision: the target stays in euros.** `log_clipped` remains available in the configuration; `log_smeared` is not used.

------------------------------------------------------------------------

## 5. Feature selection

### 5.1 Method

Regression uses the same consensus selection as classification, with regression versions of each selector: `mrmr_regression`, a Random Forest regressor for Boruta and for RFECV (scored with R²), and Lasso (`regression_alpha: 0.01`). Selection is fitted inside each fold on returners with known spend, with `log(1 + spend)` as target. A feature is removed when at least two of the four selectors reject it (`apply_threshold: 2`).

### 5.2 Consensus threshold

LassoCV (euros), same folds:

| Strategy | Mean RMSE (€) | Mean MAE (€) | Mean R² | Mean features |
|---|---:|---:|---:|---:|
| No selection | 2,064.5 | 1,323.2 | 0.369 | 82.3 |
| Consensus 4/4 | 2,063.4 | 1,324.0 | 0.369 | 73.3 |
| Consensus 3/4 | 2,040.6 | 1,306.1 | 0.389 | 49.3 |
| Consensus 2/4 | **2,040.7** | **1,301.0** | **0.393** | **27.3** |

Consensus 2/4 gave the lowest RMSE for most models. The gains are small against the variation between folds; the main benefit is a feature set about 67% smaller with equal or slightly better performance. With the three variables below as candidates, the run with consensus 2/4 gives (RMSE in euros, mean of folds): Lasso CV 2,045.4, Ridge CV 2,046.1, Random Forest 2,096.6 and CatBoost 2,108.3, with 30, 30, 32 and 20 selected features per fold.

### 5.3 `warehouse`, `commercial_zone` and `document_series`

Experiments A (included) and B (removed) in November showed no measurable impact: the largest change in RMSE was about EUR 22 for the valid models, against fold standard deviations of EUR 218 to 760, with mixed signs. The three variables were then removed by hand. **On 10 December the manual removal was deleted** (together with `drop_columns_by_task`, `remove_variables`, `task_variables_to_remove` and `tests/test_task_feature_removal.py`), so the selection decides. A manual removal is only standard for variables that are invalid or unavailable at prediction time; for anything else a validated criterion applied inside each fold is preferable and consistent with classification.

| Variable | Candidate columns | Rejected in | Mean rejection votes (of 4) |
|---|---|---|---:|
| `warehouse` | Warehouse 1, Warehouse 3, Unknown | 4 of 4 folds (all columns) | 3.50 |
| `commercial_zone` | Zone 4, Other (rare zones grouped) | 4 of 4 folds | 3.50 |
| `document_series` | Series 1, Series 3 | 4 of 4 folds | 2.75 |
| `document_series` | Series 2 (present in 2 folds only) | 2 of 2 | 3.00 |

**Drift over time** (a reason against these variables that the selection cannot see, because it only uses 2020–2023):

| Variable | Train | Test (May 2025 – Oct 2026) |
|---|---|---|
| `document_series` | Series 1 until 2021, Series 2 since 2022 (behaves like a time marker) | 100% Series 2 (constant) |
| `commercial_zone` | 92–99% Zone 4 | Zone 4 falls to 51% in 2026; Zone 1 (36%) and Zone 5 (4%) never appear in training |
| `warehouse` | 97% Warehouse 1 | Unchanged, except 7 rows of a new Warehouse 2 |

No invalid values were found in the three variables; their only issue is missing values (`warehouse` 4.0% in train and 3.0% in test, the others 1.0% in train and none in test), already handled by the pipeline. Classification keeps `document_series` and `commercial_zone` as candidates and may be exposed to the same drift; this should be raised with the classification owners.

### 5.4 What the selection removes

Summary of `feature_stability.csv` (91 candidate columns, four folds, rejection by at least two selectors):

| Group | Columns |
|---|---:|
| Rejected in all four folds | 51 |
| Rejected in one to three folds (unstable) | 25 |
| Never rejected (stable core) | 15 |

-   **Stable core (15):** `spend_per_year`, `spend_365d`, `prior_total_spend`, `recent_count_x_value`, `days_until_easter`, `spend_180d`, `margin_pct`, `value_per_line`, `purchases_per_year`, `expected_spend_90d`, `min_vs_mean`, `gap_cv`, `days_until_christmas`, `avg_purchase_value_365d` and `N_ Detalhes`.
-   **Rejected in all folds (51):** most calendar columns (day of week and month), the three variables above, rare categories of `payment_type` and `salesperson`, `frequency__transport_method`, and 20 numeric columns (the invoice totals `Total Bruto`, `Total Imp_`, `Total a Pagar`, `Total Portes`, `Total Desc_ Global`, `Custo`, plus `purchase_year`, `customer_tenure_days`, `purchase_count_365d`, `max_vs_mean`, `spend_trend`, `recent_spend_share` and others).
-   **Consistency with the ablation of the nine regression features:** `spend_per_year` and `expected_spend_90d` were the most important there and are never rejected; `max_vs_mean`, which added nothing, is rejected in every fold. `purchase_year` is rejected in every fold, which settles the open question about keeping it.

**Limits.** Half of the columns rejected in all folds have only 2.0 to 2.5 rejection votes, close to the threshold, so those decisions are less firm than those for `warehouse` and `commercial_zone`. RFECV kept almost everything in three of the four folds (89/89, 89/89, 64/90; 26/91 in 2023), so the cut comes mainly from mRMR, Boruta and the Lasso. The final list will come from fitting on the full development period and must be recorded when the final model is trained.

[Feature stability](../results/regression_feature_selection_2026-12-10_22-30-58-860539/feature_stability.csv) · [2/4](../results/regression_consensus_2of4_2026-12-09_23-55-38-058997/regression_summary.txt) · [3/4](../results/regression_consensus_3of4_2026-12-10_00-19-37-740676/regression_summary.txt) · [4/4](../results/regression_consensus_4of4_2026-12-10_00-30-23-412752/regression_summary.txt) · [No selection](../results/regression_no_selection_2026-12-10_00-00-09-990554/regression_summary.txt)

------------------------------------------------------------------------

## 6. Audit of feature availability and leakage

**Question.** Is every feature known at the moment of the purchase, and does any feature contain information from the 90 days that the target measures?

**Method.** Tests that recompute the historical columns from the purchases of each customer, plus a review of the formulas of the engineered features. Each row is a purchase; the prediction point is that purchase. The exploratory run used the whole `train.csv` (6,469 rows, 607 customers, including 2024) only for structural checks and correlations; no modelling decision depends on it. The same checks are repeated as `tests/test_leakage_audit.py`, which uses the development years only (the holdout is excluded) and reads only the header of `test.csv`. It protects classification as well, since both tasks share these columns.

| Check | Result |
|---|---|
| `test.csv` has exactly the columns of `train.csv` except the two targets | Every feature is available when predicting new purchases |
| `prior_purchase_count`, `prior_total_spend`, `customer_tenure_days` along the purchases of a customer | 0% decreases |
| Increase of `prior_total_spend` between consecutive purchases against `Total a Pagar` of the first | 99.1% within EUR 0.5 (correlation 0.993) |
| `spend_30d`, `spend_90d`, `spend_180d` against the previous 30, 90 and 180 days | 99.2%, 98.3% and 97.0% match |
| The same columns against the **next** 30, 90 and 180 days | 0.1% to 0.2% match |
| `spend_next_90d` against the sum of the customer's later purchases in the next 90 days | 96.8% within EUR 1 (correlation 0.994) |
| Highest correlation of a feature with `spend_next_90d` among returners | 0.58 (`spend_180d`); no near-perfect predictor |

The rolling windows exclude the current purchase and the future, and `prior_total_spend` is the sum of earlier purchases only. All engineered features are formulas over fields of the same row (plus the calendar distance to Easter, Christmas and Black Friday); none uses the targets or other rows. Learned statistics (imputation, scaling, selection) are fitted inside each training fold, and the classification and regression pipelines share this code and its tests. `ID`, `customer_id` and `random_noise` are dropped.

**Data-quality findings (not leakage).** 54 rows (0.8%) have `spend_365d` above `prior_total_spend`, some with the placeholder 1,000,000,000; the regression `invalid_values` rule handles them. 15 rows (0.2%) have `spend_180d` above `spend_365d`; no rule covers this and the impact is negligible. 229 rows have `repeat_purchase_90d = 1` but a missing `spend_next_90d`; they are excluded from the regression sample.

**Limits.** The audit assumes the dataset is a complete record of each customer's purchases (supported by the 96.8% match of the target). The temporal safety of learned preprocessing is covered by the pipeline tests, not by this audit.

------------------------------------------------------------------------

## 7. Roadmap

| # | Task | Status |
|---:|---|---|
| 1 | Initial benchmark, ablation of the three variables, CatBoost and LightGBM | Done |
| 2 | Baseline v2 (`alpha` by CV, back-transformation) and data cleaning | Done |
| 3 | Feature selection for regression | Done |
| 4 | Leakage and feature availability audit | Done |
| 5 | Hyperparameter tuning of CatBoost and Random Forest (temporal validation, never on the holdout); the existing tuning engine supports classification only | To do |
| 6 | Final model selection (RMSE first; MAE, R², stability and simplicity as tie-breakers; compare fold by fold) | To do |
| 7 | Evaluation on the 2024 holdout (once), error analysis of the final model (residuals by spending range, high spenders, by fold), and comparison of spend for predicted returners against `P(return) x spend` | To do |
| 8 | `regression_delivery.py`: train and save the model, batch prediction file `ID, repeat_purchase_90d, spend_next_90d` for rows predicted to return | To do |
| 9 | Client interface, SHAP and LIME for both models, README (Mac and Windows), final zip | To do |

**Before the final delivery:** repeat the slow tests (`test_full_temporal_preprocessing`, `test_imputation_contract`, `test_feature_selection`); agree with the group on the final Kaggle model and on the drift of `document_series` and `commercial_zone` in classification.
