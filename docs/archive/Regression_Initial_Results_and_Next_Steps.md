> **Historical research record:** This is the original preliminary report from commit `1bfba08`. Its model choices, validation claims, 2024 holdout status, delivery instructions and roadmap are historical and superseded. The later audit found inner-validation leakage from outer-fitted preprocessing and supervised selection; the 2024 follow-up had already been consulted. The approved final Lasso uses alpha 100. Read the [current Regression report](../regression.md) and [corrected methodology](../../scientific_evidence/regression/methodology.md) before interpreting these results. Original links below reflect the historical tree and may refer to results not present in this checkout.

# ETAI Group 13 --- Regression: Results, Decisions and Next Steps

**Target:** `spend_next_90d` (90-day horizon) · **Primary metric:** RMSE (also MAE, R²) · **Validation:** expanding window, folds 2020–2023, 90-day embargo · **Holdout:** 2024 (not used yet) · **Last update:** 11 December 2026 (tuning added)

**Main runs:** initial benchmark `2026-11-28_19-25-14-665234`; baseline v2 `2026-12-09_11-46-22-668398`; feature selection 9–10 December (Section 5); tuning `regression_tuning_2026-12-11_12-49-52-447256` (Section 7).

------------------------------------------------------------------------

## 1. Objective and scope

The goal is to predict how much a customer will spend in the 90 days after a purchase. Only customers who returned and have a known future spend are used to train and validate the regressor, so it estimates spending **conditional on returning**. At prediction time the classifier decides who is expected to return, and the regressor is applied only to those customers.

## 2. Current state in one table

**Conclusion so far.** The models explain about 39% of the variation in spending (R² of 0.389 for the Lasso CV, RMSE of EUR 2,045) and perform alike within the variation between folds, so the leading candidate is the Lasso CV for its stability and interpretability, and the final choice is confirmed once on the 2024 holdout.

| Topic | Decision or result | Section |
|---|---|---|
| Target form | Euros. The log target did not improve RMSE for any model | 4 |
| Data cleaning | Rule for inflated `prior_mean_purchase_value` (regression only) | 3 |
| Linear models | `alpha` chosen by cross-validation inside each training fold (`ridge_cv`, `lasso_cv`) | 3, 4 |
| Feature selection | Consensus selection (2 of 4 selectors reject), fitted per fold on `log(1 + spend)` | 5 |
| `warehouse`, `commercial_zone`, `document_series` | Candidates; discarded by the selection in every fold | 5.3 |
| Leakage and availability | Audited; no leakage found; automated in `tests/test_leakage_audit.py` | 6 |
| Tuning | CatBoost and Random Forest tuned with nested temporal CV: gain of about EUR 40 RMSE, not consistent across folds | 7 |
| Leading candidates | Lasso CV (RMSE EUR 2,045, most stable) and tuned Random Forest (EUR 2,053); decision pending the holdout | 7 |
| Tuning of linear models and HistGradientBoosting | Lasso with `alpha` tuned on temporal folds is the new leading candidate (RMSE EUR 2,029, `alpha` = 28.48); HistGradientBoosting did not improve | 7.5 |
| Not done yet | Final model, 2024 holdout, error analysis of the final model, delivery, client interface, SHAP and LIME, README | 8 |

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

-   **Inflated `prior_mean_purchase_value`:** a few rows, in the training data and in the test set, have a mean many times above the historical maximum. A mean cannot exceed the historical maximum, so these values are treated as missing and recomputed as total spend divided by purchase count (covered by `tests/test_invalid_prior_mean.py`). The rule applies to regression only; classification is unchanged.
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

**Target transformation.** A `log1p` target (with the back-transformation clipped to the training range) did not improve RMSE for any model. For linear models it was clearly worse (Lasso CV EUR 2,496.85 against EUR 2,064.54). For tree models it only trades RMSE for MAE (Random Forest MAE EUR 1,248.69 against EUR 1,301.30, RMSE EUR 2,262.96 against EUR 2,105.93), because it predicts closer to the median. **Decision: the target stays in euros.** `log_clipped` remains available in the configuration.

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

**Method.** Tests that recompute the historical columns from the purchases of each customer, plus a review of the formulas of the engineered features. Each row is a purchase; the prediction point is that purchase. The checks are implemented as `tests/test_leakage_audit.py`, which uses the development years only (the holdout is excluded) and reads only the header of `test.csv`. It protects classification as well, since both tasks share these columns.

| Check (test in `tests/test_leakage_audit.py`) | Pass condition |
|---|---|
| `test.csv` has exactly the columns of `train.csv` except the two targets | Every feature is available when predicting new purchases |
| `prior_purchase_count`, `prior_total_spend`, `customer_tenure_days` along the purchases of a customer | Never decrease |
| Increase of `prior_total_spend` between consecutive purchases against `Total a Pagar` of the first | More than 97% within EUR 0.5 |
| `spend_30d`, `spend_90d`, `spend_180d` against the previous 30, 90 and 180 days | More than 95% match |
| The same columns against the **next** 30, 90 and 180 days | Less than 5% match |
| `spend_next_90d` against the sum of the customer's later purchases in the next 90 days | More than 90% within EUR 1 |
| Correlation of any numeric feature with `spend_next_90d` among returners | Below 0.9 (no near-perfect predictor) |

All six tests passed on the team's machine (`pytest tests/test_leakage_audit.py`: 6 passed).

The rolling windows exclude the current purchase and the future, and `prior_total_spend` is the sum of earlier purchases only. All engineered features are formulas over fields of the same row (plus the calendar distance to Easter, Christmas and Black Friday); none uses the targets or other rows. Learned statistics (imputation, scaling, selection) are fitted inside each training fold, and the classification and regression pipelines share this code and its tests. `ID`, `customer_id` and `random_noise` are dropped.

**Data-quality notes (not leakage).** Some rows have `spend_365d` above `prior_total_spend`, some with the placeholder 1,000,000,000; the regression `invalid_values` rule handles them. Rows with `repeat_purchase_90d = 1` but a missing `spend_next_90d` are excluded from the regression sample.

**Limits.** The audit assumes the dataset is a complete record of each customer's purchases (supported by the match of the target with the later purchases). The temporal safety of learned preprocessing is covered by the pipeline tests, not by this audit.

------------------------------------------------------------------------

## 7. Hyperparameter tuning

### 7.1 Method

`python -m src.tune_regression` (settings in `regression_tuning` of `config.yaml`). The existing tuning engine supports classification only, so regression has its own script with the same logic as the course pipeline and the classification engine: Optuna (seeded TPE sampler), nested validation and an optimism check.

-   **Outer folds:** the four temporal folds (2020–2023). For each one, the features (including the consensus selection) are fitted once on the outer training rows.
-   **Inner folds:** three temporal folds with a 90-day embargo (`hyperparameter_tuning.nested_cv.inner`) inside the outer training rows. Each Optuna study minimises the mean inner RMSE with 15 trials; the default parameters are tried first.
-   **Honest estimate:** the best parameters are refitted on the whole outer training fold and scored on the outer validation rows, which took no part in the tuning. The default parameters are scored on the same rows.
-   **Final study:** the same search on all development rows gives the parameters for the final model.
-   **Models:** CatBoost and Random Forest. Lasso CV and Ridge CV already choose `alpha` by cross-validation; the other models ranked lower and were not tuned. Search spaces: CatBoost `depth` 2–6, `iterations` 100–500, `learning_rate` 0.01–0.2, `l2_leaf_reg` 1–30; Random Forest `max_depth` 3–20, `min_samples_leaf` 2–40, `max_features` in {sqrt, 0.5, 1.0}.
-   The 2024 holdout is not loaded. The inner validation rows were seen by the feature selection of the outer fold (it is fitted once per outer fold); the outer validation rows are never seen.

### 7.2 Results

Mean over the outer folds, target in euros:

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| CatBoost, default | 2,108.3 | 1,272.9 | 0.373 |
| CatBoost, tuned | 2,067.7 | 1,277.0 | 0.388 |
| Random Forest, default | 2,096.6 | 1,296.8 | 0.369 |
| Random Forest, tuned | 2,053.4 | **1,273.3** | **0.405** |
| Lasso CV (not tuned) | **2,045.4** | 1,303.2 | 0.389 |

RMSE of the tuned models minus the default (negative means that tuning helped):

| Model | 2020 | 2021 | 2022 | 2023 | Mean | Folds improved |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost | +164.5 | -109.9 | -257.0 | +39.9 | -40.6 | 2 of 4 |
| Random Forest | -182.8 | -1.7 | +69.3 | -57.3 | -43.1 | 3 of 4 |

-   **The gain is small and inconsistent:** about 2% of the RMSE, against fold-to-fold standard deviations of EUR 400 to 530. The parameters chosen change a lot between folds.
-   **Optimism of the search:** the inner score is better than the outer score by EUR 64 (CatBoost) and EUR 77 (Random Forest); the outer score is the one to report.
-   **Parameters of the final study:** CatBoost `depth` 5, 400 iterations, `learning_rate` 0.0106, `l2_leaf_reg` 27.1; Random Forest `max_depth` 16, `min_samples_leaf` 21, `max_features` sqrt. Both prefer strong regularization, as expected with little data.

### 7.3 Lasso CV against the tuned models, fold by fold

| Fold | Lasso CV | Random Forest tuned | CatBoost tuned | RF minus Lasso |
|---|---:|---:|---:|---:|
| 2020 | 1,886 | **1,692** | 1,828 | -194 |
| 2021 | **2,231** | 2,278 | 2,211 | +47 |
| 2022 | **1,581** | 1,594 | 1,502 | +13 |
| 2023 | **2,484** | 2,650 | 2,730 | +167 |
| Mean | **2,045** | 2,053 | 2,068 | +8 |
| Std between folds | **395** | 500 | 528 | |

-   The tuned Random Forest beats Lasso CV on RMSE in **one fold of four** (2020). The tie in the mean comes from that fold; in 2023, the fold closest to the test period, it is EUR 167 worse. Its advantage in MAE and R² also comes mostly from 2020.
-   Lasso CV has the lowest RMSE, the lowest variation between folds and the best worst fold (EUR 2,484 against 2,650 and 2,730), and it is the easiest to explain through its coefficients.
-   The tuned CatBoost is the best model in 2021 and 2022 but the worst in 2023.

### 7.4 Conclusion

Tuning confirms that the models are tied within the noise: it does not change the ranking in a consistent way. **Lasso CV is the leading candidate** (RMSE, stability, behaviour in the most recent fold, interpretability); the tuned Random Forest is the alternative. The decision is confirmed on the 2024 holdout, used once, with RMSE as the deciding metric. CatBoost is no longer a strong candidate: its gain is inconsistent and it is outside the lectures.

### 7.5 Additional tuning and overall comparison 

Two gaps in the first tuning round were closed. First, Lasso CV and Ridge CV choose `alpha` with an ordinary 5-fold cross-validation (`cv: 5`), which ignores time order and the 90-day embargo used everywhere else; plain Lasso and Ridge were therefore added to `src.tune_regression`, with `alpha` searched on a log scale (Lasso 0.1–2,000, Ridge 0.01–10,000) on the same temporal inner folds as the tree models. Second, HistGradientBoosting (covered in the lectures and tuned in classification) was tuned with `learning_rate` 0.01–0.3, `max_iter` 50–500, `max_leaf_nodes` 4–31 and `min_samples_leaf` 10–100. All studies used 15 Optuna trials, with the configured defaults tried first.

**All tuned models.** Mean over the outer folds, target in euros (default = configured parameters):

| Model | RMSE default | RMSE tuned | MAE tuned | R² tuned | Gain (folds improved) | Optimism (outer − inner) |
|---|---:|---:|---:|---:|---|---:|
| **Lasso, `alpha` on temporal folds** | 2,058.2 | **2,028.6** | 1,294.3 | 0.401 | -29.6 (4 of 4) | -0.7 |
| Ridge, `alpha` on temporal folds | 2,060.2 | 2,041.3 | 1,301.3 | 0.392 | -19.0 (3 of 4) | +14.5 |
| Random Forest | 2,096.6 | 2,053.4 | **1,273.3** | **0.405** | -43.1 (3 of 4) | +77 |
| CatBoost | 2,108.3 | 2,067.7 | 1,277.0 | 0.388 | -40.6 (2 of 4) | +64 |
| HistGradientBoosting | 2,173.3 | 2,180.0 | 1,347.0 | 0.326 | +6.7 (2 of 4) | +166.7 |
| Lasso CV (`cv: 5`, reference) | — | 2,045.4 | 1,303.2 | 0.389 | — | — |

**Lasso CV against the tuned Lasso, fold by fold:**

| Fold | Lasso CV | Lasso tuned | Difference |
|---|---:|---:|---:|
| 2020 | 1,886 | 1,858 | -28 |
| 2021 | 2,231 | 2,231 | 0 |
| 2022 | 1,581 | 1,544 | -37 |
| 2023 | 2,484 | 2,482 | -2 |

-   **Lasso with `alpha` tuned on temporal folds has the lowest mean RMSE of all models.** It is better than Lasso CV in 2020 and 2022 and practically equal in 2021 and 2023 (differences below EUR 3), it improves on the default in all four folds, and its search shows no optimism.
-   **Regularization helps.** With `alpha` = 1.0, a negligible penalty on the euro scale and close to ordinary least squares, Lasso had RMSE EUR 2,058.2; the tuned value lowered it to EUR 2,028.6. The chosen `alpha` is stable (28–38 in 2020–2022; 5.9 in 2023, where selection kept only 20 features) and larger than the values preferred by the 5-fold CV, so the temporal folds favour stronger regularization.
-   **Tree models gain little or nothing from tuning.** Random Forest and CatBoost improve by about EUR 40 on average but not consistently, and HistGradientBoosting does not improve at all. Their searches are optimistic (EUR 64 to 167) and the chosen parameters change a lot between folds, which points to fitting noise with this amount of data. Random Forest keeps the best MAE and R², but RMSE is the primary metric.
-   **Final study (all development rows):** Lasso `alpha` = 28.48; Ridge `alpha` = 246.6; Random Forest `max_depth` 16, `min_samples_leaf` 21, `max_features` sqrt; CatBoost `depth` 5, 400 iterations, `learning_rate` 0.0106, `l2_leaf_reg` 27.1; HistGradientBoosting `learning_rate` 0.193, `max_iter` 150, `max_leaf_nodes` 4, `min_samples_leaf` 70.

**Decision:** the leading candidate becomes **Lasso with `alpha` tuned on temporal folds** (`alpha` = 28.48 for the final model), replacing Lasso CV, with the tuned Random Forest as the alternative. It has the lowest RMSE, is the most stable across folds, is consistent with the temporal validation used in the rest of the pipeline and is easy to explain through its coefficients, like the regularized Logistic Regression chosen for classification. The choice is confirmed once on the 2024 holdout.

### 7.6 Evaluation on the 2024 holdout 

The final model was frozen in `regression_delivery` in `config.yaml` (Lasso, `alpha` = 28.48, chosen on the validation folds) and evaluated once on the 2024 holdout with `python -m src.evaluate_regression_holdout`. It was trained on the purchases before 2024 with the 90-day embargo (2,867 rows; feature selection kept 20 features).

| Model, 403 holdout returners with known spend | RMSE | MAE | R² |
|---|---:|---:|---:|
| Mean of training spend (reference) | 2,990.7 | 1,866.3 | -0.008 |
| **Lasso, `alpha` = 28.48** | **1,901.4** | **1,120.6** | **0.593** |

The error is 36% below the mean reference, and the holdout result is consistent with validation (2024 spending was more spread out, so both models' errors are larger in absolute terms while R² is higher).

**Errors by actual spend:**

| Actual spend | Rows | Mean actual | Mean predicted | MAE |
|---|---:|---:|---:|---:|
| ≤ EUR 500 | 122 | 237.6 | 1,075.8 | 869.5 |
| EUR 500–2,000 | 155 | 1,100.2 | 1,460.4 | 610.0 |
| EUR 2,000–5,000 | 74 | 3,106.2 | 2,763.0 | 1,320.2 |
| > EUR 5,000 | 52 | 8,396.7 | 5,843.4 | 2,948.2 |

The model overestimates low spenders and underestimates high spenders, as expected from a linear model on a strongly skewed target; the largest errors are on customers who spend more than EUR 5,000.

**Full system with the company classifier** (Logistic Regression, threshold 0.425), on all 704 labelled 2024 purchases; non-returners count as zero spend. The classifier predicted 502 returners; 403 returned.

| Prediction | RMSE | MAE | R² |
|---|---:|---:|---:|
| **Spend if predicted to return, else 0 (delivery format)** | **1,740.3** | **1,003.0** | **0.512** |
| P(return) × spend | 1,647.7 | 890.8 | 0.563 |
| Spend for every purchase (no classifier) | 1,757.3 | 1,095.7 | 0.503 |
| Mean of actual spend (reference) | 2,492.2 | 1,505.2 | 0.000 |

Using the classifier to select returners lowers the error compared with predicting spend for everyone. Weighting the predicted spend by the probability of returning gives the lowest error, because it does not commit to a yes/no decision. The delivery format, however, requires the binary prediction and the spend of predicted returners.

[Holdout results](../results/regression_holdout_2026-12-14_15-28-53/summary.txt)

### 7.7 Delivery 

`python -m src.regression_delivery train` fits the frozen model (`regression_delivery` in `config.yaml`: Lasso, `alpha` = 28.48) on every purchase whose 90-day target is known before the test period (3,425 returners with known spend, purchases through 15 February 2025), the same rule as the classification delivery. `python -m src.regression_delivery predict` loads the saved company classifier (Logistic Regression, threshold 0.425; trained with `python -m src.classification_delivery train --profile finalists --model logistic_regression`) to decide who returns, and the regressor predicts their spend.

The delivery file `results/regression_delivery.csv` has one row per test purchase (`ID, repeat_purchase_90d, spend_next_90d`): 986 rows, 768 predicted to return. Spend is filled only for predicted returners and left empty for the others, as in the training data. The `repeat_purchase_90d` column is identical to the classification delivery, and running the script twice gives the same file.

Predicted spend for returners has a mean of EUR 2,691 and a median of EUR 1,881. The mean is above recent actual spending (about EUR 2,150–2,300 per year), while on the 2024 holdout the mean prediction matched the actual mean (EUR 2,149), which suggests that the test purchases come from customers with stronger purchase histories, this cannot be checked without the test outcomes.
------------------------------------------------------------------------

## 8. Roadmap

| # | Task | Status |
|---:|---|---|
| 1 | Initial benchmark, ablation of the three variables, CatBoost and LightGBM | Done |
| 2 | Baseline v2 (`alpha` by CV, back-transformation) and data cleaning | Done |
| 3 | Feature selection for regression | Done |
| 4 | Leakage and feature availability audit | Done |
| 5 | Hyperparameter tuning (`src/tune_regression.py`, nested temporal CV, never on the holdout) | Done |
| 6 | Final model selection | To do |
| 7 | Evaluation on the 2024 holdout (once), error analysis of the final model (residuals by spending range, high spenders, by fold), and comparison of spend for predicted returners against `P(return) x spend` | Done |
| 8 | `regression_delivery.py`: train and save the model, batch prediction file `ID, repeat_purchase_90d, spend_next_90d` for rows predicted to return | Done |
| 9 | Client interface, SHAP and LIME for both models | To do |

**Before the final delivery:** repeat the slow tests (`test_full_temporal_preprocessing`, `test_imputation_contract`, `test_feature_selection`); agree with the group on the final Kaggle model and on the drift of `document_series` and `commercial_zone` in classification.
