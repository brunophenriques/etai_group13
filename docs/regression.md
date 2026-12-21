# Conditional 90-day spending regression

The conditional spending approach is related conceptually to [two-part modelling](../README.md#ref-cragg); the selected estimator is [Lasso](../README.md#ref-tibshirani). The project does not claim to fit the Cragg model.

## Related Source Files

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [regression_cleaning.py](../src/regression_cleaning.py) | Apply Regression-specific value checks | `clean_invalid_values` |
| [regression_feature_engineering.py](../src/regression_feature_engineering.py) | Compute Regression-specific features | `configured_engineered_features`, `add_engineered_features` |
| [regression_feature_selection.py](../src/regression_feature_selection.py) | Select Regression features and temporal RFECV | `select_rfecv`, `run_feature_selection` |
| [tune_regression.py](../src/tune_regression.py) | Run corrected temporal Regression tuning | `prepare_inner_folds`, `nested_evaluation` |
| [train_regression_candidate.py](../src/train_regression_candidate.py) | Inspect and train the Regression candidate | `inspect`, `main` |
| [regression_explanations.py](../webapp/backend/regression_explanations.py) | Check and serve Regression SHAP | `checked_explanations`, `RegressionExplanationService` |
| [test_regression_protocol.py](../tests/test_regression_protocol.py) | Check Regression protocol requirements | `test_protocol_stdout_only`, `test_original_2020_subfolds_still_fail` |
| [regression_training.yaml](../regression_training.yaml) | Frozen Regression training settings | Configuration |

## Contents

- [1. Final results at a glance](#final-results-at-a-glance)
- [2. Results by validation year](#results-by-validation-year)
- [3. Final model and numerical reproduction](#final-model-and-numerical-reproduction)
- [4. Application predictions and explanations](#application-predictions-and-explanations)
- [5. Earlier comparisons and 2024 follow-up](#earlier-comparisons-and-2024-follow-up)
- [6. Target, population and data quality](#target-population-and-data-quality)
- [7. Temporal validation and feature selection](#temporal-validation-and-feature-selection)
- [8. Historical log-clipped compatibility](#historical-log-clipped-compatibility)
- [9. Limitations](#limitations)

<a id="final-results-at-a-glance"></a>

## 1. Final results at a glance

The [final returners CSV](../results/regression/final_returners_predictions.csv) contains 768 rows in sample order, with `ID,repeat_purchase_90d,spend_next_90d` as specified on page 4 of the assignment. It is included in the repository. Saved-model inference reproduced the earlier returners reference byte for byte: all IDs and spending values matched. The inference used the previously approved Logistic artifact (SHA-256 `28776a6845a2f5af06ef9ad2dc2028edf643aa6eda8c4ab079f8354a014bc5c7`, threshold 0.425) and the main-branch Regression artifact (SHA-256 `5d9c9e69713fc133be7f5c9768610b65855a87cc5d4486658b30631747bfd0de`, alpha 100). The subsequently rebuilt Logistic artifact is pinned by the current manifest; its 986 decisions matched the earlier classifier and inference with the rebuilt model reproduced this CSV byte for byte. Lasso was not refitted.

The selected model is **Lasso with alpha 100**. It estimates spending in EUR over the next 90 days **conditional on the customer returning**. In the combined application, Classification first predicts whether the customer returns; a predicted non-return has no spending prediction.

The corrected temporal evaluation of the Lasso selection procedure gave the following results on **1,144 observed returner purchases across 2021–2023**:

| Measure | Corrected outer-validation result |
| --- | ---: |
| RMSE | EUR 2,194.86 |
| MAE | EUR 1,297.14 |
| R² | 0.4641 |

These are pooled results for the **nested selection procedure**, whose fitted model and selected alpha vary by year. They are not an independent test score for the final alpha-100 candidate. The development years informed earlier choices, and the 2024 follow-up had already been consulted.

The final candidate was fitted on mature historical data available before 24 May 2025, including **3,425 returner purchases with known spend**. It retains **34 transformed columns**, of which **11 have nonzero Lasso coefficients**. A separate reproduction matched its fitted schema, coefficients and tested predictions, but was not a new performance evaluation.

The original team explored the target, compared models and proposed Lasso. The later audit corrected validation; historical results remain separate evidence. The portable set excludes fitted coefficients, customer histories and private SHAP backgrounds. The complete original reports and untracked Phase 8 summaries remain in the audit worktree.

The results and their provenance are described below. A compact [portable evidence set](../scientific_evidence/regression/README.md) contains aggregate reports and reproduction metadata; it excludes customer-level predictions and private model artifacts. The original reports remain in the audit worktree. See also the [evidence index](SCIENTIFIC_EVIDENCE.md) and [requirements audit](REQUIREMENTS_AUDIT.md).

<a id="results-by-validation-year"></a>

## 2. Results by validation year

Each outer year's alpha is chosen using only its prior inner windows from the predeclared grid `{1, 10, 28.4845844185308, 100, 1000}` by unweighted mean inner RMSE. The 2021 result reuses the saved pilot; 2022 and 2023 were separately fitted. Values below are outer-validation results, conditional on observed return and spend, in EUR.

| Outer year | Train / validation returner rows | Selected alpha | Train RMSE | Validation RMSE | Validation MAE | Validation R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 1,706 / 419 | 10 | 1,720.03 | 2,247.55 | 1,400.28 | 0.4562 |
| 2022 | 2,159 / 295 | 28.4846 | 1,728.15 | 1,546.10 | 1,130.09 | 0.5269 |
| 2023 | 2,503 / 430 | 10 | 1,761.66 | 2,500.86 | 1,311.24 | 0.4482 |

Pooling the 1,144 outer-validation observations yields RMSE **EUR 2,194.86**, MAE **EUR 1,297.14**, R2 **0.4641**. The first two were recomputed from the saved fold sizes and metrics; pooled R2 also uses saved per-year target means and within-fold variance implied by R2. This estimates the nested *selection procedure*, with different fits and alphas, not the final alpha-100 model's test score. Source: [curated aggregate projection of Phase 8I, the 8H pilot and 8G target means](../scientific_evidence/regression/corrected_nested_aggregate.json). These development years also informed development choices; they are not a fresh independent final evaluation.

R2 compares squared error with a mean-target reference for the evaluated population; it can be negative. It varies with target variance, so 0.464 pooled over 2021-2023 is not directly comparable to 0.593 in 2024. The saved fixed-alpha study's >EUR 5,000 group had 2021 mean bias approximately -EUR 4,860; in the corrected 2023 nested outer fold, 55 such purchases had mean bias -EUR 3,879 and MAE EUR 4,134. Bias is prediction minus actual. These results show observed underprediction in those cohorts; they do not prove a single cause. Distribution shift, regularization and scarce tail examples are plausible hypotheses, not established causal explanations.

<a id="final-model-and-numerical-reproduction"></a>

## 3. Final model and numerical reproduction

The final pre-2024 inner study chose **alpha 100**, with mean RMSE EUR 2,073.55 versus EUR 2,077.51 for alpha 28.4846, a difference of only EUR 3.95. This small, noisy difference does not prove a material superiority. The approved candidate fits the mature history available before 24 May 2025: 6,469 raw purchases from 607 customers through 15 February, of which 3,425 rows from 306 customers are returners with known spend. Its fitted encoder/selector retains **34 transformed columns**, with **11 nonzero Lasso coefficients**. Candidate identity and ordered names are in [the Regression manifest](../webapp/regression_manifest.json); selection and full provenance are in [Phase 8J manifest](../scientific_evidence/regression/phase8j_manifest.json).

Phase 9H restored four estimator-registry entries missing in the integration branch, then fitted a separate verification model under the original Python 3.14.5 / NumPy 2.5.4 / pandas 3.0.6 environment. The two ordered schemas, coefficient/intercept arrays and compared fitted-state hashes matched; transformed values and predictions were exactly equal on 986 verification inputs and two synthetic fixtures after reload. Original and reproduced joblib bytes differ; cause is not established. The [aggregate verification summary](../scientific_evidence/regression/phase9h_verification.json) is portable; the approved reproduced model is included in the repository. This is a reproduction check, not an independent performance evaluation.

<a id="application-predictions-and-explanations"></a>

## 4. Application predictions and explanations

`/api/predict/combined` and `webapp.combined_delivery` first use the saved classifier and threshold 0.425. A predicted non-return has null spending, not a model-predicted zero. A predicted return receives nonnegative clipped conditional spend in EUR; this is not probability-weighted revenue. Missing Regression preserves Classification. The CSV has `ID,repeat_purchase_90d,spend_next_90d` in sample order; no prediction retrains a model.

Independent linear SHAP uses the fitted Lasso representation and a fixed, purchase-weighted reference of 2,997 observed returner purchases from 2015-07-12 through 2023-12-31. The final candidate also used later mature purchases. Baseline plus contributions reconstructs the raw Lasso in EUR within 1e-8; a separate adjustment reconciles nonnegative clipping. Grouped contributions sum encoded components before absolute averaging. Leading mean absolute grouped values in this historical cohort were `spend_365d` EUR 440.05, `recent_count_x_value` EUR 304.96 and `spend_per_year` EUR 259.44. These are descriptive predictive attributions, not causal effects or independent scores ([aggregate evidence](../scientific_evidence/regression/shap_aggregate.json); [implementation](../webapp/backend/regression_explanations.py)).

<a id="earlier-comparisons-and-2024-follow-up"></a>

## 5. Earlier comparisons and 2024 follow-up

The team's saved 2020-2023 expanding comparison includes more than four methods. The following **historical** mean fold RMSEs are from one recorded euro-target run; they are not corrected nested results and do not establish that tree methods would lose under a corrected, equal-budget retest.

| Method | Mean RMSE (EUR) | Mean MAE (EUR) | Mean R2 |
| --- | ---: | ---: | ---: |
| Lasso CV | 2,064.54 | 1,323.20 | 0.3685 |
| Ridge CV | 2,069.76 | 1,335.94 | 0.3646 |
| CatBoost | 2,098.35 | 1,295.23 | 0.3814 |
| Random Forest | 2,105.93 | 1,301.30 | 0.3627 |
| Lasso | 2,121.03 | 1,379.93 | 0.3172 |
| Histogram Gradient Boosting | 2,147.52 | 1,335.95 | 0.3449 |
| Mean baseline | 2,694.66 | 1,759.02 | -0.0158 |

The [archived preliminary Regression report](archive/Regression_Initial_Results_and_Next_Steps.md) preserves the original feature-selection, tuning and 2024 follow-up details; its historical claims are qualified by the later correction described below. Source: [saved historical comparison](../scientific_evidence/regression/historical_model_comparison.txt). The original team preferred Lasso for temporal RMSE, stability and interpretability over more variable tree tuning; ordinary LassoCV itself used non-temporal internal CV. Historical outer-prepared tuning has the leakage qualification above. See the [historical comparison](../scientific_evidence/regression/historical_model_comparison.txt) and source provenance for all variants and the historical tree search.

The prior 2024 follow-up reported Lasso alpha 28.4846, RMSE EUR 1,901.423, MAE EUR 1,120.640 and R2 0.593 ([saved report](../scientific_evidence/regression/historical_2024_summary.txt)). That year was previously consulted; it is retrospective, not an untouched independent test. It used another train population, time period and historical protocol. Never evaluate the later 2025-trained candidate on 2024 as if that were independent.

<a id="target-population-and-data-quality"></a>

## 6. Target, population and data quality

`spend_next_90d` is the EUR total of later purchases within 90 days. Supervised regression uses actual returners with observed spend; non-returners and 229 returners with missing spending do not supply supervised targets. Missing labels are not imputed. EDA records 3,425 observed spend targets, mean EUR 1,921.53, median EUR 985.74 and maximum EUR 25,654.33: the right tail makes RMSE sensitive to large errors ([EDA](eda_findings.md); [historical comparison](../scientific_evidence/regression/historical_model_comparison.txt)).

The EDA found 6,534 training rows, no complete-row or ID duplicates, and 65 rows without usable purchase dates or features. `prepare_rows` excludes missing dates from temporal modelling; it does not delete duplicates.

The [Regression profile](../regression_training.yaml) treats impossible negative recency or means, a billion-value mean sentinel, and `spend_365d` above historical total as missing. Structural missingness and historical recovery have separate rules ([cleaning](../src/regression_cleaning.py), [preprocessing](../src/preprocessing.py), [imputation](../src/imputation.py)).

The EDA inspected the full training data. Later splits cannot undo that exposure, and the original rolling-history construction has not been independently proven.

The audit reconstructed future 90-day sums within EUR 1 for 2,784 of 2,867 eligible complete-window development rows (97.105%). All 83 remaining recorded targets exceeded the reconstructed sums. Tested same-day, 90/91-day boundary and observed-missing-value alternatives explained none. The check excludes same-day purchases by default and cannot prove ledger completeness or every target boundary ([diagnostic](../scientific_evidence/regression/target_discrepancies.md)).

<a id="temporal-validation-and-feature-selection"></a>

## 7. Temporal validation and feature selection

A strict temporal split requires purchase date plus 90 days to be **earlier than** validation start. Corrected nested Regression evaluates outer years 2021-2023: the first two 2020 inner training populations could not provide the required two leakage-safe RFECV subfolds under the predeclared 500 training/100 validation row minima. It does not silently lower minima or fall back to a single fold ([validation](../src/validation.py), [feature selection](../src/feature_selection.py), [tuning](../src/tune_regression.py)). The later outer years change the evaluated population compared with the historical 2020-2023 comparisons.

Numeric imputation and historical recovery use mature historical training purchases; encoding, scaling, supervised selectors and Lasso fit on eligible returners. The target never enters predictors. Query observations do not donate history to each other. Numeric features include purchase-frequency/value, recent spending and calendar variables; Regression adds, among others, `expected_spend_90d`, `spend_per_year`, `recent_count_x_value` and relative-history measures ([numeric pipeline](../src/fold_preprocessing.py)).

Consensus combines MRMR, temporal RFECV, Boruta and L1 using the configured rejection threshold. Each relevant training fold fits its own feature choices.

The historical tuning runner reused outer-fitted preparation and selection in inner validation. As a result, inner validation predictors affected learned preparation and inner labels affected supervised selection. Regression RFECV also used the Classification categorical representation and outer schema.

The corrected runner refits the inner pipeline and history, excludes validation outcomes, uses the Regression encoder and selects a retained fraction across fold-local schemas. It does not change the recorded historical scores ([methodology](../scientific_evidence/regression/methodology.md)).

<a id="historical-log-clipped-compatibility"></a>

## 8. Historical log-clipped compatibility

The frozen Regression profile requests `log_clipped`. The integrated factory now restores the audited behavior: fit a cloned estimator on `log1p(y)`, clamp predicted log values to the observed training log-target range, invert with `exp(z)-1` and clip the result to nonnegative EUR. Focused synthetic tests cover fit, inverse and both boundaries; a separate synthetic comparison matched the original audit implementation. The full historical comparison has not been rerun. The approved alpha-100 EUR-target candidate is unaffected.

<a id="limitations"></a>

## 9. Limitations

The target is observed only for a subset of returners; missing outcomes and repeat customers limit representativeness and independence. Later-period drift, high-spend error, correlated predictors and reference-background choice matter. Corrected tree models have not been compared under an equally corrected tuning protocol. The previously examined 2024 year and public leaderboard cannot provide a pristine final estimate. Competition test labels are not available locally: no RMSE, MAE or R2 on actual test returners can be claimed. Independent later evaluation remains open.

[Follow the Regression training and SHAP code](DEFENSE_GUIDE.md#12-prepare-corrected-regression-folds).


## Operational terminal delivery

[src/regression_delivery.py](../src/regression_delivery.py) resolves Regression-specific overrides from [config.yaml](../config.yaml), fits the existing `TaskPipeline`, and saves a model with a provenance manifest. Prediction requires independently trusted hashes before loading artifacts and never calls `fit`. The configured alpha grid can be used by `python -m src.select_regression_alpha --profile operational`; the default historical mode and [frozen profile](../regression_training.yaml) remain separate. See the [terminal commands](../README.md#regression-commands).
