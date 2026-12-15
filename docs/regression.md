# Conditional 90-day spending regression

This report separates the original team's work, the subsequent leakage audit and the final candidate. The original researchers developed the target exploration, model comparisons, feature experiments and initial Lasso rationale. Later audit work corrected the validation implementation and evaluated a new selection procedure. Historical results remain evidence of what was done; they are not silently replaced by the corrected study.

**Evidence availability:** the corrected Phase 8 summaries and original Regression research currently exist in the separate local `etai_group13_regression_audit` worktree, not in this integration repository. The Phase 8 summaries are untracked there; the original report and some historical outputs are tracked on the audit branch. Relative links below are local-workspace links, not portable GitHub links. The assignment says results absent from the submitted ZIP or repository will not be considered: see the [evidence index](SCIENTIFIC_EVIDENCE.md) and [requirements audit](REQUIREMENTS_AUDIT.md). Do not move or publish them without review.

## Target, population and data quality

`spend_next_90d` is the EUR total of later purchases within 90 days. Supervised regression uses actual returners with observed spend; non-returners and 229 returners with missing spending do not supply supervised targets. Missing labels are not imputed. EDA records 3,425 observed spend targets, mean EUR 1,921.53, median EUR 985.74 and maximum EUR 25,654.33: the right tail makes RMSE sensitive to large errors ([EDA](eda_findings.md); [original team report, local only](../../etai_group13_regression_audit/docs/Regression_Initial_Results_and_Next_Steps.md)).

The EDA reports 6,534 training rows, no complete-row or ID duplicates, and 65 records without usable purchase dates/features. `prepare_rows` excludes missing dates for temporal modelling; this is not duplicate deletion. The frozen [Regression profile](../regression_training.yaml) flags impossible negative recency/means, the billion-value mean sentinel, and `spend_365d` exceeding historical total as missing for recovery. Structural missingness and history recovery are treated separately ([cleaning](../src/regression_cleaning.py), [preprocessing](../src/preprocessing.py), [imputation](../src/imputation.py)). The EDA inspected the full training data, so later temporal splits do not erase that prior exposure. Source rolling-history construction is not independently proven. The original audit reconstructed future 90-day sums within EUR 1 for 2,784 of 2,867 eligible complete-window development rows (97.105%); 83 differences remain unexplained, and the check excludes same-day purchases. It does not establish exact source-ledger completeness or all target boundaries ([Phase 8A, local only](../../etai_group13_regression_audit/REGRESSION_AUDIT_PHASE_8A.md)).

## Assessment, engineering and selection

A strict temporal split requires purchase date plus 90 days to be **earlier than** validation start. Corrected nested Regression evaluates outer years 2021-2023: the first two 2020 inner training populations could not provide the required two leakage-safe RFECV subfolds under the predeclared 500 training/100 validation row minima. It does not silently lower minima or fall back to a single fold ([validation](../src/validation.py), [feature selection](../src/feature_selection.py), [tuning](../src/tune_regression.py)). The later outer years change the evaluated population compared with the historical 2020-2023 comparisons.

Numeric imputation and historical recovery use mature historical training purchases; encoding, scaling, supervised selectors and Lasso fit on eligible returners. The target never enters predictors. Query observations do not donate history to each other. Numeric features include purchase-frequency/value, recent spending and calendar variables; Regression adds, among others, `expected_spend_90d`, `spend_per_year`, `recent_count_x_value` and relative-history measures ([numeric pipeline](../src/fold_preprocessing.py)).

Consensus combines MRMR, temporal RFECV, Boruta and L1 selection, using the configured rejection threshold; feature choices are fit locally. In the historical tuning runner, outer-fitted preprocessing/selection was reused in inner validation: inner predictors influenced learned preparation and inner labels influenced supervised selection. Regression RFECV also used Classification's categorical representation and aligned to the outer schema. The correction refits each inner pipeline and history before validation, excludes validation outcomes, uses Regression's encoder and selects a retained fraction across fold-local schemas ([audit correction, local only](../../etai_group13_regression_audit/REGRESSION_CORRECTIONS_PHASE_8B.md)). This corrects the implementation, not the historical scores already recorded.

## Historical model comparisons and 2024 follow-up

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

Source: [saved historical comparison, local only](../../etai_group13_regression_audit/results/2026-12-09_11-46-22-668398/regression_summary.txt). The original team preferred Lasso for temporal RMSE, stability and interpretability over more variable tree tuning; ordinary LassoCV itself used non-temporal internal CV. Historical outer-prepared tuning has the leakage qualification above. See the [original team report](../../etai_group13_regression_audit/docs/Regression_Initial_Results_and_Next_Steps.md) for all variants and the historical tree search.

The prior 2024 follow-up reported Lasso alpha 28.4846, RMSE EUR 1,901.423, MAE EUR 1,120.640 and R2 0.593 ([saved report, local only](../../etai_group13_regression_audit/results/regression_holdout_2026-12-14_15-28-53/summary.txt)). That year was previously consulted; it is retrospective, not an untouched independent test. It used another train population, time period and historical protocol. Never evaluate the later 2025-trained candidate on 2024 as if that were independent.

## Corrected nested Lasso evaluation

Each outer year's alpha is chosen using only its prior inner windows from the predeclared grid `{1, 10, 28.4845844185308, 100, 1000}` by unweighted mean inner RMSE. The 2021 result reuses the saved pilot; 2022 and 2023 were separately fitted. Values below are outer-validation results, conditional on observed return and spend, in EUR.

| Outer year | Train / validation returner rows | Selected alpha | Train RMSE | Validation RMSE | Validation MAE | Validation R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 1,706 / 419 | 10 | 1,720.03 | 2,247.55 | 1,400.28 | 0.4562 |
| 2022 | 2,159 / 295 | 28.4846 | 1,728.15 | 1,546.10 | 1,130.09 | 0.5269 |
| 2023 | 2,503 / 430 | 10 | 1,761.66 | 2,500.86 | 1,311.24 | 0.4482 |

Pooling the 1,144 outer-validation observations yields RMSE **EUR 2,194.86**, MAE **EUR 1,297.14**, R2 **0.4641**. The first two were recomputed from the saved fold sizes and metrics; pooled R2 additionally uses saved per-year target means and within-fold variance implied by R2. This estimates the nested *selection procedure*, with different fits and alphas, not the final alpha-100 model's test score. Source: [Phase 8I](../../etai_group13_regression_audit/phase8i_nested_lasso/summary.json), [pilot](../../etai_group13_regression_audit/phase8h_lasso_pilot/summary.json), [target means](../../etai_group13_regression_audit/phase8g_outer_evaluation/summary.json), all local-only. These development years also informed development choices; they are not a fresh independent final evaluation.

R2 compares squared error with a mean-target reference for the evaluated population; it can be negative. It varies with target variance, so 0.464 pooled over 2021-2023 is not directly comparable to 0.593 in 2024. The saved fixed-alpha study's >EUR 5,000 group had 2021 mean bias approximately -EUR 4,860; in the corrected 2023 nested outer fold, 55 such purchases had mean bias -EUR 3,879 and MAE EUR 4,134. Bias is prediction minus actual. These results show observed underprediction in those cohorts; they do not prove a single cause. Distribution shift, regularization and scarce tail examples are plausible hypotheses, not established causal explanations.

## Final selection, candidate and reproduction

The final pre-2024 inner study chose **alpha 100**, with mean RMSE EUR 2,073.55 versus EUR 2,077.51 for alpha 28.4846, a difference of only EUR 3.95. This small, noisy difference does not prove a material superiority. The approved candidate fits the mature history available before 24 May 2025: 6,469 raw purchases from 607 customers through 15 February, of which 3,425 rows from 306 customers are returners with known spend. Its fitted encoder/selector retains **34 transformed columns**, with **11 nonzero Lasso coefficients**. Candidate identity and ordered names are in [the Regression manifest](../webapp/regression_manifest.json); selection and full provenance are in [Phase 8J](../../etai_group13_regression_audit/phase8j_candidate/manifest.json), local-only.

Phase 9H restored four estimator-registry entries missing in the integration branch, then fitted a separate verification model under the original Python 3.14.5 / NumPy 2.5.4 / pandas 3.0.6 environment. The two ordered schemas, coefficient/intercept arrays and compared fitted-state hashes matched; transformed values and predictions were exactly equal on 986 verification inputs and two synthetic fixtures after reload. Original and reproduced joblib bytes differ; cause is not established. The [private verification summary](../models/phase9h_reproduction_retry/verification.json) and model are ignored and unavailable in a source-only clone. This is a reproduction check, not an independent performance evaluation.

## Combined output and explanations

`/api/predict/combined` and `webapp.combined_delivery` first use the saved classifier and threshold 0.425. A predicted non-return has null spending, not a model-predicted zero. A predicted return receives nonnegative clipped conditional spend in EUR; this is not probability-weighted revenue. Missing Regression preserves Classification. The CSV has `ID,repeat_purchase_90d,spend_next_90d` in sample order; no prediction retrains a model.

Independent linear SHAP uses the fitted Lasso representation and a fixed, purchase-weighted reference of 2,997 observed returner purchases from 2015-07-12 through 2023-12-31. The final candidate also used later mature purchases. Baseline plus contributions reconstructs the raw Lasso in EUR within 1e-8; a separate adjustment reconciles nonnegative clipping. Grouped contributions sum encoded components before absolute averaging. Leading mean absolute grouped values in this historical cohort were `spend_365d` EUR 440.05, `recent_count_x_value` EUR 304.96 and `spend_per_year` EUR 259.44. These are descriptive predictive attributions, not causal effects or independent scores ([implementation](../webapp/backend/regression_explanations.py)).

## Unresolved historical-evaluation compatibility

The frozen Regression profile still lists `target_transforms: [euros, log_clipped]`, while the integrated `src.models.with_target_transform` accepts only `euros` and `log`. A short factory call with `log_clipped` raised `ValueError` during this documentation audit. Consequently the historical log-clipped comparison cannot be assumed reproducible through the current factory/profile combination. The approved alpha-100 candidate predicts in euros and was reproduced separately; this defect does not establish a change to that candidate's outputs. Fixing and verifying the historical evaluation path requires a separately authorized code phase.

## Limitations

The target is observed only for a subset of returners; missing outcomes and repeat customers limit representativeness and independence. Later-period drift, high-spend error, correlated predictors and reference-background choice matter. Corrected tree models have not been compared under an equally corrected tuning protocol. The previously examined 2024 year and public leaderboard cannot provide a pristine final estimate. Competition test labels are not available locally: no RMSE, MAE or R2 on actual test returners can be claimed. Secure artifact distribution, independent later evaluation and portable evidence packaging remain open.
