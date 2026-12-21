# 90-day repeat purchase classification

The model comparisons include [Logistic Regression](../README.md#ref-cox), [Random Forest](../README.md#ref-breiman), [oblique forests](../README.md#ref-menze), and [CatBoost](../README.md#ref-prokhorenkova); [Optuna](../README.md#ref-akiba) supports the documented tuning studies.

For code navigation, stage-by-stage safeguards, tuning-profile differences, and
oral-defense questions, see the [technical study guide](DEFENSE_GUIDE.md).
Classification modelling was completed in [PR #12](https://github.com/brunophenriques/etai_group13/pull/12). The later local integration includes conditional [Regression](regression.md) and SHAP for both models; public deployment and release remain open.

We set out to predict whether a customer would make another purchase within 90 days of their current one. Our five main models are Random Forest, Oblique Random Forest, Histogram Gradient Boosting, CatBoost and Logistic Regression. Regularization reduced the training-to-validation gaps across all five. Random Forest led the 2020–2023 development comparison, while Histogram Gradient Boosting led the 2024 follow-up at its selected threshold.

## Related Source Files

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [models.py](../src/models.py) | Construct configured estimators | `build_models`, `build_regression_models` |
| [evaluate_models.py](../src/evaluate_models.py) | Evaluate and record model comparisons | `evaluate_predictions`, `evaluate_regression_predictions` |
| [tune_models.py](../src/tune_models.py) | Tune classifiers and decision thresholds | `search_parameters`, `optimize_threshold` |
| [classification_delivery.py](../src/classification_delivery.py) | Fit and save classifier; write predictions | `train_classifier`, `write_submission` |
| [compare_rolling_calendar.py](../experiments/compare_rolling_calendar.py) | Compare engineered-feature configurations | `evaluate_variant` |
| [explanations.py](../webapp/backend/explanations.py) | Check and serve Classification SHAP | `checked_values`, `ClassificationExplanationService` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

## Contents

- [1. Initial model comparison](#1-initial-model-comparison)
- [2. How we tuned the finalists](#2-how-we-tuned-the-finalists)
- [3. Final results](#3-final-results)
- [4. Reproducing Kaggle submissions](#4-reproducing-kaggle-submissions)
- [5. Evidence provenance and local availability](#5-evidence-provenance-and-local-availability)
- [Current saved-model schema and SHAP](#current-saved-model-schema-and-shap)


## 1. Initial model comparison

We started by handling missing values and preparing categorical inputs such as payment type. We also added seven features that summarised buying behaviour, including how often the customer usually bought and how recent the current purchase was relative to their usual pattern. We fitted the preprocessing and feature selection separately on each training split so the models could be assessed on later purchases.

We compared **11 classifiers and a simple reference model**. Each model was tested once per year from **2020 to 2023**, using purchases from earlier years for training. The training window grew each year. We left a 90-day gap so that every training example had a known outcome before the evaluation period began. The 2024 holdout was reserved for the final evaluation.

All models in this first comparison used a threshold of **0.50**. We ranked them by mean **F1**, which balances precision (how many predicted repeat purchases actually happened) and recall (how many actual repeat purchases the model identified). Average precision and ROC-AUC help us assess how well the models rank purchases by their likelihood of repeating.

| Model | Mean train F1 | Mean validation F1 | Mean gap | Mean precision | Mean recall | Mean average precision | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9035 | **0.7381** | 0.1654 | 0.7311 | 0.7482 | 0.8353 | 0.7801 |
| Oblique Random Forest | 1.0000 | 0.7338 | 0.2662 | 0.7029 | 0.7709 | 0.8182 | 0.7678 |
| Histogram Gradient Boosting | 0.8616 | 0.7219 | 0.1397 | 0.7420 | 0.7087 | 0.8316 | 0.7707 |
| CatBoost | 0.8269 | 0.7219 | 0.1050 | 0.7501 | 0.7012 | 0.8382 | 0.7775 |
| Logistic Regression | 0.7367 | 0.7165 | 0.0202 | 0.7853 | 0.6626 | 0.8400 | 0.7854 |
| AdaBoost | 0.7107 | 0.7149 | -0.0041 | 0.7635 | 0.6769 | 0.8265 | 0.7740 |
| Gradient Boosting | 0.7973 | 0.7125 | 0.0848 | 0.7406 | 0.6910 | 0.8262 | 0.7674 |
| XGBoost | 0.8658 | 0.7121 | 0.1537 | 0.7363 | 0.6967 | 0.8337 | 0.7727 |
| LightGBM | 0.8746 | 0.7106 | 0.1640 | 0.7418 | 0.6902 | 0.8293 | 0.7654 |
| Dummy (always predicts repeat) | 0.7156 | 0.7097 | 0.0059 | 0.5513 | 1.0000 | 0.5513 | 0.5000 |
| Decision Tree | 0.7985 | 0.6698 | 0.1287 | 0.6767 | 0.6702 | 0.7651 | 0.7037 |
| Gaussian Naive Bayes | 0.5847 | 0.6523 | -0.0676 | 0.8168 | 0.5461 | 0.8012 | 0.7612 |

Random Forest gave the best balance of precision and recall at the chosen threshold. Oblique Random Forest came second and caught more repeat purchases, with more false alarms. Large train–validation gaps for several leading tree models motivated the regularization experiments. Logistic Regression ranked purchases well by probability, but its lower recall at 0.50 held back its F1. The dummy was a useful reference because predicting repeat purchase for everyone already achieved **0.7097 F1**. [Full baseline rerun by year](../results/rolling_calendar_2026-12-09_01-52-21/fold_results.csv)

### Purchase averages and calendar features

We tested the 90- and 365-day average purchase values and their ratio, and three countdowns to Easter, Christmas and Black Friday. We reran all 12 models in four configurations, keeping their settings and threshold fixed. The new variables went through the same feature selection as the original inputs, fitted only on each fold's training data.

The table shows the leading model for each configuration. The gap is training F1 minus validation F1 for the same fitted model. A larger gap can flag overfitting, especially when validation performance falls. It can also reflect differences between periods.

| Feature configuration | Leading model | Mean train F1 | Mean validation F1 | Mean gap |
|---|---|---:|---:|---:|
| Original features | Random Forest | 0.9035 | 0.7381 | 0.1654 |
| Purchase averages and ratio | Oblique Random Forest | 1.0000 | 0.7397 | 0.2603 |
| Calendar distances | Random Forest | 0.9182 | 0.7366 | 0.1815 |
| Both groups | Oblique Random Forest | 1.0000 | 0.7359 | 0.2641 |

The highest validation F1 was **0.7397** from **Oblique Random Forest** with purchase averages and ratio (+0.0016 versus the original Random Forest, better in 2 of four years). Its mean train–validation gap was **0.2603**, compared with **0.1654** for the original Random Forest. In 2022, the two validation scores were 0.7113 and 0.7162, respectively. Against its own original-feature version, Oblique Random Forest changed validation F1 by +0.0060 and the gap by -0.0060.

- **Purchase averages and ratio** had the following retention counts by feature. `avg_purchase_value_90d` (4/4 folds), `avg_purchase_value_365d` (4/4 folds), `avg_purchase_value_ratio` (0/4 folds).
- **Calendar distances** had the following retention counts by feature. `days_until_easter` (4/4 folds), `days_until_christmas` (2/4 folds), `days_until_black_friday` (4/4 folds).
- **Both groups** had the following retention counts by feature. `avg_purchase_value_90d` (2/4 folds), `avg_purchase_value_365d` (3/4 folds), `avg_purchase_value_ratio` (0/4 folds), `days_until_easter` (4/4 folds), `days_until_christmas` (2/4 folds), `days_until_black_friday` (4/4 folds).

These exploratory comparisons used the original model settings. The next comparison offers all six additions to feature selection.

[Model and fold scores](../results/rolling_calendar_2026-12-09_01-52-21/fold_results.csv) · [Feature selection by fold](../results/rolling_calendar_2026-12-09_01-52-21/selected_new_features.csv)

## 2. How we tuned the finalists

We took the five leaders by mean validation F1 into tuning: Random Forest, Oblique Random Forest, Histogram Gradient Boosting, CatBoost and Logistic Regression. Some of the initial tree models showed large training-to-validation drops. Oblique Random Forest scored 1.0000 in training and 0.7338 in validation. Logistic Regression had a much smaller gap and gave us a simpler reference.

### Earlier tuning with the seven original features

The first Optuna comparison covered Random Forest, Oblique Random Forest and CatBoost. We replayed their saved outer-fold settings to recover training F1 and verified each reported validation score. The threshold is the same on both sides of each row. [Replayed fold results](../results/historical_tuning_train_validation.csv)

| Model | Configuration | Mean train F1 | Mean validation F1 | Mean gap |
| --- | --- | ---: | ---: | ---: |
| Random Forest | Baseline at 0.50 | 0.9035 | 0.7381 | 0.1654 |
| Random Forest | Tuned at 0.50 | 0.7999 | 0.7366 | 0.0633 |
| Random Forest | Tuned with inner-selected threshold | 0.8110 | 0.7381 | 0.0729 |
| Oblique Random Forest | Baseline at 0.50 | 1.0000 | 0.7338 | 0.2662 |
| Oblique Random Forest | Tuned at 0.50 | 0.8838 | 0.7364 | 0.1475 |
| Oblique Random Forest | Tuned with inner-selected threshold | 0.8822 | 0.7318 | 0.1505 |
| CatBoost | Baseline at 0.50 | 0.8269 | 0.7219 | 0.1050 |
| CatBoost | Tuned at 0.50 | 0.7764 | 0.7233 | 0.0531 |
| CatBoost | Tuned with inner-selected threshold | 0.7842 | 0.7271 | 0.0571 |

The original Random Forest was selected before the first 2024 evaluation. Later development checks with balanced class weights or without all seven engineered features are documented in the notebook.

### Five-finalist analysis with all feature candidates

We used regularization to limit how closely a model can fit its training purchases since we saw a lot of overfitting in our models before. We tested shallower trees and larger leaves for the forests, smaller trees and fewer boosting rounds for the boosters, and different strengths of coefficient regularization for Logistic Regression. Optuna tried 15 settings per model and outer year and picked the highest mean inner validation F1. We used training F1 and the gap to diagnose overfitting. Trying several settings can still favour a trial that happened to do well on the inner periods, so we evaluated the resulting procedure on separate, later outer folds. All five models used the same 13 feature candidates and a fixed decision threshold of 0.50. The feature selector was refitted on each training split.

| Model | Configuration | Mean train F1 | Mean validation F1 | Mean gap |
| --- | --- | ---: | ---: | ---: |
| Random Forest | Baseline | 0.9191 | 0.7347 | 0.1844 |
| Random Forest | Tuned | 0.7571 | 0.7377 | 0.0195 |
| Oblique Random Forest | Baseline | 1.0000 | 0.7359 | 0.2641 |
| Oblique Random Forest | Tuned | 0.7742 | 0.7350 | 0.0391 |
| CatBoost | Baseline | 0.8427 | 0.7278 | 0.1149 |
| CatBoost | Tuned | 0.7826 | 0.7337 | 0.0489 |
| Logistic Regression | Baseline | 0.7377 | 0.7205 | 0.0172 |
| Logistic Regression | Tuned | 0.7333 | 0.7302 | 0.0032 |
| Histogram Gradient Boosting | Baseline | 0.8719 | 0.7200 | 0.1519 |
| Histogram Gradient Boosting | Tuned | 0.7971 | 0.7293 | 0.0677 |

**Random Forest** had the highest tuned validation F1 (**0.7377**), with **0.7571** mean train F1. Against its baseline with the same candidate features, its validation F1 changed by **+0.0030** and its mean gap fell from **0.1844** to **0.0195**.

The outer training matrices retained these new features in the following number of years. `avg_purchase_value_90d` (2/4 years), `avg_purchase_value_365d` (3/4 years), `avg_purchase_value_ratio` (0/4 years), `days_until_easter` (4/4 years), `days_until_christmas` (2/4 years), `days_until_black_friday` (4/4 years). Each year's selection was shared across the five models.

[Earlier constrained run](../results/tuning_regularization_2026-12-09_02-49-33-415139/tuning_summary.txt)

[Random Forest](../results/tuning_finalist_analysis_2026-12-09_03-28-01-070092/tuning_summary.txt) · [Oblique Random Forest](../results/tuning_finalist_analysis_2026-12-09_03-29-35-168661/tuning_summary.txt) · [Histogram Gradient Boosting](../results/tuning_finalist_analysis_2026-12-09_12-54-54-664755/tuning_summary.txt) · [CatBoost](../results/tuning_finalist_analysis_2026-12-09_12-55-32-106430/tuning_summary.txt) · [Logistic Regression](../results/tuning_finalist_analysis_2026-12-09_12-57-01-967165/tuning_summary.txt)

We then checked whether adjusting the decision threshold could improve the five tuned models. For each fold, we chose the threshold with the highest mean F1 in its three inner validation windows, testing values from 0.20 to 0.80 in steps of 0.025. We applied the selected threshold and 0.50 to predictions from the same fitted model in each 2020–2023 fold.

| Model | Mean train F1 at 0.50 | Mean validation F1 at 0.50 | Mean train F1 with selected threshold | Mean validation F1 with selected threshold | Change in mean F1 | Change in mean gap | Years improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.7571 | 0.7377 | 0.7757 | 0.7471 | +0.0094 | +0.0091 | 3/4 |
| Logistic Regression | 0.7333 | 0.7302 | 0.7428 | 0.7391 | +0.0089 | +0.0006 | 2/4 |
| CatBoost | 0.7826 | 0.7337 | 0.7907 | 0.7363 | +0.0026 | +0.0056 | 2/4 |
| Histogram Gradient Boosting | 0.7971 | 0.7293 | 0.7995 | 0.7268 | -0.0025 | +0.0050 | 1/4 |
| Oblique Random Forest | 0.7742 | 0.7350 | 0.7768 | 0.7250 | -0.0100 | +0.0126 | 0/4 |

**Logistic Regression** gave the clearest trade-off. Its mean validation F1 rose by **0.0089**, while the mean train–validation gap increased by just **0.0006**. It improved in two years, tied in one and fell in 2022. **Random Forest** reached the highest mean F1 (**0.7471**) and improved in three years, with a larger increase in the gap (**0.0091**). **CatBoost** gained **0.0026** on average. The two other models lost mean F1. The next section summarizes performance at the thresholds used for Kaggle. [Threshold experiment and per-year scores](../notebooks/classification_modeling.ipynb)

## 3. Final results

We compared both thresholds on the same **757 purchases from 2024**. For each model, we reused the saved Optuna settings and selected the threshold that maximized mean F1 across three temporal validation windows within the **5,403 purchases eligible for training before 2024**. Precision and recall use the selected threshold. Average precision measures ranking across thresholds. We had already reviewed the 2024 holdout, so this is an exploratory follow-up. The public Kaggle scores come from submissions made after refitting on all **6,469 purchases** eligible before the competition test period.

| Model | F1 at 0.50 | Selected threshold | F1 at selected threshold | F1 change | Precision | Recall | Average precision | Kaggle public score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Histogram Gradient Boosting | 0.7657 | 0.450 | 0.7906 | +0.0249 | 0.7708 | 0.8114 | 0.8687 | 0.78802 |
| Logistic Regression | 0.7605 | 0.425 | 0.7836 | +0.0231 | 0.7185 | 0.8618 | 0.8450 | 0.79136 |
| CatBoost | 0.7631 | 0.450 | 0.7824 | +0.0193 | 0.7652 | 0.8004 | 0.8673 | 0.80303 |
| Random Forest | 0.7648 | 0.425 | 0.7807 | +0.0159 | 0.7212 | 0.8509 | 0.8550 | 0.77750 |
| Oblique Random Forest | 0.7758 | 0.500 | 0.7758 | +0.0000 | 0.7396 | 0.8158 | 0.8450 | 0.76530 |

**Histogram Gradient Boosting** led the 2024 comparison with **0.7906 F1**. **Logistic Regression** also improved in 2024, from **0.7605 to 0.7836** at a threshold of **0.425**. It finished just ahead of **CatBoost** (0.7824) and **Random Forest** (0.7807). It caught the largest share of actual repeat purchases (recall **0.8618**) and had lower precision (**0.7185**) than either. The development results in Section 2 show how consistently these changes helped across years.

### Conclusion

Train F1 and validation F1 come from the four 2020–2023 folds in Section 2, using the threshold selected separately for each fold with data available before its validation year. The Kaggle threshold column gives the single threshold used for 2024 and the Kaggle submission. The test metrics use the 2024 purchases, and the final column shows the public Kaggle score.

| Model | Train F1 (2020–2023) | Validation F1 (2020–2023) | Kaggle threshold | Test F1 (2024) | Precision (2024) | Recall (2024) | Average precision (2024) | Kaggle public score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Histogram Gradient Boosting | 0.7995 | 0.7268 | 0.450 | 0.7906 | 0.7708 | 0.8114 | 0.8687 | 0.78802 |
| Logistic Regression | 0.7428 | 0.7391 | 0.425 | 0.7836 | 0.7185 | 0.8618 | 0.8450 | 0.79136 |
| CatBoost | 0.7907 | 0.7363 | 0.450 | 0.7824 | 0.7652 | 0.8004 | 0.8673 | 0.80303 |
| Random Forest | 0.7757 | 0.7471 | 0.425 | 0.7807 | 0.7212 | 0.8509 | 0.8550 | 0.77750 |
| Oblique Random Forest | 0.7768 | 0.7250 | 0.500 | 0.7758 | 0.7396 | 0.8158 | 0.8450 | 0.76530 |

**Kaggle recommendation.** CatBoost at **0.450** led the five finalist submissions with a public score of **0.80303**. The project record is **0.81025** from the Oblique Random Forest configuration submitted in the earlier round but showed a lot of overfitting so we prefer the previous one.

**Company recommendation.** We recommend regularized **Logistic Regression**. With thresholds selected on earlier purchases, it achieved a mean validation F1 of **0.7391** across 2020–2023. Random Forest led on that measure with **0.7471**. We give more weight to Logistic Regression's smaller mean train–validation gap (about **0.004**, compared with **0.0286** for Random Forest) and to how easily its coefficients can be explained. In the exploratory 2024 comparison at **0.425**, Logistic Regression reached **0.7836 F1** and **86.18% recall**, compared with **0.7807 F1** and **85.09% recall** for Random Forest. Its precision was slightly lower (**71.85%** compared with **72.12%**).

[Random Forest](../results/tuning_finalist_holdout_2026-12-09_03-29-13-856936/tuning_summary.txt) · [Oblique Random Forest](../results/tuning_finalist_holdout_2026-12-09_03-31-09-727458/tuning_summary.txt) · [Histogram Gradient Boosting](../results/tuning_finalist_holdout_2026-12-09_12-55-22-761772/tuning_summary.txt) · [CatBoost](../results/tuning_finalist_holdout_2026-12-09_12-56-41-905645/tuning_summary.txt) · [Logistic Regression](../results/tuning_finalist_holdout_2026-12-09_12-57-10-013689/tuning_summary.txt)

## 4. Reproducing Kaggle submissions

Use the finalist profile from the project root with the virtual environment active.

```bash
python -m src.classification_delivery train --profile finalists --model catboost
python -m src.classification_delivery predict --profile finalists --model catboost
```

Use `logistic_regression` for the company recommendation. The other finalist model names are `hist_gradient_boosting`, `random_forest` and `oblique_random_forest`.
Each model saves its fitted pipeline to `models/classification_finalists_<model>.joblib` and generates `results/kaggle_submission_finalists_<model>.csv`.

### Earlier submissions

The three earlier Kaggle submissions used models refitted on the same **6,469 eligible purchases**. Tuned Oblique Random Forest earned the highest public score of that round (**0.81025**). The five finalist submissions are complete and their public scores appear in Section 3. Each saved `.joblib` file contains the model, the fitted preprocessing and the decision threshold. We verified that loading each file reproduces its submitted CSV **byte for byte**, with **986 predictions** in the expected ID order.

| Model | Saved artifact in `models/` |
|---|---|
| Random Forest | `classification_random_forest.joblib` |
| Oblique Random Forest | `classification_oblique_random_forest.joblib` |
| CatBoost | `classification_catboost.joblib` |

Run these commands from the project root after installing the dependencies.

```bash
python -m src.classification_delivery predict --model random_forest
python -m src.classification_delivery predict --model oblique_random_forest
python -m src.classification_delivery predict --model catboost
```

In a clean clone, run the same commands with `train` first to recreate the saved models. The earlier submission settings are in [config.yaml](../config.yaml), and the commands write the CSVs to `results/`.


## 5. Evidence provenance and local availability

The [current inventory](../results/README.md) identifies exact run directories.
The original November comparison and the December baseline rerun are separate
records: for example, XGBoost mean F1 is 0.7134 in the original comparison and
0.7121 in the rerun. Do not silently substitute one run for the other. The initial
table above uses the December rerun, including its recovered training scores.

The five `tuning_finalist_analysis_*` directories contain fixed-0.50 development
results, trial histories, and configuration snapshots in their text summaries.
The corresponding `tuning_finalist_holdout_*` directories contain fixed-0.50
2024 follow-ups. Later inner-selected-threshold comparisons are stored in the
executed notebook (code cells 12 and 14, zero-based cell indices), not additional
finalist CSVs. The 2024 follow-up remains exploratory even though threshold
selection used earlier data: reviewing that year before later analyses weakens
its independence. Repeated public-leaderboard comparisons also limit claims of
future generalization.

Eight committed submission CSVs contain 986 binary labels each in sample-ID order.
Public Kaggle scores above are reported project evidence, not metrics computable
from those label-only files. No live leaderboard verification or new prediction
run was performed in the saved-results audit.

At the historical saved-results checkpoint, the audited checkout had no provisioned `models/` directory. The artifact names above were
output contracts, not available committed binaries; `.joblib` delivery artifacts
are Git-ignored. The earlier byte-for-byte reproduction statement records prior
verification. It does not describe a check newly performed in this audit. Restore
compatible pipelines or train the matching profiles before invoking `predict`.
No models or historical results were regenerated for that historical audit. Current local integration and remaining release limits are described in [Regression](regression.md) and the [requirements audit](REQUIREMENTS_AUDIT.md).

To inspect existing baseline scores without fitting or raw-data access:

```bash
python -m experiments.audit_models --results results/2026-11-28_13-00-22-945575/classification_cv.csv --scores-only
```

This selects the original comparison explicitly. To inspect the December baseline,
use `results/rolling_calendar_2026-12-09_01-52-21/baseline/2026-12-09_01-58-07-292679/classification_cv.csv`.
Do not pass the combined four-variant table: its repeated fold/model keys are
intentionally rejected. The score auditor does not accept tuning's `outer_year`
schema or relabel experiments automatically. Omitting `--scores-only` also
fits the preserved current-config feature preparation for the first configured
fold; those feature counts are not evidence about the selected historical model.

## Current saved-model schema and SHAP

The provisioned Logistic Regression artifact uses the following 38 selected transformed columns in this exact order. The names were read from the locally provisioned Classification SHAP reference whose SHA-256 is recorded in the [artifact manifest](../webapp/artifact_manifest.json); the matching reference is included in Git. The probability threshold is 0.425 and the finalist Logistic `C` is 0.0010286911464514252. Local SHAP explains log-odds relative to a fixed 5,634-purchase pre-2024 reference; global importance is descriptive, not causal or a holdout metric. The final model also used later mature training purchases.

```text
categorical__purchase_month_10
categorical__purchase_month_11
categorical__purchase_month_3
categorical__purchase_month_9
categorical__purchase_day_of_week_5
rare_categorical__transport_method_Maybe Tomorrow Delivery 11
rare_categorical__transport_method_Maybe Tomorrow Delivery 68
rare_categorical__salesperson_VLOOKUP Master 1
rare_categorical__salesperson_VLOOKUP Master 4
numeric__Total Imp_
numeric__days_since_previous_purchase
numeric__customer_tenure_days
numeric__prior_purchase_count
numeric__prior_total_spend
numeric__prior_std_purchase_value
numeric__prior_min_purchase_value
numeric__prior_max_purchase_value
numeric__prior_mean_gap_days
numeric__prior_std_gap_days
numeric__purchase_count_30d
numeric__spend_30d
numeric__purchase_count_90d
numeric__spend_90d
numeric__purchase_count_180d
numeric__spend_180d
numeric__purchase_count_365d
numeric__spend_365d
numeric__recency_ratio
numeric__purchases_per_year
numeric__recent_count_share
numeric__discount_pct
numeric__value_per_line
numeric__value_cv
numeric__avg_purchase_value_90d
numeric__avg_purchase_value_ratio
numeric__days_until_easter
numeric__days_until_christmas
numeric__purchase_year
```

[Follow the conditional prediction code](DEFENSE_GUIDE.md#17-serve-conditional-predictions).
