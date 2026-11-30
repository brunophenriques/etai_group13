# ETAI Group 13 --- Regression: Initial Results and Next Steps

**Experiments:** Initial regression \
**Runs:** '2026-11-28_19-25-14-665234' (initial, 28 November 2026), '2026-11-30_11-16-25-401046' (Experiment A) and '2026-11-30_11-17-33-769682' (Experiment B)\
**Last update:** 30 November 2026\
**Target:** `spend_next_90d`\
**Prediction horizon:** 90 days\
**Validation strategy:** Expanding window\
**CV years:** 2020, 2021, 2022, 2023\
**Holdout year:** 2024 (excluded from cross-validation)\
**Primary metric:** RMSE\
**Target forms evaluated:** Original euros and `log1p` transformation

------------------------------------------------------------------------

## 1. Objective

This document records and interprets the first regression experiment for
ETAI Group 13. The goal is to predict the amount a customer will spend
during the next 90 days (`spend_next_90d`), using information available
at the prediction point.

The initial benchmark compares several model families and two target
representations. The results are intended to guide the next experiments,
not to establish the final model.

The regression task is conditional on customers who returned and for
whom the future spending amount is known. It therefore estimates
spending among these eligible customers, rather than spending for every
customer in the dataset.

------------------------------------------------------------------------

## Update of 30 November 2026

Since the first version of this document the following was done:

-   **CatBoost Regressor and LightGBM Regressor were added** to the benchmark
    (Section 8).
-   **Two controlled experiments were run** to measure the impact of
    `warehouse`, `commercial_zone` and `document_series` on the regression
    metrics: **Experiment A** (with the three features) and **Experiment B**
    (without them), using the same folds, models, hyperparameters and seed
    (Section 7).
-   **Result:** removing the three features has no measurable impact on the
    regression metrics. The differences between A and B are at most
    about €22 in RMSE and €12 in MAE for the models with a stable result, against
    fold-to-fold RMSE standard deviations of €218 to €760. The three features are
    **removed from the regression feature set**.
-   Two problems that affect how the results must be read were identified
    (Sections 4.6 and 9.5): the linear models on the log target are not valid
    results, and `purchase_year` is still being created.

------------------------------------------------------------------------

## 2. Experimental setup

### 2.1 Validation

The experiment uses an expanding-window temporal cross-validation
strategy:

-   2020
-   2021
-   2022
-   2023

The 2024 holdout is kept out of cross-validation and should only be used
after the modelling and selection decisions have been made.

| Fold | Training rows | Validation rows | Features, Experiment A | Features, Experiment B |
| --- | ---: | ---: | ---: | ---: |
| 2020 | 1,362 | 393 | 74 | 67 |
| 2021 | 1,706 | 419 | 74 | 67 |
| 2022 | 2,159 | 295 | 75 | 67 |
| 2023 | 2,503 | 430 | 76 | 68 |

The initial run of 28 November has the same number of features as Experiment A
(74, 74, 75 and 76).

Preprocessing is fitted separately within each training fold. Validation
data is transformed without refitting learned imputers, encoders or
scalers. This helps avoid leakage from the validation data into
preprocessing.

### 2.2 Target representations

Two target representations were compared:

-   **Euros:** models are trained directly to predict the target in its
    original scale.
-   **Log:** models are trained on a `log1p`-transformed target.
    Predictions are converted back to euros for evaluation.

Metrics are reported in euros (original scale), including for models
trained using the log transformation.

### 2.3 Models

The initial benchmark included:

-   Dummy Mean
-   Dummy Median
-   Ridge Regression
-   Lasso Regression
-   Random Forest Regressor
-   HistGradientBoosting Regressor
-   AdaBoost Regressor
-   XGBoost Regressor

**CatBoost Regressor and LightGBM Regressor were added in Experiments A and B**,
for a total of ten model families (eighteen model and target-form combinations).

The dummy models provide baseline comparisons. The other models cover
linear methods, bagging/tree-based methods and boosting methods.

| Model | Main parameters |
| --- | --- |
| Ridge | `alpha` = 1.0 |
| Lasso | `alpha` = 1.0, `max_iter` = 10,000 |
| Random Forest | 300 trees, `min_samples_leaf` = 5 |
| HistGradientBoosting | `max_iter` = 200, `learning_rate` = 0.05, `max_leaf_nodes` = 15 |
| AdaBoost | 200 estimators, `learning_rate` = 0.05 |
| XGBoost | 300 estimators, `learning_rate` = 0.05, `max_depth` = 4 |
| LightGBM (new) | 300 estimators, `learning_rate` = 0.05, `num_leaves` = 31, `max_depth` = -1 |
| CatBoost (new) | 300 iterations, `learning_rate` = 0.05, `depth` = 6 |

### 2.4 Metrics

The primary metric is **RMSE** (Root Mean Squared Error). Additional
metrics are:

-   **MAE:** average absolute prediction error; less sensitive to large
    errors than RMSE.
-   **R²:** proportion of variance explained relative to predicting the
    validation-fold mean. Negative values indicate performance worse
    than this reference.
-   **Pearson correlation:** measures linear association between
    predictions and actual values. A high correlation does not
    necessarily mean low prediction error.

Lower RMSE and MAE are better. Higher R² is generally better, and
Pearson is useful as a supplementary measure.


### 2.5 EDA of the regression target and relevant predictors

The initial EDA examined the distribution of `spend_next_90d` and its
relationship with selected historical customer features. The main findings
are summarized below.

#### Target distribution

The target has a strongly positively skewed distribution, with most
customers showing relatively low future spending and a smaller group
showing very high spending. The mean is **€1,921.53**, substantially above
the median of **€985.74**. This gap indicates that the mean is pulled
upwards by high-spending observations, while the median better represents
the spending level of a typical customer.

The distribution is concentrated mostly below approximately **€2,500**,
but has a long right tail extending beyond **€25,000**. These high values
should not automatically be removed: they may correspond to genuine,
commercially important customers.

This skewness matters for model training and evaluation. In particular,
squared-error objectives and RMSE give large errors on high-spending
observations considerable influence. The EDA therefore motivated testing
both the original target and a `log1p` transformation, as well as models
that may be less sensitive to extreme values.

The log transformation makes the target distribution less skewed and
reduces the relative influence of the largest observations during
training. It does not, however, guarantee better performance after
predictions are converted back to euros. The first benchmark confirms
that the effect is model- and metric-dependent: log training improved
MAE for several tree-based models, but did not consistently improve RMSE,
and performed poorly for Ridge and Lasso in this experiment.

#### Historical spending and future spending

The EDA found a positive relationship between historical spending and
`spend_next_90d`: customers who have spent more in the past tend, on
average, to spend more in the following 90 days. However, the relationship
has substantial dispersion. Customers with similar historical spending
can have very different future spending, and high historical spend does
not always imply high future spend.

`prior_total_spend` therefore appears to be a potentially useful
predictor, but it is not sufficient on its own. It should be considered
together with measures of purchase frequency, average purchase value,
recency, and spending over recent time windows (`spend_90d`,
`spend_180d` and `spend_365d`). In combination, these features may help
distinguish historically valuable customers who have become inactive
from customers who remain active.

#### Purchase frequency

Future spending tends to increase with the number of previous purchases.
In the EDA, the group with more than 50 previous purchases had an average
future spend of **€3,884.49**, approximately four times the average for
the group with 0–1 previous purchases.

The increase does not appear to be linear, and is particularly marked
for the highest-frequency group. This supports retaining tree-based
models in the comparison, since they can capture non-linear patterns and
feature interactions without requiring these relationships to be
specified manually. It does not establish that tree-based models will
necessarily outperform linear models; the cross-validation results
remain the basis for that comparison.

#### Recency

Most future transactions in the analyzed data occur when the customer
has purchased relatively recently, typically within approximately
100–200 days of the previous purchase. As the time since the previous
purchase increases, the number of observations becomes smaller and
future spending tends to fall towards residual amounts.

This suggests a non-linear, inverse relationship between recency and
future spending: customers who have been inactive for longer generally
show lower future spending. Recency features should therefore remain
important candidates for the regression feature set.

#### Correlation and redundancy among spending features

The spending variables are strongly correlated, particularly when their
time windows overlap:

| Feature pair | Correlation |
| --- | ---: |
| `spend_180d` and `spend_365d` | 0.89 |
| `prior_total_spend` and `spend_365d` | 0.86 |
| `spend_90d` and `spend_180d` | 0.79 |

The analyzed spending features have correlations of approximately
**0.30–0.59** with the target, with stronger correlations generally
observed for longer spending windows.

This redundancy is relevant to linear models and feature selection.
Ridge and Lasso can help manage correlated predictors through
regularization, while tree-based models may be less affected by
multicollinearity, although redundant features can still affect
interpretation and feature importance.

A possible feature-engineering experiment is to create ratios or
relative measures between spending windows, such as recent spending
relative to annual spending. Such features could help represent whether
a customer's spending is increasing or declining. They should be tested
inside the temporal validation pipeline, with all calculations using
information available at the prediction point.


### 2.6 Experiments A and B

Both experiments were run with the same temporal folds (2020 to 2023), preprocessing,
models, hyperparameters and random seed (42). They differ only in the three
categorical features under test:

| Experiment | Run | `warehouse`, `commercial_zone`, `document_series` | Features per fold |
| --- | --- | --- | --- |
| A | '2026-11-30_11-16-25-401046' | Included | 74, 74, 75, 76 |
| B | '2026-11-30_11-17-33-769682' | Removed (`drop_columns`, `categorical_columns` and `min_frequency_by_column`) | 67, 67, 67, 68 |

For the eight original models, Experiment A reproduces the run of 28 November
exactly (the fold-level values are identical), so the table in Section 3 is also
the Experiment A result for those models. The complete Experiment A summary,
including CatBoost and LightGBM, was not available when this document was
updated; for those two models only the results of folds 2020 to 2022 of
Experiment A are used (Section 7.3).

------------------------------------------------------------------------

## 3. Overall cross-validation results

### 3.1 Initial benchmark (also Experiment A for these eight models)

The table below ranks the models by mean RMSE across the four validation
folds.

  ---------------------------------------------------------------------------------------------------------
       Rank Model                  Target    Mean RMSE (€)   RMSE std   Mean MAE (€)      Mean R²      Mean
                                   form                           (€)                               Pearson
  --------- ---------------------- -------- -------------- ---------- -------------- ------------ ---------
          1 Lasso                  Euros      **2,183.05**     217.72       1,415.15       0.2709    0.6747

          2 Ridge                  Euros          2,184.99     218.46       1,424.42       0.2693    0.6742

          3 Random Forest          Euros          2,223.54     450.93       1,392.22   **0.2855**    0.6556

          4 HistGradientBoosting   Log            2,284.85     708.44   **1,308.62**       0.2835    0.6368

          5 Random Forest          Log            2,304.50     760.13       1,272.17       0.2707    0.6280

          6 HistGradientBoosting   Euros          2,388.87     437.49       1,443.47       0.1810    0.6144

          7 XGBoost                Euros          2,396.23     309.79       1,446.12       0.1200    0.6432

          8 XGBoost                Log            2,427.64     722.70       1,374.51       0.1888    0.5825

          9 AdaBoost               Euros          2,458.26     489.22       1,723.73       0.1340    0.5911

         10 AdaBoost               Log            2,543.25     710.59       1,361.81       0.1033    0.5797

         11 Dummy Mean             Euros          2,694.66     658.46       1,759.02      -0.0158    0.0000

         12 Dummy Median           Euros          2,891.11     704.87       1,649.08      -0.1695    0.0000

         13 Lasso                  Log            2,938.50     716.09       1,646.55      -0.2082    0.1692

         14 Ridge                  Log            5,031.28   1,711.72       1,823.82      -3.7297    0.4895
  ---------------------------------------------------------------------------------------------------------

*Note: Results are means across the four folds. The standard deviation
describes variation between fold-level scores, not uncertainty from
repeated random sampling.*

### 3.2 Experiment B: all models, without `warehouse`, `commercial_zone` and `document_series`

Ranked by mean RMSE across the four validation folds. CatBoost and LightGBM are included.

| Rank | Model | Target form | Mean RMSE (€) | RMSE std (€) | Mean MAE (€) | Mean R² | Mean Pearson |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Lasso | Euros | **2,177.77** | 223.27 | 1,413.94 | 0.2741 | 0.6733 |
| 2 | Ridge | Euros | 2,180.87 | 224.19 | 1,420.64 | 0.2721 | 0.6732 |
| 3 | Random Forest | Euros | 2,223.84 | 455.43 | 1,389.79 | 0.2858 | 0.6549 |
| 4 | Random Forest | Log | 2,304.96 | 760.49 | 1,271.54 | 0.2705 | 0.6283 |
| 5 | HistGradientBoosting | Log | 2,307.11 | 690.92 | 1,309.22 | 0.2681 | 0.6350 |
| 6 | CatBoost | Log | 2,308.74 | 748.56 | 1,284.73 | 0.2704 | 0.6315 |
| 7 | CatBoost | Euros | 2,312.79 | 506.02 | 1,394.17 | 0.2430 | 0.6392 |
| 8 | LightGBM | Euros | 2,356.64 | 534.76 | 1,454.06 | 0.2162 | 0.6029 |
| 9 | LightGBM | Log | 2,383.19 | 718.39 | 1,373.62 | 0.2191 | 0.6036 |
| 10 | XGBoost | Euros | 2,396.57 | 294.17 | 1,457.10 | 0.1201 | 0.6395 |
| 11 | HistGradientBoosting | Euros | 2,408.62 | 441.33 | 1,455.53 | 0.1677 | 0.6103 |
| 12 | XGBoost | Log | 2,422.18 | 699.87 | 1,371.86 | 0.1908 | 0.5881 |
| 13 | AdaBoost | Euros | 2,467.40 | 496.09 | 1,723.80 | 0.1281 | 0.5890 |
| 14 | AdaBoost | Log | 2,556.72 | 699.75 | 1,368.87 | 0.0931 | 0.5735 |
| 15 | Dummy Mean | Euros | 2,694.66 | 658.46 | 1,759.02 | -0.0158 | 0.0000 |
| 16 | Dummy Median | Euros | 2,891.11 | 704.87 | 1,649.08 | -0.1695 | 0.0000 |
| 17 | Lasso | Log | 2,938.50 | 716.09 | 1,646.55 | -0.2082 | 0.1692 |
| 18 | Ridge | Log | 5,076.48 | 1,654.19 | 1,828.97 | -3.7866 | 0.4902 |

*Note: Results are means across the four folds; the standard deviation describes variation between fold-level scores.*

The top of the ranking is almost the same as in the initial benchmark: Lasso and Ridge in euros have the lowest RMSE, Random Forest in euros has the highest R² (0.2858) and Random Forest in log has the lowest MAE (€1,271.54). CatBoost (log) is the best of the two new models (RMSE €2,308.74, MAE €1,284.73).

------------------------------------------------------------------------

## 4. Initial interpretation

### 4.1 Linear models are competitive

Lasso and Ridge trained on the target in euros achieved the lowest mean
RMSE in the initial benchmark. Their results are very close:

-   Lasso: RMSE = €2,183.05
-   Ridge: RMSE = €2,184.99

This suggests that a relatively simple linear relationship, after the
current feature engineering and preprocessing, captures useful signal
for predicting spending. Lasso and Ridge should remain candidates for
further investigation and tuning.

### 4.2 Tree-based models show a different trade-off

Random Forest trained in euros achieved the highest mean R² (0.2855) and
a mean MAE of €1,392.22. It had a higher RMSE than Lasso and Ridge, but
lower MAE than both.

HistGradientBoosting and Random Forest trained using the log target
achieved the lowest mean MAE among the reported models:

-   Random Forest (log): €1,272.17
-   HistGradientBoosting (log): €1,308.62

However, their mean RMSE was higher and the fold-to-fold RMSE
variability was substantial. This may indicate that these models make
comparatively smaller errors for many observations, while still making
some large errors. This hypothesis should be checked with error analysis
rather than assumed.

### 4.3 The benchmark models beat the dummy baselines

The strongest models outperform Dummy Mean and Dummy Median on mean
RMSE. This indicates that the features contain predictive information
beyond a constant prediction.

The improvement over the dummy baselines is encouraging, although
performance is not yet sufficiently stable to select a final model.

### 4.4 Results are not uniform across folds

Model performance varies considerably by validation year. In some folds,
models perform well; in others, the results are weaker. This suggests
that temporal differences in customer behaviour, target distribution,
data quality or feature availability may affect model performance.

The cross-validation mean alone is therefore not sufficient. Fold-level
results and temporal diagnostics should be reviewed before model
selection.

### 4.5 CatBoost and LightGBM

Neither new model beats the best existing ones on its own (details in Section 8). CatBoost
trained on the log target reaches RMSE €2,308.74 and MAE €1,284.73, in the same range as
Random Forest (log) and HistGradientBoosting (log). CatBoost in euros has the most stable R² of the
tree-based models (standard deviation 0.05).

### 4.6 The Ridge and Lasso results on the log target are not valid performance estimates

-   **Lasso (log) ignores the features.** Its RMSE is identical in Experiments A and B, fold by fold
    (€2,171.47, €3,417.15, €2,499.87 and €3,665.50), although the feature set changed. Its predictions therefore
    do not depend on the features. This is consistent with `alpha` = 1.0 being too strong for a target on the
    log scale, which shrinks the coefficients to zero and leaves an almost constant prediction. It should be
    confirmed by inspecting the fitted coefficients.
-   **Ridge (log) explodes.** Its RMSE is €6,378, €2,744, €5,069 and €6,114 in the four folds. A linear model can
    produce extreme predictions on the log scale, and converting them back with `expm1` amplifies them into
    unrealistic amounts of money.
-   The same `alpha` is also not appropriate for both target forms: in euros it hardly regularizes (which is why
    Lasso and Ridge give almost identical results in Section 5.2), and in log it removes all signal.

These two rows must not be used to conclude that linear models are worse on the log target. They show that the
target back-transformation and the regularization strength need to be handled properly (Section 10, Step 5).

------------------------------------------------------------------------

## 5. Fold-level results for selected models

### 5.1 Lasso --- Euros

  Fold     RMSE (€)    MAE (€)        R²   Pearson
  ------ ---------- ---------- --------- ---------
  2020     2,122.88   1,556.93   -0.1024    0.5862
  2021     2,144.95   1,353.47    0.5048    0.7330
  2022     1,974.99   1,338.25    0.2279    0.6997
  2023     2,489.40   1,411.95    0.4532    0.6798

Lasso's RMSE is relatively consistent across the folds compared with
several tree-based models, although its R² varies. The negative R² in
2020 indicates that it did not outperform the fold-specific mean
baseline in that year. Its stronger results in 2021 and 2023 suggest
that performance depends on the temporal validation period.

### 5.2 Ridge --- Euros

  Fold     RMSE (€)    MAE (€)        R²   Pearson
  ------ ---------- ---------- --------- ---------
  2020     2,123.73   1,560.57   -0.1033    0.5873
  2021     2,138.29   1,365.59    0.5078    0.7310
  2022     1,982.63   1,344.86    0.2220    0.6996
  2023     2,495.30   1,426.66    0.4506    0.6789

Ridge and Lasso have almost identical fold-level results, indicating
that the current settings do not give a meaningful performance
difference between the two regularized linear models.

### 5.3 Random Forest --- Euros

  Fold     RMSE (€)    MAE (€)       R²   Pearson
  ------ ---------- ---------- -------- ---------
  2020     1,959.00   1,396.39   0.0612    0.5998
  2021     2,326.61   1,360.98   0.4173    0.7162
  2022     1,796.15   1,299.02   0.3614    0.7389
  2023     2,812.38   1,512.50   0.3022    0.5675

Random Forest performs well in 2020 and 2022, but its RMSE increases
considerably in 2023. Its variation across folds is higher than that of
Lasso and Ridge.

### 5.4 HistGradientBoosting --- Log

  Fold     RMSE (€)    MAE (€)       R²   Pearson
  ------ ---------- ---------- -------- ---------
  2020     1,633.80   1,088.38   0.3470    0.6082
  2021     2,711.85   1,501.21   0.2084    0.6972
  2022     1,735.67   1,129.48   0.4037    0.7341
  2023     3,058.07   1,515.43   0.1749    0.5076

HistGradientBoosting trained on the log target achieves comparatively
low MAE in 2020 and 2022. Its RMSE is considerably worse in 2021 and
2023, reinforcing the need to examine the distribution of prediction
errors and the target values in each fold.

------------------------------------------------------------------------

## 6. Comparing target transformations

The log transformation did not improve every model.

  ----------------------------------------------------------------------------------
  Model                   RMSE in euros  RMSE with log   MAE in euros   MAE with log
                                                target                        target
  ---------------------- -------------- -------------- -------------- --------------
  Lasso                    **2,183.05**       2,938.50       1,415.15       1,646.55

  Ridge                    **2,184.99**       5,031.28       1,424.42       1,823.82

  Random Forest            **2,223.54**       2,304.50       1,392.22   **1,272.17**

  HistGradientBoosting     **2,388.87**   **2,284.85**       1,443.47   **1,308.62**

  AdaBoost                 **2,458.26**       2,543.25       1,723.73   **1,361.81**

  XGBoost                  **2,396.23**       2,427.64       1,446.12   **1,374.51**
  ----------------------------------------------------------------------------------

The log transformation seems more promising for some tree-based models
when MAE is considered, but it does not consistently improve RMSE. For
the linear models, training with the log target performed substantially
worse in this benchmark.

The transformation should therefore be considered model-dependent. It is
not necessary to use the same target representation for every algorithm.

------------------------------------------------------------------------

## 7. Feature investigation: `warehouse`, `commercial_zone` and `document_series`

The classification pipeline performs feature selection independently within each fold. The three features (`warehouse`, `commercial_zone` and `document_series`) are discarded in most cases by this process, but they are not explicitly removed from the classification configuration.

Regression currently has no feature selection. Therefore, their contribution had to be evaluated independently before deciding whether to remove them explicitly from the regression feature set. A feature that is not useful for predicting whether a customer returns may still help predict the amount spent.

### 7.1 Design

Two runs with everything else equal (folds, preprocessing, models, hyperparameters, seed):

-   **Experiment A:** the three features included.
-   **Experiment B:** the three features removed.

In the plan of the first version of this document, A corresponds to the baseline and B to the experiment that
removes all three ("Experiment D"). The individual removals (one feature at a time) were not run; they are not
needed for the decision below.

### 7.2 Results: Experiment A versus Experiment B

Mean over the four folds. `Δ` is B minus A (negative means that removing the features improved the metric).

| Model | Target form | RMSE A (€) | RMSE B (€) | Δ RMSE | MAE A (€) | MAE B (€) | Δ MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lasso | Euros | 2,183.05 | 2,177.77 | -5.3 | 1,415.15 | 1,413.94 | -1.2 |
| Ridge | Euros | 2,184.99 | 2,180.87 | -4.1 | 1,424.42 | 1,420.64 | -3.8 |
| Random Forest | Euros | 2,223.54 | 2,223.84 | +0.3 | 1,392.22 | 1,389.79 | -2.4 |
| HistGradientBoosting | Log | 2,284.85 | 2,307.11 | +22.3 | 1,308.62 | 1,309.22 | +0.6 |
| Random Forest | Log | 2,304.50 | 2,304.96 | +0.5 | 1,272.17 | 1,271.54 | -0.6 |
| HistGradientBoosting | Euros | 2,388.87 | 2,408.62 | +19.7 | 1,443.47 | 1,455.53 | +12.1 |
| XGBoost | Euros | 2,396.23 | 2,396.57 | +0.3 | 1,446.12 | 1,457.10 | +11.0 |
| XGBoost | Log | 2,427.64 | 2,422.18 | -5.5 | 1,374.51 | 1,371.86 | -2.6 |
| AdaBoost | Euros | 2,458.26 | 2,467.40 | +9.1 | 1,723.73 | 1,723.80 | +0.1 |
| AdaBoost | Log | 2,543.25 | 2,556.72 | +13.5 | 1,361.81 | 1,368.87 | +7.1 |
| Dummy Mean | Euros | 2,694.66 | 2,694.66 | +0.0 | 1,759.02 | 1,759.02 | +0.0 |
| Dummy Median | Euros | 2,891.11 | 2,891.11 | +0.0 | 1,649.08 | 1,649.08 | +0.0 |
| Lasso | Log (*) | 2,938.50 | 2,938.50 | +0.0 | 1,646.55 | 1,646.55 | +0.0 |
| Ridge | Log (*) | 5,031.28 | 5,076.48 | +45.2 | 1,823.82 | 1,828.97 | +5.2 |

(*) Not a valid performance estimate (Section 4.6). Lasso (log) is identical in A and B.

For the twelve valid model and target-form combinations:

-   The largest absolute change in RMSE is **€22.3** (HistGradientBoosting, log) and the largest absolute change in
    MAE is **€12.1** (HistGradientBoosting, euros). The usual change is below €10.
-   The sign is mixed: removing the features slightly improved Lasso and Ridge and slightly worsened HistGradientBoosting,
    AdaBoost and XGBoost (euros).
-   The changes are small compared with the fold-to-fold RMSE standard deviation (€218 to €760): the largest
    change is about 3% of it.
-   The ranking of the models does not change at the top: Lasso (euros), Ridge (euros), Random Forest (euros).

Fold-level paired differences in RMSE (B minus A) for the leading candidates:

| Model | Target form | 2020 | 2021 | 2022 | 2023 |
| --- | --- | ---: | ---: | ---: | ---: |
| Lasso | Euros | +3.5 | -9.4 | -15.6 | +0.5 |
| Ridge | Euros | +3.2 | -3.0 | -17.4 | +0.7 |
| Random Forest | Euros | +2.1 | +11.1 | -12.3 | +0.3 |
| Random Forest | Log | -0.5 | +0.0 | +0.8 | +1.5 |
| HistGradientBoosting | Log | +1.5 | +31.8 | +71.6 | -15.8 |

The largest fold-level difference for these models is €71.6 (HistGradientBoosting, log, 2022), and for the linear
models and Random Forest in euros it never exceeds €18.

### 7.3 CatBoost and LightGBM (folds 2020 to 2022)

Only the 2020 to 2022 folds of Experiment A were available for these two models. Means over those three folds:

| Model | Target form | RMSE A (€) | RMSE B (€) | Δ RMSE | MAE A (€) | MAE B (€) | Δ MAE | Δ RMSE by fold (2020, 2021, 2022) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LightGBM | Euros | 2,204.43 | 2,172.33 | -32.1 | 1,422.79 | 1,415.73 | -7.1 | -32.9, -34.2, -29.3 |
| LightGBM | Log | 2,215.32 | 2,152.55 | -62.8 | 1,331.81 | 1,307.01 | -24.8 | +7.1, +44.8, -240.2 |
| CatBoost | Euros | 2,073.22 | 2,113.20 | +40.0 | 1,339.80 | 1,347.82 | +8.0 | +22.5, +100.3, -2.8 |
| CatBoost | Log | 2,029.03 | 2,068.23 | +39.2 | 1,209.99 | 1,227.47 | +17.5 | -4.8, +40.2, +82.2 |

The direction of the change depends on the model (LightGBM improves, CatBoost worsens) and on the fold: for
LightGBM (log), the fold-level difference goes from +€7 to -€240. This variation between folds is larger than
the effect being measured and shows how unstable the boosting models are with this little data. The result is
inconclusive about the individual direction, which is consistent with no systematic impact.

### 7.4 Conclusion and decision

**The three features have no measurable impact on the regression metrics.** The differences between the runs
are a small fraction of the variation between folds, they have mixed signs, and they do not change the ranking
of the leading models.

**Decision: `warehouse`, `commercial_zone` and `document_series` are explicitly removed from the regression feature set.** This decision is based on the results of Experiments A and B, which showed no measurable impact on regression performance.

This is consistent with the classification results, where the feature selection process discards these variables in most folds. However, the two tasks handle them differently: classification relies on fold-level feature selection, whereas regression uses an explicit task-specific exclusion because no feature selection is currently applied.

**Limits of this evidence:** the comparison is based on four noisy folds, so it shows that no impact could be
detected, not that the impact is zero. The three features were only tested together, and the decision rests
mainly on points 2 and 3. The decision should be revisited only if a later step (tuning or feature selection)
gives a reason to do so.

------------------------------------------------------------------------

## 8. Additional models: CatBoost and LightGBM

CatBoost Regressor and LightGBM Regressor were added in Experiments A and B (results below are Experiment B,
four folds).

| Model | Target form | Mean RMSE (€) | RMSE std (€) | Mean MAE (€) | Mean R² | R² std |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CatBoost | Log | 2,308.74 | 748.56 | 1,284.73 | 0.2704 | 0.1439 |
| CatBoost | Euros | 2,312.79 | 506.02 | 1,394.17 | 0.2430 | 0.0505 |
| LightGBM | Euros | 2,356.64 | 534.76 | 1,454.06 | 0.2162 | 0.0611 |
| LightGBM | Log | 2,383.19 | 718.39 | 1,373.62 | 0.2191 | 0.1158 |

**Interpretation**

-   CatBoost is competitive: with the log target it is in the same range as Random Forest (log) and
    HistGradientBoosting (log) (RMSE about €2,305 to €2,309), and with the euro target it is the tree-based model
    with the most stable R² across folds. It does not improve on the leading models: Lasso (euros) is better in
    RMSE (€2,177.77) and Random Forest (log) in MAE (€1,271.54).
-   LightGBM ranks below CatBoost and below the other tree-based models, in both target forms, and it is better than
    XGBoost, AdaBoost and HistGradientBoosting (euros) in RMSE.
-   Both are therefore kept in the comparison and CatBoost (log) is a candidate for tuning, while LightGBM has a lower
    priority.

**Note:** CatBoost and LightGBM were not covered in the lectures. The project allows them, but any model that is
reported must be one that the group can explain in the defense.

**Pending model comparison:** the optional ElasticNet and ExtraTrees from the original plan were not added.


------------------------------------------------------------------------

## 9. Limitations and checks to complete

The experiment notes indicate that feature availability and leakage
verification are not fully complete. This should be treated as a
priority before extensive tuning or final model selection.

### 9.1 Temporal feature availability and leakage

For each feature, verify that it is available at the prediction date and
uses only information from the past. In particular, review:

-   `spend_90d`
-   `purchase_count_90d`
-   `days_since_previous_purchase`
-   `prior_mean_purchase_value`
-   Other historical purchase statistics
-   Date-derived features
-   Customer metadata and any feature-selection process

No feature should incorporate purchases or other information occurring
after the prediction point.

### 9.2 Regression eligibility

Only customers who returned and have a known future spend are included
in regression training and validation. This is appropriate for a
conditional spending model, but the report should make this scope
explicit.

### 9.3 Temporal variation

The validation scores vary between years. Investigate whether this is
associated with:

-   Changes in target distribution or customer behaviour
-   Changes in the number or type of customers
-   Changes in data quality or feature availability
-   Outliers or extreme spending values
-   Differences in training history across folds

### 9.4 Feature selection

Feature selection is enabled in the current pipeline. Confirm that
selection is performed using only the training portion of each fold and
that the selection procedure is suitable for regression. The
configuration excerpt contains methods and scoring settings associated
with classification; verify that regression uses appropriate
methods/scoring rather than reusing classification-specific settings
inadvertently.

### 9.5 Issues found in the configuration of the experiments

-   **`purchase_year` is still created** (`date_features.extract` includes `year`). The test set covers 2025 and 2026,
    outside the training range: linear models extrapolate the year and tree models treat all later years as the last
    year seen. It should be removed (or the effect tested) for regression.
-   **Regression has no feature selection.** The consensus selectors support classification only
    (`feature_selection.enabled: true` has no effect on the regression runs); the number of features is the number
    of encoded features (67 or 68 in Experiment B). The classification-specific settings in the configuration
    (F1 scoring, logistic L1, `mrmr_classif`) must not be reused as they are.
-   **`alpha` = 1.0 for Ridge and Lasso in both target forms** (Section 4.6).
-   **The log back-transformation is not limited or bias-corrected**, which makes Ridge and Lasso on the log target
    unusable (Section 4.6).
-   **CatBoost `verbose: False` is placed outside `parameters`** in the configuration, so it is ignored (CatBoost
    prints its training log). It should be moved inside `parameters`.

------------------------------------------------------------------------

## 10. Proposed next steps

The sequence below reflects what has been completed since the first version of this document.

### Step 1 --- Extend the target and predictor EDA (partially completed)

The first EDA pass is documented in Section 2.5. The remaining checks are:

-   Compare the target distribution separately across the 2020–2023 validation folds and the 2024 holdout.
-   Quantify the number and proportion of very high-spending observations, without automatically removing genuine
    customers.
-   Examine whether the largest target values disproportionately influence fold-level RMSE and model residuals.
-   Confirm the number of eligible customers in each fold (already available: 393, 419, 295 and 430 validation
    customers).
-   Explore engineered ratios between recent and longer-term spending windows, using only information available at
    the prediction point.

### Step 2 --- Audit feature availability and leakage (to do)

-   Review the prediction date and feature construction logic.
-   Verify that all historical aggregates use data available before the prediction date.
-   Check that feature selection and preprocessing are fitted within each training fold.
-   Document any features excluded due to leakage or availability concerns.

**This step should be completed before interpreting tuning results as reliable.**

### Step 3 --- Fix the target back-transformation and the linear models (to do, next)

Goal: a second baseline in which the results are valid for all models.

-   **Limit the predictions of models trained on the log target** to the range seen in training before converting back
    to euros, so that `expm1` cannot produce absurd amounts.
-   **Choose `alpha` for Ridge and Lasso by cross-validation inside the training fold** (separately for each target
    form). The training rows are not stored in date order, so the inner folds must be shuffled; the validation fold is
    never used.
-   **Evaluate a bias correction for the log target** (smearing factor estimated on cross-validated residuals of the
    training fold), because converting a log prediction back with `expm1` systematically underestimates the mean spend
    and the best correction depends on the main metric.
-   **Remove `purchase_year`** from the regression features, and move CatBoost `verbose` inside `parameters`.
-   Keep all changes specific to regression: the classification settings and results must not change.

### Step 4 --- Error analysis for promising models (to do)

For a shortlist of models, analyze:

-   Actual versus predicted values
-   Residual distribution
-   Residuals versus actual spending
-   Error by spending range
-   Underprediction and overprediction
-   Fold/year-specific errors
-   Performance on high-spending customers

### Step 5 --- Feature selection for regression (to do)

Regression currently has no feature selection. Evaluate regression-specific methods inside each training fold
(for example, coefficients of a regularized linear model, importance by permutation, and the regression versions of
the selectors used in classification), and compare them with the full feature set.

### Step 6 --- Hyperparameter tuning (to do)

Tune only the promising models. Candidate models currently include:

-   Lasso
-   Ridge
-   Random Forest
-   HistGradientBoosting
-   CatBoost
-   XGBoost, if its results after Step 5 justify further work
-   LightGBM, with lower priority

Use the temporal validation strategy. Tuning must not use the 2024 holdout.

### Step 7 --- Final model selection (to do)

Choose the final model using the agreed primary metric (RMSE), while also considering MAE, R², fold stability, model
complexity and interpretability. The differences between the leading models are smaller than the variation between
folds, so compare them fold by fold and not only through the mean.

Do not choose solely on one fold or one metric. A model with slightly better average performance but unstable
results may not be the best practical choice.

### Step 8 --- Evaluate on the 2024 holdout (to do)

Once model choices, features and tuning are finalized, evaluate the selected model on the holdout year 2024. This
should be a final evaluation and should not be used repeatedly to make model decisions.


------------------------------------------------------------------------

## 11. Experimental roadmap

| Stage | Experiment / task | Main purpose | Status |
| ---: | --- | --- | --- |
| 1 | Initial model benchmark | Establish baseline performance | Completed |
| 2 | Target distribution and temporal analysis | Understand target variability and outliers | Partially completed (first EDA done; fold-level diagnostics to do) |
| 3 | Leakage and feature availability audit | Confirm validity of features | To do |
| 4 | Feature ablation (`warehouse`, `commercial_zone`, `document_series`) | Measure feature contribution | **Completed** (no measurable impact; features removed) |
| 5 | Add CatBoost and LightGBM | Expand model comparison | **Completed** |
| 6 | Baseline v2: back-transformation, `alpha` by cross-validation, remove `purchase_year` | Valid results for all models | To do (next) |
| 7 | Feature selection for regression | Reduce noise with few training rows | To do |
| 8 | Error analysis | Understand failure patterns | To do |
| 9 | Hyperparameter tuning | Improve promising models | To do |
| 10 | Final model selection | Select model using CV evidence | To do |
| 11 | 2024 holdout evaluation | Final out-of-sample assessment | To do |


------------------------------------------------------------------------

## 12. Current conclusion

The regression benchmark provides a useful starting point. In Experiment B (without `warehouse`, `commercial_zone`
and `document_series`), Lasso and Ridge trained directly on euros have the lowest mean RMSE (€2,177.77 and
€2,180.87), Random Forest in euros has the highest mean R² (0.2858), and Random Forest and CatBoost trained on the log
target have the lowest MAE (€1,271.54 and €1,284.73). All the real models beat the dummy baselines, but the
differences between the leading models are smaller than the variation between folds, and the performance varies
considerably by year. At this stage no final model should be selected.

**The three features tested (`warehouse`, `commercial_zone` and `document_series`) have no measurable impact on the regression metrics.** The largest change in mean RMSE was about €22 and in mean MAE about €12 for the valid models, against fold-to-fold RMSE standard deviations of €218 to €760. They are therefore explicitly removed from the regression feature set, reducing the number of features by seven or eight. This decision is consistent with the classification results, where these variables are discarded in most folds through the feature selection process, although they are not explicitly removed from the classification configuration.

CatBoost and LightGBM were added. CatBoost is competitive, especially on the log target, but neither model improves on
the leading ones. Both were outside the lectures, so they must be explainable if they are reported.

Two issues affect the interpretation of the results: Ridge and Lasso on the log target are not valid estimates (Lasso
ignores the features and Ridge explodes after the back-transformation), and `purchase_year` is still being created even
though the test period is outside the training range. The next priority is a second baseline that fixes these points
(Step 5), followed by the leakage audit, error analysis, feature selection for regression and tuning.

The EDA has established that the target is strongly right-skewed, with a mean (€1,921.53) well above its median
(€985.74), and a long tail of high-spending customers. Historical spending, purchase frequency and recency show
potentially useful relationships with future spending, while overlapping spending windows are strongly correlated.
High-spending observations should not be removed without evidence that they are erroneous.

**Current leading candidates for further investigation:** Lasso (euros), Ridge (euros), Random Forest (euros and log),
HistGradientBoosting (log) and CatBoost (log).
