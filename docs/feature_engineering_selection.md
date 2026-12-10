

## Feature Engineering & Feature Selection

### Feature Engineering

Seven engineered features were integrated into the temporal preprocessing pipeline:

- `recency_ratio`
- `purchases_per_year`
- `value_vs_usual`
- `recent_count_share`
- `discount_pct`
- `value_per_line`
- `value_cv`

Feature Engineering is controlled through `preprocessing.feature_engineering` in `config.yaml`.

Engineered features are computed separately within each temporal fold. Missing values introduced by feature calculations are replaced using statistics fitted on the training fold only.

### Feature Selection

Four complementary feature-selection methods were evaluated:

| Method | Category | Purpose |
|---|---|---|
| mRMR | Filter | Maximize target relevance while minimizing redundancy |
| RFECV | Wrapper | Select features through recursive elimination and temporal cross-validation |
| Boruta | All-relevant | Identify relevant features by comparison with randomized shadow features |
| Logistic Regression L1 | Embedded | Identify features retained by L1 regularization |

RFECV uses chronological inner validation splits with a 90-day target-availability embargo. Preprocessing is fitted separately within the inner training splits.

A conservative RFECV selection rule was also introduced: among feature counts whose mean validation F1 is within a configured tolerance of the highest score, the larger feature set is preferred.

### Consensus-Based Selection

Instead of relying on a single algorithm, the pipeline combines their decisions through a rejection-voting mechanism.

Each method classifies an encoded feature as selected or rejected. Boruta may additionally return a tentative decision, which is not counted as a rejection.

Three consensus strategies were evaluated:

- **4/4:** Remove features rejected by all four methods.
- **3/4:** Remove features rejected by at least three methods.
- **2/4:** Remove features rejected by at least two methods.

Selection is performed independently using the training portion of each temporal fold. The resulting feature subset is applied to both training and validation data without refitting selectors on validation data.

The selected strategy can be activated or disabled through `preprocessing.feature_selection.enabled` in `config.yaml`. The applied rejection threshold is configured through `preprocessing.feature_selection.consensus.apply_threshold`.

### Experimental Results

#### Classification

Classification experiments used expanding-window temporal cross-validation over 2020–2023, with a 90-day target-availability embargo.

The following results were obtained for Random Forest before hyperparameter tuning:

| Strategy | Mean F1 | Mean PR-AUC | Mean Features |
|---|---:|---:|---:|
| Baseline (no selection) | 0.73489 | 0.83567 | 96.5 |
| Consensus 4/4 | 0.73434 | 0.83631 | 84.5 |
| Consensus 3/4 | 0.73494 | 0.83632 | 51.5 |
| Consensus 2/4 | **0.73811** | 0.83533 | **32.0** |

Consensus 2/4 reduced the average encoded feature space by approximately **66.8%**, while maintaining comparable predictive performance.

The F1 improvement over baseline was small (+0.00322), and the PR-AUC decreased slightly. Therefore, the results support dimensionality reduction rather than a definitive improvement in generalization.

Across the five evaluated models, Consensus 2/4 achieved the highest mean F1 for Random Forest, CatBoost, XGBoost and LightGBM. Logistic Regression performed best with Consensus 3/4.

##### Regression

Regression uses the same four selectors and the same consensus voting, with the regression version of each method: `mrmr_regression`, a Random Forest regressor for Boruta and for RFECV (scored with R² instead of F1), and Lasso (`regression_alpha: 0.01`) instead of L1 logistic regression. Selection is fitted within each fold on returning customers with known spend, using log(1 + spend) as target.

Results for LassoCV (euros), the best model by mean RMSE:

| Strategy | Mean RMSE (€) | Mean MAE (€) | Mean R² | Mean Features |
|---|---:|---:|---:|---:|
| Baseline (no selection) | 2,064.5 | 1,323.2 | 0.369 | 82.3 |
| Consensus 4/4 | 2,063.4 | 1,324.0 | 0.369 | 73.3 |
| Consensus 3/4 | 2,040.6 | 1,306.1 | 0.389 | 49.3 |
| Consensus 2/4 | **2,040.7** | **1,301.0** | **0.393** | **27.3** |

Consensus 2/4 reduced the regression feature space by about 67%. It gave the lowest RMSE for most models (Ridge, Lasso, CatBoost, XGBoost and CatBoost on the log target); for LassoCV it tied with 3/4 on RMSE but had the best MAE and R². Random Forest and LightGBM performed best with Consensus 3/4. As in classification, the gains are small compared with fold-to-fold variation, so the main benefit is a much smaller feature set with equal or slightly better performance. The same threshold (`apply_threshold: 2`) is used for both tasks.

### Configuration and Execution

The `config.yaml` file is the single source of configuration for Feature Engineering, Feature Selection, enabled methods, algorithm parameters and consensus thresholds.

Run the configured classification pipeline:

```bash
python -m src.evaluate_models --task classification
```

Run the configured regression pipeline:

```bash
python -m src.evaluate_models --task regression
```

Save the regression selection votes per fold:

```bash
python -m src.run_feature_selection --task regression
```

The regression consensus strategies were compared by changing `apply_threshold` in `config.yaml` and running the regression pipeline for each value.

Run the dedicated consensus comparison:

```bash
python -m src.evaluate_feature_selection
```

Run Feature Selection unit tests:

```bash
python -m pytest tests/test_feature_selection.py -v
```

All eight Feature Selection unit tests passed during the initial integration.

### Methodological Considerations

- Feature Selection is fitted exclusively on training data within each outer temporal fold.
- RFECV uses temporal inner splits, with preprocessing fitted independently within each inner training set.
- Feature selection operates on transformed columns, including individual one-hot-encoded categories.
- Consensus outcomes depend on the configured selection methods and their hyperparameters.
- The four methods optimize different notions of relevance; agreement does not establish causal or universal feature importance.
- The comparison of consensus strategies was exploratory. Choosing the best-performing strategy using the same cross-validation folds introduces model-selection bias.
- Computational costs of the selection methods are not included in the model-training performance metrics.
- The 2024 holdout remains reserved for final evaluation after model selection and hyperparameter tuning.

**Current status:** Consensus 2/4 is integrated as the leading Feature Selection candidate for both classification and regression. It is not yet a finalized or independently validated model configuration.