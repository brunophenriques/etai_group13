

The selection methods include [mRMR](../README.md#ref-peng), [Boruta](../README.md#ref-kursa), and recursive elimination related to [Guyon et al. (2002)](../README.md#ref-guyon); the project uses task-specific estimators and temporal splits.


## Contents

- [Feature Engineering & Feature Selection](#feature-engineering-feature-selection)

## Feature Engineering & Feature Selection

For the current end-to-end implementation and project status, see the
[defense study guide](DEFENSE_GUIDE.md). The historical comparisons below retain
their original results and limitations. Engineering formulas now live with fitted
numeric preparation in [`fold_preprocessing.py`](../src/fold_preprocessing.py).
Seven features are enabled by default; six further average/calendar candidates
are implemented and offered by the thirteen-feature finalist profile.


## Related Source Files

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [fold_preprocessing.py](../src/fold_preprocessing.py) | Engineer features and fit numeric preparation | `add_engineered_features`, `NumericFeaturePreprocessor` |
| [feature_selection.py](../src/feature_selection.py) | Run selectors and apply consensus | `run_feature_selection`, `apply_consensus_selection` |
| [regression_feature_selection.py](../src/regression_feature_selection.py) | Select Regression features and temporal RFECV | `select_rfecv`, `run_feature_selection` |
| [evaluate_feature_selection.py](../experiments/evaluate_feature_selection.py) | Compare feature-selection strategies | `main` |
| [test_feature_selection.py](../tests/test_feature_selection.py) | Check feature-selection contracts | `test_consensus_threshold_two`, `test_temporal_inner_splits_respect_embargo` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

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

Each method classifies an encoded feature as selected or rejected. Boruta can also return a tentative decision; this does not count as a rejection.

Three consensus strategies were evaluated:

- **4/4:** Remove features rejected by all four methods.
- **3/4:** Remove features rejected by at least three methods.
- **2/4:** Remove features rejected by at least two methods.

Selection is performed independently using the training portion of each temporal fold. The resulting feature subset is applied to both training and validation data without refitting selectors on validation data.

The selected strategy can be activated or disabled through `preprocessing.feature_selection.enabled` in `config.yaml`. The applied rejection threshold is configured through `preprocessing.feature_selection.consensus.apply_threshold`.

### Experimental Results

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

### Configuration and Execution

The `config.yaml` file is the single source of configuration for Feature Engineering, Feature Selection, enabled methods, algorithm parameters and consensus thresholds.

Run the configured classification pipeline:

```bash
python -m src.evaluate_models --task classification
```

Run the dedicated consensus comparison:

```bash
python -m experiments.evaluate_feature_selection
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
- At the time of this experiment, 2024 was reserved for later evaluation. It has since been examined and is not an untouched independent test.

**Historical decision:** Consensus 2/4 was the leading candidate at this experiment stage. Later modelling and its limitations are described in the [Classification report](classification.md) and [Regression report](regression.md).

[Follow the selector and consensus code](DEFENSE_GUIDE.md#9-run-feature-selectors).
