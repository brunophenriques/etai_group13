# Repository map and implementation status

Start with the [technical defense study guide](DEFENSE_GUIDE.md). Classification is
essentially complete; the entire ETAI project is not. Regression has shared
preprocessing, estimators, and evaluation infrastructure, but no final regression
recommendation or delivery product is asserted here. Local classification batch
prediction exists; a production application and complete explainability component
are not implemented in the inspected source tree.

## Shared infrastructure and workflow ownership

| Module in `src/` | Responsibility / first symbol to inspect |
| --- | --- |
| `data_loader.py` | Root-relative YAML/data loading; `load_development_data` excludes holdout years before preparation. |
| `preprocessing.py` | Domain corrections, historical recovery, dates, predictor exclusion; `prepare_rows` learns no statistics. |
| `imputation.py` | `ImputationPreprocessor`, serializable `TaskPipeline`, and preserved imputation comparison. |
| `fold_preprocessing.py` | All configured engineering formulas plus `NumericFeaturePreprocessor` and `prepare_numeric_fold`; learned replacement medians stay beside formulas. |
| `feature_transformer.py` | One-hot/rare/frequency encoding, scaling, and feature-schema checks. |
| `feature_selection.py` | Four classification selectors, RFECV inner preparation, and rejection-based consensus. |
| `outliers.py` | Optional learned anomaly feature and preserved comparison; currently disabled. |
| `pipeline_preprocessing.py` | `FittedTaskFeatures`: shared fitted lifecycle and task-specific row policies. |
| `validation.py` | `temporal_split`, `temporal_cv`, and tuning's `make_inner_folds`; distinct boundary policies. |
| `models.py` | Both task registries, estimator construction, oblique ensemble, and regression target wrappers. |
| `evaluate_models.py` | Development temporal evaluation for classification and conditional regression; metrics and artifact writing. |
| `tune_models.py` | Classification search, regularization/finalist profiles, threshold selection, `TuningCache`, and source fingerprints. |
| `classification_delivery.py` | Legacy/finalist refit and persisted-model prediction/submission CLI. |

The structural consolidation removed three source files without removing their
definitions: `feature_engineering.py` moved into `fold_preprocessing.py`,
`tuning_validation.py` into `validation.py`, and `tuning_cache.py` into
`tune_models.py`. Repository imports were updated; there are no forwarding files.
External scripts importing those former module paths need the same import updates.
The project now has **24 source Python files and 50 Python files overall**
(25 in `tests/`, one in `results/`). Custom fitted-model classes retain their paths.

## Experiments and diagnostics (existing CLI locations retained)

| Module | Investigation |
| --- | --- |
| `run_feature_selection.py` | Selector decisions and stability across folds. |
| `evaluate_feature_selection.py` | Consensus thresholds and model comparisons. |
| `diagnose_rfecv.py` | Historical sklearn RFECV diagnostic; not the current independently preprocessed inner-fold selector. |
| `analyze_feature_importance.py` | Historical permutation/native importance and stability. |
| `diagnose_temporal_folds.py` | Fold composition, drift, and embargo checks. |
| `diagnose_classification_threshold.py` | Threshold sweeps and calibration diagnostics. |
| `analyze_monthly_drift.py` | Monthly analysis of saved validation predictions. |
| `compare_temporal_windows.py` | Expanding versus sliding windows. |
| `compare_rolling_calendar.py` | Original/average/calendar/combined feature comparisons; resume support. |
| `audit_models.py` | Saved-score and feature-count inspection; expects its historical result path. |

These are preserved academic experiments, not interchangeable implementations of
the final pipeline. Some use the full-data loader or taskless encoding. Read their
specific assumptions before rerunning; moving to the shared lifecycle could change
their historical methodology. `imputation.py` and `outliers.py` also contain explicit
experiment runners beside their reusable classes.

## Data flow and repository conventions

Run module commands from the repository root. Loading paths are resolved relative
to that root; some experiment output/cache paths still depend on the working directory.

1. Read `config.yaml`; load development transactions without competition test data.
2. `prepare_rows` converts dates and optionally drops undated training rows.
3. Split chronologically; require training purchase date + 90 days < validation start.
4. Fit `FittedTaskFeatures` on each training portion: imputation, engineering,
   encoding/scaling, optional anomaly scoring, and classification selection.
5. Transform validation without learning from it; fit/evaluate the estimator.
6. Classification delivery separately refits an eligible population, saves a complete
   pipeline, and predicts using the stored preprocessing and threshold.

`Project_data/` holds configured raw CSVs; `notebooks/` preserves exploration;
`results/` preserves artifacts; `tests/` mixes automated contracts and legacy manual
checks. [EDA findings](eda_findings.md), [imputation](imputation.md),
[feature selection](feature_engineering_selection.md),
[temporal diagnostics](temporal_validation.md), [classification](classification.md),
and [verification instructions](../tests/README.md) provide the supporting evidence.
