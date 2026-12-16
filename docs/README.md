# Repository map and implementation status

Start with the [official requirements audit](REQUIREMENTS_AUDIT.md), [Classification report](classification.md), [Regression report](regression.md), [scientific evidence index](SCIENTIFIC_EVIDENCE.md) and [defense guide](DEFENSE_GUIDE.md). Local Classification, conditional Regression, combined inference and local/global SHAP are implemented. The compact aggregate Regression evidence is now repository-relative; full historical originals remain external. Final delivery remains blocked on privacy/provisioning, packaging, Kaggle/GitHub confirmation and clean external-clone checks. The module map below includes historical file counts and migrations; use the current code tree for exact counts.

Follow the [demonstration guide](DEMONSTRATION_GUIDE.md), [submission checklist](SUBMISSION_CHECKLIST.md) and [webapp setup](../webapp/README.md). Prior Windows and headless browser evidence does not establish macOS acceptance or public deployment.

## Related Source Files

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [data_loader.py](../src/data_loader.py) | Load configuration and development data | `load_config`, `load_development_data` |
| [pipeline_preprocessing.py](../src/pipeline_preprocessing.py) | Fit and reuse task-specific features | `FittedTaskFeatures` |
| [models.py](../src/models.py) | Construct configured estimators | `build_models`, `build_regression_models` |
| [evaluate_models.py](../src/evaluate_models.py) | Evaluate and record model comparisons | `evaluate_predictions`, `evaluate_regression_predictions` |
| [tune_models.py](../src/tune_models.py) | Tune classifiers and decision thresholds | `search_parameters`, `optimize_threshold` |
| [tune_regression.py](../src/tune_regression.py) | Run corrected temporal Regression tuning | `prepare_inner_folds`, `nested_evaluation` |
| [main.py](../webapp/backend/main.py) | Expose prediction and explanation endpoints | `create_app`, `predict_combined` |
| [config.yaml](../config.yaml) | Classification and shared pipeline settings | Configuration |

## Repository boundaries

- **`src/` (14 Python files):** reusable operational preparation, validation,
  modeling, evaluation/tuning engines, and classification delivery. These names
  and serialized class locations remain stable.
- **`experiments/` (10 Python files):** standalone research comparisons and
  diagnostics. They call `src.*`; no core module imports these runners.
- **`tests/`:** automated verification and retained legacy
  assertion/manual checks. The four `check_*.py` print-oriented diagnostics remain
  legacy exceptions; moving them and changing their aggregate runner is outside
  this ten-file migration. No research runner was moved into tests.

`evaluate_models.py` and `tune_models.py` remain in `src/` because they are reusable
engines and operational CLI entry points. `imputation.py` and `outliers.py` retain
embedded historical comparison runners beside operational classes; this migration
moves standalone scripts only, without splitting those modules or rewriting studies.

## Numbered navigation: responsibilities, not execution order

**Stage IDs are conceptual responsibilities, not import order, CLI steps, or
instructions to execute every file once.** The active controller determines which
functions run, in what order, and how often. Numbers in this map match source module
headers; they do not rename modules or change imports. `00` is an overview, `O1`
is an orchestrator, and `E` identifies an experiment rather than a production step.

| ID | Module in `src/` | Responsibility and entry points | Reuse / execution caveat |
| --- | --- | --- | --- |
| **00** | `__init__.py` | Package/navigation overview; root `config.yaml` remains the configuration source. | Not a pipeline command. |
| **01** | `data_loader.py` | `load_config`, `load_development_data`, `load_data`. | Full loader opens test/customer files; ordinary development uses the restricted loader. Delivery also reads CSVs directly. |
| **02** | `preprocessing.py` | `prepare_rows`, domain cleaning/recovery, dates, predictor exclusion. | Initial dates are prepared before splitting; domain helpers recur in 04 and predictor framing in 06. |
| **03** | `validation.py` | `temporal_split`, `temporal_cv`, `make_inner_folds`. | Repeated for outer/tuning-inner fits; inclusive outer versus half-open tuning-inner windows. RFECV has a distinct splitter in 08. |
| **04** | `imputation.py` | `ImputationPreprocessor`, donor masks, preserved comparison. | Also owns `TaskPipeline`, which orchestrates 04-09 and is used by 12; this file is not limited to one execution position. |
| **05** | `fold_preprocessing.py` | Engineering formulas, `NumericFeaturePreprocessor`, `prepare_numeric_fold`. | Imputation plus engineering/replacement state is refitted per training portion, including RFECV inner fits. |
| **06** | `feature_transformer.py` | One-hot/rare/frequency encoding, scaling, and schema checks. | Fits training-only maps/statistics; transform reuses them. |
| **07** | `outliers.py` | Optional `AnomalyScore`, builders, and preserved comparison. | Currently disabled; enabled scoring follows 06 and precedes 08. No rows are removed. |
| **08** | `feature_selection.py` | Four classification selectors and rejection-based consensus. | RFECV internally splits again and rebuilds 04-07. Inference applies saved names, not fresh selectors. |
| **O1: 04-08** | `pipeline_preprocessing.py` | `FittedTaskFeatures` owns the shared fitted lifecycle and task masks. | An orchestrator, not a thirteenth sequential step. Regression uses task-specific consensus and temporal RFECV; Classification uses its own path. |
| **09** | `models.py` | Both registries, estimator construction, oblique ensemble, and regression target wrappers. | The factory can run before loading; fitting/prediction is invoked later by workflow callers. |
| **10** | `evaluate_models.py` | Comparison controllers, metrics, and report writing. | Invokes earlier stages for each fold; also performs scoring after fitting. |
| **11** | `tune_models.py` | Nested classification search, profile/threshold policies, `TuningCache`, and fingerprints. | Repeats 03-10; expensive fold matrices can be cached across candidate parameters. |
| **12** | `classification_delivery.py` | Profile selection, final refit, persistence, and submission generation. | Separate train/predict branches; a refit does not automatically rerun CV. Local batch delivery is not a production service. |

The structural consolidation removed three source files without removing their
definitions: `feature_engineering.py` moved into `fold_preprocessing.py`,
`tuning_validation.py` into `validation.py`, and `tuning_cache.py` into
`tune_models.py`. Repository imports were updated; there are no forwarding files.
External scripts importing those former module paths need the same import updates.
After the ten-file migration there are **14 core + 10 experimental + 25 test +
one results-utility Python files = 50 overall**. Custom fitted-model classes retain
their paths. No forwarding files or duplicate implementations were introduced.

## Experiments and diagnostics (new command namespace)

Experimental IDs group investigations by their primary responsibility, not their
chronological execution. They may invoke several other stages. Embedded imputation
and anomaly comparisons remain documented under 04 and 07 respectively.

| ID | Module in `experiments/` | Investigation |
| --- | --- | --- |
| **E03.1** | [diagnose_temporal_folds.py](../experiments/diagnose_temporal_folds.py) | Fold composition, drift, and embargo checks. |
| **E03.2** | [compare_temporal_windows.py](../experiments/compare_temporal_windows.py) | Expanding versus sliding windows. |
| **E05.1** | [compare_rolling_calendar.py](../experiments/compare_rolling_calendar.py) | Original/average/calendar/combined candidates; resume support. |
| **E08.1** | [run_feature_selection.py](../experiments/run_feature_selection.py) | Selector decisions and stability across folds. |
| **E08.2** | [evaluate_feature_selection.py](../experiments/evaluate_feature_selection.py) | Consensus thresholds and model comparisons. |
| **E08.3** | [diagnose_rfecv.py](../experiments/diagnose_rfecv.py) | Historical outer-prepared sklearn RFECV diagnostic; not current inner-refitted selection. |
| **E10.1** | [analyze_feature_importance.py](../experiments/analyze_feature_importance.py) | Historical permutation/native importance and stability. |
| **E10.2** | [diagnose_classification_threshold.py](../experiments/diagnose_classification_threshold.py) | Threshold sweeps and calibration diagnostics. |
| **E10.3** | [analyze_monthly_drift.py](../experiments/analyze_monthly_drift.py) | Monthly analysis of saved validation predictions. |
| **E10.4** | [audit_models.py](../experiments/audit_models.py) | Explicit saved-score inspection; optional current-config feature counts. |

Run from the repository root using Python's module mode:

```bash
python -m experiments.diagnose_temporal_folds
python -m experiments.compare_temporal_windows
python -m experiments.compare_rolling_calendar
python -m experiments.run_feature_selection
python -m experiments.evaluate_feature_selection
python -m experiments.diagnose_rfecv
python -m experiments.analyze_feature_importance
python -m experiments.diagnose_classification_threshold
python -m experiments.analyze_monthly_drift
python -m experiments.audit_models --results results/2026-11-28_13-00-22-945575/classification_cv.csv --scores-only
```

All ten basenames, E identifiers, and historical result schemas are preserved.
The audit now requires an explicit results path; its Python entry point accepts
`run_audit(results_path, scores_only=False)` with `scores_only` passed by keyword.
The runners' former `python -m src.<runner>` commands/import paths no longer
exist; update external callers to `experiments.<runner>`. Operational `src.*`
commands are unchanged. `experiments/` is a namespace package (no initializer or
forwarding files); module execution from the root puts both packages on the import
path. Direct `python experiments/file.py` is not the supported invocation.

The directory remains one level below the root, so monthly diagnostics' existing
`__file__.parents[1]` calculations still resolve correctly. Run with the saved
experiment's prerequisites: monthly analysis needs a prediction CSV. The audit
requires one CSV with unique `fold`/`model` pairs and finite `pr_auc`, `roc_auc`,
and `f1` scores in [0, 1]; it does not select, merge, or average experiments.
Use a variant-specific CSV instead of a combined multi-variant table. With
`--scores-only`, no configuration/raw data is loaded. Without it, the unchanged
feature-inspection calculations use the current configuration and full-data loader;
they do not reconstruct the selected historical run. Imports alone do not prove a
full experiment ran. Output artifacts still use `paths.results`, never a new
experiment-directory output convention.

These are preserved academic experiments, not interchangeable implementations of
the final pipeline. Some use the full-data loader or taskless encoding. Read their
specific assumptions before rerunning; moving to the shared lifecycle could change
their historical methodology. `imputation.py` and `outliers.py` also contain explicit
experiment runners beside their reusable classes.

## Actual execution paths

Run module commands from the repository root. Loading paths are resolved relative
to that root; some experiment output/cache paths still depend on the working directory.

### Comparison: controller 10

`run_evaluation` loads/accepts configuration and builds the **09** estimators before
loading development transactions (**01**). It prepares dates (**02**), generates
outer folds (**03**), and for each fold invokes **O1**:

```text
04 imputation -> 05 engineering -> task eligibility -> 06 encoding/scaling
  -> 07 optional training score -> 08 classification selection
  -> 09 estimator fit/predict -> 10 metrics and reporting
```

This is the fit-time path. Imputation and engineered medians use the supplied
training portion; regression encoding/model fitting use known-spend returners.
Regression skips 08's classification selectors. Validation transforms with fitted
state and uses the eligible evaluation population; it does not fit preprocessing.

### Nested search: controller 11

After configuration/model validation and data preparation, tuning creates outer
and inner folds (**03**). Each inner training set fits **04-08**, a candidate model
fits in **09**, and **10** scores the inner predictions. Search chooses parameters
and, in ordinary enabled tuning, thresholds. Outer training then fits the complete
chosen procedure, followed by outer scoring. Cached matrices replace repeated
preparation for identical split/settings, not the training/validation boundary.

RFECV inside **08** has its own cutoff-based splits and repeats **04-07** plus
RFE fitting/scoring. It does not recursively invoke consensus selection. Its splits
are different from tuning's fixed-day windows in `make_inner_folds`.

### Final refit: controller 12, train branch

The CLI reads configuration (**01**), applies the selected profile, reads the full
training CSV directly, and calls `prepare_rows` (**02**). It filters to labels
available strictly before the prediction start. `TaskPipeline` then fits **04-09**
and saves the complete state. This is eligibility filtering and refitting, not a
new temporal-CV evaluation. Former holdout rows may be eligible after selection.

### Batch prediction: controller 12, predict branch

The CLI loads the persisted pipeline, reads test/sample CSVs directly, validates
and orders IDs, applies frozen **04-08** state, and calls the **09** fitted estimator.
It then thresholds the returned probabilities using the saved configuration and
writes the ordered CSV. **08** here means applying stored selected names, not
running selectors. Neither labels nor any fitting are required.

Stage IDs describe responsibilities even when a controller reads data directly or
a lower-stage helper is called again. Python import order is a separate mechanism.

`Project_data/` holds configured raw CSVs; `notebooks/` preserves exploration;
`results/` preserves artifacts; `tests/` mixes automated contracts and legacy manual
checks. [EDA findings](eda_findings.md), [imputation](imputation.md),
[feature selection](feature_engineering_selection.md),
[temporal diagnostics](temporal_validation.md), [classification](classification.md),
and [verification instructions](../tests/README.md) provide the supporting evidence.

The [historical detailed defense guide](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/docs/DEFENSE_GUIDE.md) remains available at the previous Git revision. For the current code walkthrough, use the [defense guide](DEFENSE_GUIDE.md).
