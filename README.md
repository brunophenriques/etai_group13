# etai_group13

Academic machine learning project with leakage-safe preprocessing and temporal
cross-validation. Configuration lives in [`config.yaml`](config.yaml).

Imputation for classification and conditional regression is selected and integrated.
See [integration and reproduction](docs/imputation.md), the executed
[decision notebook](notebooks/missing_values_analysis.ipynb), and the
[experiment report](results/imputation_selection/imputation_summary.txt).

## Project layout

For the complete current implementation, evidence, limitations, and professor
questions, study [the defense guide](docs/DEFENSE_GUIDE.md). Classification is
complete as recorded in [PR #12](https://github.com/brunophenriques/etai_group13/pull/12);
regression and the wider deployment/explainability work are
not presented as finished. See the [module map](docs/README.md) for shared code
versus experimental scripts.

For current delivery gates, see [submission readiness](docs/SUBMISSION_CHECKLIST.md),
the [technical demonstration](docs/DEMONSTRATION_GUIDE.md), and the
[Regression handoff requirements](docs/REGRESSION_HANDOFF.md). Classification API,
SHAP and CLI have provisioned Windows clean-checkout evidence; Regression,
actual browser/macOS acceptance, distribution permission and final packaging are
not complete. `python -B -m webapp.submission_check` is a read-only candidate
inventory, never permission to copy artifacts, create a ZIP or publish models.

- `src/`: operational/shared ML pipeline, evaluation/tuning engines, and classification delivery.
- `experiments/`: standalone research comparisons and diagnostic entry points.
- `tests/`: automated verification plus retained legacy assertion/manual-check scripts.
- `docs/`: [project structure and preprocessing workflow](docs/README.md).
- `results/`: configured destination for evaluation artifacts.
- `notebooks/`: exploratory data analysis.
- `Project_data/`: raw CSV datasets referenced by the configuration.

There are 14 core Python files in `src/` and 10 study scripts in `experiments/`
(50 Python files overall). Engineering formulas and fitted
numeric preparation live together in `src/fold_preprocessing.py`; inner and outer
temporal validation in `src/validation.py`; tuning and its matrix cache in
`src/tune_models.py`. Operational CLI module locations are unchanged. Standalone
research commands now use `python -m experiments.<module>` from the repository
root; for example, `python -m experiments.compare_temporal_windows`. No old-path
forwarding modules are provided.

Source headers use conceptual stage IDs **00-12**, shared orchestrator **O1**, and
experimental IDs such as **E08.1**. These are navigation labels, not import order
or instructions to run files sequentially. The [numbered map and actual execution
paths](docs/README.md#numbered-navigation-responsibilities-not-execution-order)
show repeated calls and the separate comparison, tuning, refit, and prediction paths.

Run development verification with the explicit pytest and module commands in
[tests/README.md](tests/README.md). The pytest command executes the new integration
and cache tests. The legacy `python -m tests` command includes holdout checks and
does not execute pytest functions; do not use it for development verification.

## Virtual Environment Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the environment

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Deactivate the environment

```bash
deactivate
```

**Note:** The `.venv/` directory should be included in `.gitignore` and should not be committed to Git.

## Feature Engineering & Feature Selection

The pipeline integrates seven engineered features and four feature-selection methods (mRMR, RFECV, Boruta, and Logistic Regression L1) using a configurable consensus-based approach.

Consensus 2/4 was selected as the leading candidate, reducing the average number of encoded features by 66.8% while maintaining comparable predictive performance.

Feature Engineering and Feature Selection are performed within temporal training folds to prevent validation-data leakage.

For implementation details, experimental results, configuration, and methodological limitations, see [Feature Engineering & Feature Selection](docs/feature_engineering_selection.md).

## Classification delivery

With the virtual environment active, run these commands from the project root on Windows or macOS.

```bash
python -m src.classification_delivery train --profile finalists --model catboost
python -m src.classification_delivery predict --profile finalists --model catboost
```

CatBoost is our Kaggle recommendation among the five finalists. Use the same commands with
`--model logistic_regression` for the company recommendation. This profile also supports
`hist_gradient_boosting`, `random_forest` and `oblique_random_forest`.

Training fits the model and preprocessing on labeled purchases whose 90-day outcome windows ended
before 24 May 2025. It saves the fitted pipeline to `models/classification_finalists_<model>.joblib`.
Prediction loads that pipeline and its saved threshold and writes
`results/kaggle_submission_finalists_<model>.csv` in the sample submission order.

The `legacy` profile reproduces the earlier submissions. See the [classification summary](docs/classification.md)
for the results, configurations and earlier commands.

## Classification CLI output safety

Training fits a new pipeline; prediction loads an existing trusted pipeline and
never fits. Omitted path arguments retain the configured project-root defaults.
For the finalists Logistic Regression these are
`models/classification_finalists_logistic_regression.joblib` and
`results/kaggle_submission_finalists_logistic_regression.csv`. Existing destinations
(including the committed submissions) now cause refusal; use a new `--output`.
The CSV remains `ID,repeat_purchase_90d` in sample-submission order, with the
saved decision threshold (0.425 for the accepted Logistic Regression).

Arguments:

- `train [--profile legacy|finalists] [--model NAME] [--output PATH]`
- `predict [--profile legacy|finalists] [--model NAME] [--artifact PATH] [--output PATH]`

The existing default profile is `legacy`; `finalists` still requires `--model`.
`--artifact` is valid only for prediction. Explicit relative paths use the current
working directory; absolute paths are accepted. Paths containing spaces must be
quoted. Selecting another output does not change model parameters or the saved
training configuration. Only load trusted joblib files after verifying their hash.

Windows PowerShell examples from the repository root:

```powershell
# New fitted artifact only: requires a deliberate training decision and absent destination.
.\webapp\.venv\Scripts\python.exe -B -m src.classification_delivery train --profile finalists --model logistic_regression --output models/classification_finalists_logistic_regression_review.joblib
# Saved accepted model, new CSV; no retraining.
.\webapp\.venv\Scripts\python.exe -B -m src.classification_delivery predict --profile finalists --model logistic_regression --artifact models/classification_finalists_logistic_regression.joblib --output results/classification_logistic_regression_review.csv
```

macOS/Linux equivalents (platform installation/inference acceptance remains separate):

```bash
webapp/.venv/bin/python -B -m src.classification_delivery train --profile finalists --model logistic_regression --output models/classification_finalists_logistic_regression_review.joblib
webapp/.venv/bin/python -B -m src.classification_delivery predict --profile finalists --model logistic_regression --artifact models/classification_finalists_logistic_regression.joblib --output results/classification_logistic_regression_review.csv
```

These examples do not authorize regeneration of accepted artifacts. Choose a new
name if an example destination already exists; do not delete accepted files to
make commands succeed. Repeating a completed command refuses its output.

Publication writes a complete same-directory temporary file, closes it, then
creates an exclusive hard link at the destination. A concurrent destination is
never replaced. Ordinary failures remove temporary files. Filesystems without
hard-link support/permission fail clearly with no overwrite fallback; use a
supported local filesystem. Abrupt termination may leave a temporary file.
Atomic visibility does not promise durability after power loss.

Regression delivery and combined terminal outputs remain pending; this CLI is
Classification-only and is not replaced by the web interface.

## Temporal Validation

The project uses expanding-window temporal cross-validation (2020–2023) with a 90-day target-availability embargo.

Temporal diagnostics identified changes in customer repurchase behavior and probability calibration during 2022. A three-year sliding-window alternative was evaluated but did not improve overall predictive performance.

See [Temporal Validation Diagnostics](docs/temporal_validation.md) for the analysis and experimental comparison.

Classification evidence is indexed in [the results inventory](results/README.md).
Committed submission CSVs are available, but fitted `.joblib` files are ignored
by Git and are absent from a source-only clone. Trusted artifacts can exist in a
provisioned local checkout. Do not retrain automatically or overwrite existing
models/submissions: delivery now refuses existing destinations before work and at
exclusive publication. There is no force-overwrite option.

For the Classification web application, use the reviewed
[`webapp/artifact_manifest.json`](webapp/artifact_manifest.json) and run
`python -B -m webapp.preflight` **before loading any provisioned joblib**. The
preflight verifies hashes/metadata without deserializing models, repairing files
or downloading artifacts. See [webapp setup](webapp/README.md#phase-7a-preflight-and-provisioned-setup)
for Python 3.14.5, Windows/macOS instructions and the narrow training-CSV checkout
rule preserving the accepted SHAP reference. Artifact distribution remains a
separate approval; historical reproduction checks do not imply binaries ship
with a clone. Regression delivery/combined terminal commands remain incomplete,
so complete submission compliance is not claimed.
