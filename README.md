# etai_group13

Academic machine learning project with leakage-safe preprocessing and temporal
cross-validation. Configuration lives in [`config.yaml`](config.yaml).

Imputation for classification and conditional regression is selected and integrated.
See [integration and reproduction](docs/imputation.md), the executed
[decision notebook](notebooks/missing_values_analysis.ipynb), and the
[experiment report](results/imputation_selection/imputation_summary.txt).

## Local commands for the integrated workflow

The four ignored runtime files must be provisioned through a trusted, authorized channel: `models/classification_finalists_logistic_regression.joblib`, `models/regression_candidate.joblib`, `webapp/artifacts/classification_explanations.json` and `webapp/artifacts/regression_explanations.json`. The separate CatBoost model is `models/classification_finalists_catboost.joblib`. Verify their identities using the manifests and `python -B -m webapp.submission_check --json` after installation; a clean clone does not contain these files. The approved local regression CSV is also excluded pending distribution permission. Windows was checked locally; macOS setup remains unverified.

Provision the four private app artifacts, the finalist CatBoost artifact for Kaggle batch prediction, and the matching train CSV from trusted sources. The current identities are recorded in the [Classification manifest](webapp/artifact_manifest.json), [Regression manifest](webapp/regression_manifest.json), and [submission inventory](webapp/submission_allowlist.json). A source-only clone lacks the private model and SHAP files. Use the exact runtime versions and choose new output destinations. A clean macOS installation has not been tested.

Windows PowerShell, from the repository root:

If Git reports a filename-length error while cloning the historical results, clone to a shorter directory or run `git -c core.longpaths=true clone <repository-url>`.

```powershell
py -3.14 -m venv webapp/.venv
.\webapp\.venv\Scripts\python.exe -m pip install -r webapp/requirements.txt
$py = '.\webapp\.venv\Scripts\python.exe'
& $py -B -m webapp.preflight --json
& $py -B -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` and check `/api/capabilities`, including Regression SHAP readiness. The preflight checks the Regression model but the app checks its SHAP reference on startup. The final commands below require trusted saved models and **new** output paths.

The Kaggle pipeline uses finalist CatBoost (threshold 0.450) and produces a two-column CSV for all 986 IDs. The company pipeline uses finalist Logistic Regression (threshold 0.425) in the app and as the gate for conditional Lasso spending. Submit the CatBoost CSV to Kaggle and use the Logistic-gated returners CSV as the Regression deliverable.

```powershell
$py = '.\webapp\.venv\Scripts\python.exe'
& $py -B -m src.classification_delivery predict --profile finalists --model catboost --output results/NEW_kaggle_catboost.csv
& $py -B -m src.regression_delivery predict --output results/NEW_combined.csv --returners-output results/NEW_regression_returners.csv
```

For a separately authorized new training run only, choose absent paths. These do not replace the approved candidates and can require substantial time:

```powershell
& $py -B -m src.classification_delivery train --profile finalists --model catboost --output models/NEW_catboost.joblib
& $py -B -m src.classification_delivery train --profile finalists --model logistic_regression --output models/NEW_logistic.joblib
& $py -B -m src.train_regression_candidate --fit --alpha 100 --output-dir models/NEW_regression_run
```

macOS equivalents, subject to a separate native dependency/wheel and end-to-end acceptance check:

```bash
python3.14 -m venv webapp/.venv
webapp/.venv/bin/python -m pip install -r webapp/requirements.txt
webapp/.venv/bin/python -B -m webapp.preflight --json
webapp/.venv/bin/python -B -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
# In another terminal, with private artifacts and new output paths:
webapp/.venv/bin/python -B -m src.classification_delivery predict --profile finalists --model catboost --output results/NEW_kaggle_catboost.csv
webapp/.venv/bin/python -B -m src.regression_delivery predict --output results/NEW_combined.csv --returners-output results/NEW_regression_returners.csv
# Explicitly authorized new fits only:
webapp/.venv/bin/python -B -m src.classification_delivery train --profile finalists --model catboost --output models/NEW_catboost.joblib
webapp/.venv/bin/python -B -m src.classification_delivery train --profile finalists --model logistic_regression --output models/NEW_logistic.joblib
webapp/.venv/bin/python -B -m src.train_regression_candidate --fit --alpha 100 --output-dir models/NEW_regression_run
```

The CatBoost prediction command uses the configured finalist artifact by default. To reproduce the CSV with a new CatBoost fit, pass its path via `--artifact` and compare the IDs and decisions against the recorded finalist CatBoost CSV. The historical Regression fit was reproduced under NumPy 2.5.4 and pandas 3.0.6. The pinned app runtime uses NumPy 2.5.5 and pandas 3.1.1. See [Regression](docs/regression.md) and [release blockers](docs/REQUIREMENTS_AUDIT.md).

## Project layout

Start with the [official requirements audit](docs/REQUIREMENTS_AUDIT.md), [Classification results](docs/classification.md), [Regression results](docs/regression.md), [scientific evidence index](docs/SCIENTIFIC_EVIDENCE.md) and [defense guide](docs/DEFENSE_GUIDE.md). The application implements conditional predictions and local/global SHAP for both tasks. A compact aggregate Regression evidence set is portable; model provisioning, distribution authorization, final packaging and clean external-clone checks remain open. The historical `log_clipped` behavior was restored and tested only with focused synthetic cases; see the audit before packaging.

For the proposed academic release, inspect the [content review](docs/RELEASE_CONTENT_REVIEW.md) and [file-by-file manifest](docs/RELEASE_MANIFEST.json). These are review records, not authorization to distribute private artifacts, customer rows or model outputs.

For data rationale see [EDA](docs/eda_findings.md), [imputation](docs/imputation.md), [temporal validation](docs/temporal_validation.md) and [feature engineering/selection](docs/feature_engineering_selection.md). For combined inference, provisioning and platform-specific commands see [webapp setup](webapp/README.md), [demonstration](docs/DEMONSTRATION_GUIDE.md) and [submission checklist](docs/SUBMISSION_CHECKLIST.md). Do not train, generate outputs, overwrite existing artifacts or publish private files merely to navigate this project.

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

Publication writes and closes a complete temporary file in the output directory.
Windows publishes it with an exclusive rename. macOS uses a hard link on a
filesystem that supports it. Both reject a competing destination and clean up
temporary files on ordinary failures. Abrupt termination can leave a temporary
file behind.

The preceding CLI is Classification-only. Conditional Regression training uses `python -B -m src.train_regression_candidate --fit --alpha 100 --output-dir NEW_DIRECTORY`; combined saved-model inference uses `python -B -m webapp.combined_delivery --output NEW_FILE.csv`. These are explicit, potentially expensive or output-producing commands: see [setup](webapp/README.md).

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
preflight verifies artifact and dataset hashes without deserializing models, repairing files
or downloading artifacts. It validates editable operational YAML and the pinned
Classification profile separately; changing training settings does not change a
saved model. See [webapp setup](webapp/README.md#phase-7a-preflight-and-provisioned-setup)
for Python 3.14.5, Windows/macOS instructions and the narrow training-CSV checkout
rule preserving the accepted SHAP reference. Artifact distribution remains a
separate approval; historical reproduction checks do not imply binaries ship
with a clone. Regression and combined terminal commands exist, while evidence, packaging and external-clone requirements remain open.


## Regression terminal delivery

The locally reproduced `results/regression/final_returners_predictions.csv` contain 768 predicted returners in sample order. The file is ignored by Git pending distribution authorization, so it is available only in the provisioned local worktree. Its columns follow the assignment: `ID,repeat_purchase_90d,spend_next_90d`. See the [Regression report](docs/regression.md) for reproduction and artifact details.

The operational profile is under `regression` in [config.yaml](config.yaml). It uses the approved Lasso alpha 100 and Logistic Regression threshold 0.425. The frozen [historical profile](regression_training.yaml) remains available for reproduction. Inspect and update trusted SHA-256 values when intentionally using different input data or artifacts.

From the repository root, use the project environment. On Windows PowerShell:

```powershell
$py = '.\webapp\.venv\Scripts\python.exe'
& $py -B -m src.regression_delivery train --model models/new_regression.joblib --manifest models/new_regression.json
& $py -B -m src.regression_delivery predict --model models/new_regression.joblib --manifest models/new_regression.json --regression-sha256 TRUSTED_SHA256 --output results/new_combined.csv --returners-output results/new_returners.csv
```

On macOS:

```bash
webapp/.venv/bin/python -B -m src.regression_delivery train --model models/new_regression.joblib --manifest models/new_regression.json
webapp/.venv/bin/python -B -m src.regression_delivery predict --model models/new_regression.joblib --manifest models/new_regression.json --regression-sha256 TRUSTED_SHA256 --output results/new_combined.csv --returners-output results/new_returners.csv
```

The train command fits a new model, prints its hash and records the resolved configuration, input fingerprint and dependency versions. Confirm its provenance before using the hash as `TRUSTED_SHA256`. Choose new paths because the commands reject existing files. The predict command takes the threshold from the saved classifier and writes both outputs from the same predictions. The official Regression deliverable contains `ID,repeat_purchase_90d,spend_next_90d` for predicted returners in sample order. The default destination is `results/regression_returners.csv`, set in `regression.delivery.returners_file`. Use `--returners-output` to choose a different destination. To use the provisioned models, omit `--model`, `--manifest` and `--regression-sha256`.

The existing [Classification CLI](src/classification_delivery.py) writes the separate two-column Kaggle file. Alpha-grid selection has an explicit `--profile operational` option; the default historical profile remains frozen. Training and alpha studies are expensive and should be run only when intended.
