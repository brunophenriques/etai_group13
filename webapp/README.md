# Web application: Everything & Then Some More

The explanation views use SHAP; see [Lundberg and Lee (2017)](../README.md#ref-lundberg) and the project-specific explanation contracts below.

The webapp is the business-facing interface for 90-day repeat-purchase and conditional-spending models. For installation, artifact paths, Windows and macOS commands, batch delivery and troubleshooting, start with the [root README](../README.md).

## Contents

- [Start and check capabilities](#start-and-check-capabilities)
- [Application walkthrough](#application-walkthrough)
- [Prediction and explanation contracts](#prediction-and-explanation-contracts)
- [Architecture and data](#architecture-and-data)
- [Testing and limitations](#testing-and-limitations)

## Start and check capabilities

Use the single `webapp/.venv` environment and use the artifacts included at the paths listed in the [root README](../README.md#required-files-and-deliverables). Run `python -B -m webapp.preflight --json` with that environment's Python, then start `uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000`. Open <http://127.0.0.1:8000>.

The <http://127.0.0.1:8000/api/capabilities> endpoint reports Classification, Regression and each local/global explanation independently. Preflight checks model metadata and hashes; it does not validate the Regression SHAP reference. A missing or incompatible reference disables the corresponding explanation, not necessarily prediction. The [artifact manifest](artifact_manifest.json), [Regression manifest](regression_manifest.json) and [submission inventory](submission_allowlist.json) describe identities; they do not authorize distribution.

## Application walkthrough

- **Overview:** inspect activity and the fictional territory display. Territory labels represent coded commercial regions, not geographic locations. Follow links to customer records.
- **Customers:** search, filter and sort customers with observed training history. Open a profile to inspect purchases and the forecast for a simulated reference order. Catalogue data is context; it is not a guarantee of current customer state.
- **Campaigns:** explore rule-based win-back, second-purchase and high-value retention audiences and their supporting history. The suggested segments are not evidence of campaign impact.
- **Purchase Lab:** choose a first purchase or returning customer, enter the current purchase and review any history. A profile can supply a reference order and historical draft. History is based on available recorded purchases and assumptions shown in the interface; correct it when appropriate.
- **Results:** compare predicted return probability with the saved Logistic threshold. Predicted returners receive a conditional Lasso spending estimate in EUR; predicted non-returners receive a not-applicable status. The amount is not multiplied by return probability and is not unconditional expected revenue.
- **Explanations and Model insights:** inspect local drivers beside the forecast and follow the Model insights link for global SHAP summaries. Classification SHAP is in log-odds and Regression SHAP is in EUR on the raw model output; clipping is reported separately. Attributions describe model behaviour relative to a reference cohort, not causation.
- **Comparisons:** use the available controls to simulate supported changes to history, purchase amount or date. Compare the alternative with the original and review the assumptions. This is model sensitivity, not a causal or commercial-feasibility guarantee.

## Prediction and explanation contracts

The standalone `POST /api/predict` serves Classification. `POST /api/predict/combined` serves the same Classification decision together with conditional Regression status and spending where applicable. `POST /api/explain/classification` and `POST /api/explain/regression` provide local explanations; `GET /api/explain/classification/global` and `GET /api/explain/regression/global` provide cohort summaries. The generated API documentation is available at <http://127.0.0.1:8000/docs> when the server is running.

The saved Logistic pipeline uses threshold **0.425**; the Lasso candidate uses alpha **100**. A predicted non-return has null spending, and a missing Regression artifact yields an unavailable state rather than a fabricated amount. The batch writer uses the same saved models and outputs sample-aligned IDs; see [Regression commands](../README.md#regression-commands).

## Architecture and data

[backend/main.py](backend/main.py) exposes the FastAPI routes. [backend/inference.py](backend/inference.py) validates input and loads the trusted Classification pipeline; [backend/regression.py](backend/regression.py) loads Regression, and [backend/combined.py](backend/combined.py) coordinates the gate. [Classification explanations](backend/explanations.py) and [Regression explanations](backend/regression_explanations.py) check their respective model and reference identities. The [frontend](frontend/index.html) is served by the same application.

Customer profiles and activity use `Project_data/clientes.csv` and `Project_data/train.csv`. Academic batch inference uses `Project_data/test.csv` and sample-submission IDs. The project owner has authorized inclusion of the saved models and reference cohorts in this repository. Inference reuses fitted preprocessing; it does not refit models from requests or let test rows provide one another's history.

## Testing and limitations

See [testing and verification](../README.md#testing-and-verification) for commands, actual results and remaining platform checks. Local Windows API checks covered first/returning purchase and explanation flows. A final visual browser acceptance attempt could not run because the automation host was unavailable; clean macOS and extracted-package acceptance have not been established. Test labels are unavailable for a final Regression test score. The synthetic territory display, scenario comparisons and SHAP values should not be read as geographical or causal findings.

The [archived development record](../docs/archive/webapp-development-history.md) preserves earlier phase notes and their historical context. For methodology and evidence, see the [Classification report](../docs/classification.md), [Regression report](../docs/regression.md) and [defense guide](../docs/DEFENSE_GUIDE.md).
