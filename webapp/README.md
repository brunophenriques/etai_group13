# Everything & Then Some — Customer Intelligence

Phase 1 of the ETAI Group 13 application: a real HTTP and frontend foundation,
not an inference demo. The Purchase Predictor validates inputs; **no predictions
are generated**. Explainability and Scenario Lab are visible, labelled plans.

Start future development by reading this document and [ROADMAP.md](ROADMAP.md),
especially **Architecture Decisions and Non-Negotiable Invariants**. Phase 2 needs
explicit approval. The development branch is `bruno-etai-webapp`, created from
refactor commit `bda9d067b92a1af2d9b0df940d714eb1d61a9a1c`. The name with a slash
could not be used because the existing local `bruno` branch occupies that Git ref
prefix. That branch has not been renamed, deleted, reset or changed.

## Purpose and project requirements

For a purchase, the eventual application will present repeat-purchase probability,
a saved-threshold decision and a conditional 90-day spending estimate. Global/local
explanations and valid alternative scenarios will use the same fitted pipelines.
The final product must support new/returning customers, terminal workflows and
batch inference without learning from other test rows.

The requirements above come from the user's supplied ETAI requirements. No original
project PDF was available in this checkout during planning; this is not a claim
of independently verifying the assessment statement. Phase 1 contributes the
application foundation, not completed Deployment/XAI assessment requirements or
completed Classification/Regression modelling.

Classification was finalized in [PR #12](https://github.com/brunophenriques/etai_group13/pull/12).
The company recommendation is the finalists Logistic Regression profile, whose
configured threshold is 0.425. **That value is not a live prediction threshold in
this phase**: no artifact is loaded, and the prediction response threshold is null.
The saved artifact will own the threshold when integration is approved.
Regression is being developed by teammates and is not integrated here.

## Install and run on Windows PowerShell

Run all commands from the **repository root**. Use Python 3.11 or newer; this
implementation was verified with Python 3.14 on Windows. The separate web
environment does not modify the existing ML environment or root requirements.

```powershell
# Fresh clone only: create the isolated environment. Reuse an existing valid one.
python -m venv webapp/.venv
.\webapp\.venv\Scripts\python.exe -m pip install -r webapp/requirements.txt
.\webapp\.venv\Scripts\python.exe -B -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/**. Stop with Ctrl+C. If port 8000 is occupied, choose
another port, such as `--port 8001`, and use the matching browser URL. No activation,
Node build, database, external fonts, CDN, raw datasets or model files are required.
Do not expose the server on a public interface: authentication and production
deployment are outside Phase 1.

The existing repository `.gitignore` already excludes nested `.venv/`, Python
bytecode and pytest caches. Confirm before committing:

```powershell
git check-ignore webapp/.venv/pyvenv.cfg
git status --short
```

Do not commit the environment. Nothing outside `webapp/` needs editing.
On Linux/macOS, substitute `webapp/.venv/bin/python` for the Windows executable.

## What works now

- FastAPI startup, same-origin static serving and OpenAPI at `/docs`.
- Purchase Predictor, Model Explainability and Scenario Lab navigation.
- New/returning context, progressive purchase/history fields and labelled example
  input. Example data are fictional: 2025-06-02, EUR 1,250, eight purchase lines,
  new customer. No history or results are supplied by the example.
- Browser-native constraints plus structured backend validation, inline field
  errors and keyboard-focused error summary.
- Loading, blank, API-disconnected/retry and explicit inference-unavailable states.
- Capability states reflect implementation, never just whether a file exists.
- In-memory validation only: no purchase persistence, models, files or results
  written by requests. Purchase values are not echoed in validation errors.

Click **Validate purchase** to validate against the backend. A valid request
returns 503 because inference is intentionally unavailable, not because input
validation failed. The result area says that the details validated, with no
numeric outputs. Missing/invalid details return 422 instead.

The form labels its required versus optional fields. Optional does not mean that
a missing value is safe for a future model: Phase 2 must establish the final raw
schema, history completeness and imputation contract. No imputation, ratios,
categorical encoding or feature selection happen in the browser or this backend.

## Files and responsibilities

```text
webapp/
  backend/
    __init__.py
    main.py           # Routes, static serving, validation error formatting
    schemas.py        # Version 1.0 envelope, capabilities and reserved output types
    capabilities.py   # Truthful implementation status; no artifact probing
  frontend/
    index.html        # Semantic structure and planned feature pages
    styles.css        # Responsive visual system; no third-party assets
    app.js            # ES module: form state, validation UI, API transport/navigation
  tests/
    test_api.py       # Lightweight contracts and model-import prevention
  requirements.txt    # Pinned direct web/test dependencies, not ML dependencies
  README.md
  ROADMAP.md
```

`webapp` is a namespace package; run module commands from the repository root.
There is deliberately no `inference.py` stub, model registry framework, explainer,
scenario generator, CLI forwarding module or duplicated `src` implementation.
Future substantive integration belongs beside the backend, not in JavaScript.

## HTTP contract, schema version 1.0

| Endpoint | Current response |
| --- | --- |
| `GET /` | Frontend HTML |
| `GET /static/styles.css`, `/static/app.js` | Static frontend assets only |
| `GET /api/health` | 200 liveness; does not assert model readiness |
| `GET /api/capabilities` | 200 per-task/component availability |
| `POST /api/predict` | 422 invalid envelope; 503 validated envelope, inference unavailable |

No batch, explainability or scenario API is implemented. Do not treat visible
navigation or the future output schema as completion of those capabilities.

Health response:

```json
{"status":"ok","service":"etai-webapp","phase":1}
```

Capability states are `available`, `unavailable`, `not_implemented`. Classification
is currently `unavailable` (inference adapter not connected); Regression, all four
explanation types and Scenario Lab are `not_implemented`. Each component has a
machine-readable status and human-readable reason. A healthy API is not a ready
classifier. The frontend shows task status as unknown if capability loading fails.

Example input, not a model result:

```json
{
  "schema_version": "1.0",
  "customer": {"kind": "new"},
  "purchase": {"purchase_date": "2025-06-02", "amount_paid": 1250.0, "line_count": 8},
  "history": {"source": "none"}
}
```

For a returning customer, `customer_id` is a nonempty reference, **not a history
lookup**. Use `history.source="not_provided"` when unknown. A manual snapshot uses
`source="manual_snapshot"` plus `as_of`, no later than the purchase date. The
snapshot must describe only information preceding the purchase; date validation
alone cannot prove provenance or validate original aggregation/window boundaries.

Missing optional fields stay absent/null. New customers declare `source="none"`
without historical values, rather than receiving fabricated aggregates. Returning
customers cannot declare no prior history. No-history construction for the actual
ML schema remains Phase 2 work.

Other validation includes nonnegative finite numeric values, positive integral
purchase line/invoice counts, nonempty bounded category strings, monotone known
history counts across wider windows and forbidden extra keys. Booleans and numeric
strings are rejected for numeric inputs. The API does not infer accounting equations,
validate category membership against a fitted model, certify snapshot completeness,
or permit direct targets/engineered features. Those are integration/domain checks,
not imaginary Phase 1 functionality.

Errors use:

```json
{"schema_version":"1.0","error":{"code":"INVALID_REQUEST","message":"Review the highlighted purchase details.","fields":{"purchase.amount_paid":"Input should be greater than or equal to 0"}}}
```

Exact validation wording may vary with Pydantic. Clients should use status/code and
field paths, not match English messages. A valid request returns this 503 shape:

```json
{
  "schema_version": "1.0",
  "error": {
    "code": "CLASSIFIER_UNAVAILABLE",
    "message": "Purchase details validated. Saved-model inference is not connected in Phase 1. No prediction was generated.",
    "fields": {}
  },
  "predictions": {
    "schema_version": "1.0",
    "classification": {"status":"unavailable","probability":null,"decision":null,"threshold":null,"model_id":null},
    "regression": {"status":"not_implemented","conditional_spend_90d":null,"model_id":null,"currency":"EUR"},
    "combined_interpretation": null,
    "diagnostics": ["No fitted model was loaded or trained.","Validation does not establish historical-feature completeness."]
  }
}
```

The reserved output contract anticipates probability, boolean decision, actual
threshold, conditional euros and artifact identity. No successful prediction path
exists. Final successful-response invariants and the combination rule are pending
Phase 2/3 review; do not silently relabel conditional spend as unconditional spend.

## Future UI → raw-model integration boundary

```text
HTML field labels → API envelope (schemas.py)
  → future Python adapter validates/maps complete raw feature row
  → saved TaskPipeline.predict (fitted transformations only)
  → actual saved threshold / regression output contract
  → versioned HTTP response → presentation
```

The frontend deliberately uses API names, not Portuguese training column names.
The following is a **mapping specification for later implementation**, not a
converter implemented now. The fitted artifact's schema will be authoritative.

| API purchase field | Raw column |
| --- | --- |
| `purchase_date`, `amount_paid`, `line_count` | `purchase_date`, `Total a Pagar`, `N_ Detalhes` |
| `gross_amount`, `net_amount`, `tax_amount`, `shipping_amount` | `Total Bruto`, `Total Liquido`, `Total Imp_`, `Total Portes` |
| `global_discount`, `line_discount`, `cost`, `invoice_count` | `Total Desc_ Global`, `Total Desc_ Linha`, `Custo`, `invoice_count_current_purchase` |
| `payment_type`, `salesperson`, `commercial_zone`, `transport_method`, `warehouse`, `document_series` | Same raw category names |
| `customer.customer_id` | `customer_id`, with type normalized against the fitted contract |

| API history field | Raw historical column |
| --- | --- |
| `recency_days`, `tenure_days` | `days_since_previous_purchase`, `customer_tenure_days` |
| `prior_count`, `prior_total`, `prior_mean`, `prior_std`, `prior_min`, `prior_max` | `prior_purchase_count`, `prior_total_spend`, `prior_mean_purchase_value`, `prior_std_purchase_value`, `prior_min_purchase_value`, `prior_max_purchase_value` |
| `prior_mean_gap`, `prior_std_gap` | `prior_mean_gap_days`, `prior_std_gap_days` |
| `count_30d`, `spend_30d`, `count_90d`, `spend_90d`, `count_180d`, `spend_180d`, `count_365d`, `spend_365d` | `purchase_count_30d`, `spend_30d`, `purchase_count_90d`, `spend_90d`, `purchase_count_180d`, `spend_180d`, `purchase_count_365d`, `spend_365d` |

`history.source/as_of` are provenance metadata, not extra model columns. This
covers the current 34 raw predictors plus date/customer context. Do not send API
metadata, either target, `random_noise` or browser-calculated engineered ratios
to the fitted model. The adapter will distinguish omitted columns from nullable
cells and explicitly construct the saved schema; it must not fit replacements.

The current saved imputer supports some historical recovery, **not generation of
all rolling aggregates from an ID**. A dated snapshot/verified upstream ledger
contract is required. Reassigning today's date to an old snapshot does not update
its windows. Current request rows must never donate to one another.

Relevant existing owners (unchanged): [delivery](../src/classification_delivery.py),
[TaskPipeline/imputation](../src/imputation.py),
[shared features](../src/pipeline_preprocessing.py),
[engineering](../src/fold_preprocessing.py), [encoding](../src/feature_transformer.py).
The expected classifier artifact is `models/classification_finalists_logistic_regression.joblib`;
`models/` was absent at planning. Even adding a file there cannot enable Phase 1:
there is no model-loading code. Restore/training provenance and compatibility must
be reviewed before Phase 2; no automatic training is acceptable.

## Verification

```powershell
.\webapp\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider webapp/tests/test_api.py
node --check webapp/frontend/app.js
Invoke-RestMethod http://127.0.0.1:8000/api/health
Invoke-RestMethod http://127.0.0.1:8000/api/capabilities
```

The 26 API tests passed during implementation. They cover startup, health,
capabilities, strict values, missing/extra fields, customer/history consistency,
future snapshot rejection, structured 422/503, null outputs, static serving/path
isolation and OpenAPI. A fresh subprocess blocks `src`, sklearn, joblib, SHAP and
LIME imports while serving health and prediction, protecting the Phase 1 boundary.
This verifies the request path cannot enter those ML libraries; it is not a model
equivalence test or a complete security audit.

The documented Uvicorn command started successfully on Windows. Live HTTP health,
capabilities and a valid purchase producing 503 were checked. Python imports and
JavaScript syntax passed. The test client emits a dependency deprecation warning
about its HTTPX integration; tests still pass. No warning suppression was added.

Visual/browser testing was attempted but blocked: the browser access host was
unavailable, and native Firefox inspection was stopped by the computer-use tool's
Windows URL-policy restriction. Desktop/mobile rendering, keyboard interaction
and actual browser JS execution have **not** been visually verified. Responsive
breakpoints and accessibility handling are implemented, but require a manual
browser pass. No substitute screenshot or fabricated visual-test result is claimed.

Before final commit, verify only `webapp/` additions and no environment files:

```powershell
git diff --name-only refactor/python-codebase-organization -- . ':!webapp/'
git diff --cached --name-only
git check-ignore webapp/.venv/pyvenv.cfg
```

## Remaining work and continuity

Phase 1 does not load models, perform inference/batch prediction, apply the 0.425
threshold, calculate SHAP/LIME, compare scenarios, integrate Regression or offer
production security/monitoring. Frontend API state handling is implemented but
not browser-runtime verified. Monetary/domain consistency and fitted input types
need Phase 2 validation; a current purchase's cost/aggregates must actually exist
at the intended observation time.

Next: review this foundation and explicitly approve **Classification integration**.
Use the roadmap's entry criteria. Do not infer approval for the next phase from
the presence of its API field names, navigation or model recommendation.
