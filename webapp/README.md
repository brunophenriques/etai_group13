# Everything & Then Some — Customer Intelligence

**Phase 4 restricted Scenario Lab is implemented; the full study awaits separate approval.**
The separately approved final Logistic Regression artifact is provisioned locally;
direct/API equivalence is verified. The user reports successful manual browser
testing of Classification and Classification XAI. Scenario Lab needs its own
browser acceptance beyond the automated DOM-double checks.
Local/global Classification SHAP uses the actual saved estimator. Regression and
Regression XAI are not implemented in the application.
The ignored artifact is not committed or distributed with the application commit.

Branch: <code>bruno-etai-webapp</code>. Phase 1 is commit <code>413ae31</code>.
Read [ROADMAP.md](ROADMAP.md) before further work. All application changes are in
<code>webapp/</code>; existing ML/configuration/results and other branches are unchanged.

## Run and test on Windows PowerShell

From the repository root, reuse the isolated ignored environment:

~~~powershell
# Fresh clone only; reuse a valid existing environment.
python -m venv webapp/.venv
.\webapp\.venv\Scripts\python.exe -m pip install -r webapp/requirements.txt
.\webapp\.venv\Scripts\python.exe -B -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
~~~

Open http://127.0.0.1:8000/. Stop with Ctrl+C. Select another port if occupied.
No database, frontend build tool, external fonts/CDN, authentication or cloud
deployment was added. Keep this development service on loopback. On Linux/macOS,
substitute <code>webapp/.venv/bin/python</code>.

The web requirements include the **unchanged root ML requirements** plus pinned
web dependencies. They install into <code>webapp/.venv</code>, not the original
root environment. This reuses the repository's declared dependency set, including
its notebook tools, rather than introducing competing ML pins.
The existing gitignore excludes nested environments, Python bytecode and caches.

~~~powershell
.\webapp\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider webapp/tests
node --check webapp/frontend/app.js
.\webapp\.venv\Scripts\python.exe -m pip check
git check-ignore webapp/.venv/pyvenv.cfg
~~~

## Current behavior and architecture

The Phase 1 visual design, navigation, progressive input fields, example workflow,
validation/error states and static serving remain. Changes are functional, not a
redesign. Example values are explicitly fictional input; they contain no customer
history or model outputs and do not automatically confirm provenance.

~~~text
Form → public PredictionRequest → availability/history checks
  → exact raw schema mapping → saved TaskPipeline.predict
  → saved threshold → PredictionResponse → existing result cards
~~~

The service does not calculate engineered features, impute statistics, encode,
scale or fit/select anything. Those operations remain inside the fitted pipeline.
It performs no request-time CSV/customer lookup, training, model saving or result
writes. Unknown mandatory history is rejected, never silently replaced.

| File | Responsibility |
| --- | --- |
| [backend/main.py](backend/main.py) | App factory, read-only lifespan initialization, HTTP/static/error contracts |
| [backend/schemas.py](backend/schemas.py) | Public envelope and consistent output validation |
| [backend/capabilities.py](backend/capabilities.py) | Actual initialized model readiness |
| [backend/inference.py](backend/inference.py) | Trusted load/checks, raw names/types, saved inference |
| [backend/explanations.py](backend/explanations.py) | Actual LinearExplainer, reference preparation/validation, checked local/global SHAP |
| [backend/scenarios.py](backend/scenarios.py) | Restricted comparisons, model-bound categories and explicit offline study/preflight |
| [frontend/app.js](frontend/app.js) | Presentation/transport; no preprocessing or independent threshold |
| [frontend/index.html](frontend/index.html) | Existing design, functional inputs and output bindings |
| [tests/test_api.py](tests/test_api.py) | HTTP and missing-artifact baseline |
| [tests/test_inference.py](tests/test_inference.py) | Explicit unit doubles and real-artifact acceptance gates |
| [tests/test_explanations.py](tests/test_explanations.py) | Actual artifact/SHAP mathematics, reference provenance and UI state checks |
| [tests/test_scenarios.py](tests/test_scenarios.py) | Actual model scenarios, read-only study selection, synthetic IO and DOM tests |

There is no new batch endpoint, terminal prediction client, Regression or LIME.
Scenario comparisons reuse this inference service. The study CLI is explicitly
retrospective analysis, not a second operational predictor or training command.

## Trusted artifact and startup readiness

Default path:
<code>models/classification_finalists_logistic_regression.joblib</code>.

An optional <code>ETAI_CLASSIFIER_PATH</code> is **operator-only** configuration,
resolved relative to the repository root. No request-path/upload endpoint exists.
Joblib deserialization can execute code: compatibility checks are not a sandbox;
provision only a trusted artifact.

Initialization runs once per application process. Missing files/dependencies,
corruption or incompatibility leave Classification unavailable while the UI and
health API remain operational. No per-request reload, training or fallback model
exists. Restart after trusted provisioning.

Compatibility checks include:
- Actual TaskPipeline/classification identity and LogisticRegression estimator.
- Frozen finalist config, C/solver/max_iter/seed and saved threshold.
- Fitted feature lifecycle, raw schema/types, medians, transformer, selected names,
  model dimensions and finite coefficients.
- Saved history precedes the prediction period with the existing 90-day rule.
- sklearn version warnings cause rejection rather than silent reuse.

Checks are intentionally strict against the frozen profile derived from current
root configuration. Later intentional schema/profile changes need coordinated
review. A valid object structure cannot establish arbitrary artifact training-data
provenance or universal NumPy/pandas pickle compatibility. A lock serializes
prediction calls on the shared sklearn object.

## HTTP contract

| Endpoint | Current behavior |
| --- | --- |
| GET / and /static/* | Existing frontend assets |
| GET /api/health | 200 liveness, phase 2; not model readiness |
| GET /api/capabilities | Separate Classification, XAI and Scenario Lab readiness; Regression not implemented |
| POST /api/predict | 200 real Classification; 422 invalid/incomplete input; 503 unavailable model; sanitized 500 prediction failure |
| POST /api/explain/classification | Existing PredictionRequest; actual checked local SHAP; 422/503/500 safe errors |
| GET /api/explain/classification/global | Aggregate reference/global SHAP; 503 if reference or explainer is unavailable |
| GET /api/scenarios/classification/options | Retained real model categories, identity, threshold and scientific notes |
| POST /api/scenarios/classification | Checked categorical comparison; structured 422/409/503/500 errors |

OpenAPI is at <code>/docs</code>. Existing health/capability phase=2 and envelope
schema_version=1.0 remain unchanged for client compatibility. Roadmap Phase 3 is
Classification XAI and Phase 4 is Scenario Lab. Read capabilities for readiness. A Phase 1
shape-valid input was never a promise of inference completeness.

Example declared first-purchase input, not a prediction:

~~~json
{
  "schema_version": "1.0",
  "available_at_purchase": true,
  "customer": {"kind": "new"},
  "purchase": {"purchase_date": "2025-06-02", "amount_paid": 1250.0, "line_count": 8},
  "history": {"source": "none"}
}
~~~

The new availability confirmation defaults to false. The caller must explicitly
confirm that all supplied predictors existed at the purchase and history excludes
the current purchase. This is an attestation, not independently verified ledger
provenance. Extra fields, targets, random noise and engineered ratios are forbidden.

A successful classification contains actual probability, boolean decision,
saved threshold and artifact SHA-256 identity. Its decision is validated against
the unrounded probability using >=. The frontend formats probability for display
but never uses its own threshold to produce a decision.

Regression remains not_implemented with null conditional spend; combined
interpretation remains null. No gated/probability-weighted spending rule is added.

An unavailable response retains the structured error/predictions envelope:
<code>CLASSIFIER_UNAVAILABLE</code>, null classification output fields, and a
diagnostic code such as ARTIFACT_MISSING, ARTIFACT_INCOMPATIBLE or
DEPENDENCIES_UNAVAILABLE. Input errors identify API field paths, not submitted
values. Unexpected prediction failures return INFERENCE_FAILED without Python
tracebacks, internal paths or raw exception messages.

## Raw inputs, missing values and historical facts

The adapter supplies 34 raw predictors plus date/customer context. Column order
comes from the saved imputer schema. Nullable cells become numeric/category
missing values for fitted preparation; columns are not silently dropped.

| Public fields | Raw fields |
| --- | --- |
| purchase_date, amount_paid, line_count | purchase_date, Total a Pagar, N_ Detalhes |
| gross_amount, net_amount, tax_amount, shipping_amount | Total Bruto, Total Liquido, Total Imp_, Total Portes |
| global_discount, line_discount, cost, invoice_count | Total Desc_ Global, Total Desc_ Linha, Custo, invoice_count_current_purchase |
| Six category fields | payment_type, salesperson, commercial_zone, transport_method, warehouse, document_series |
| history.recency_days, tenure_days | days_since_previous_purchase, customer_tenure_days |
| prior_count, prior_total, prior_mean, prior_std, prior_min, prior_max | prior_purchase_count, prior_total_spend, prior_mean_purchase_value, prior_std_purchase_value, prior_min_purchase_value, prior_max_purchase_value |
| prior_mean_gap, prior_std_gap | prior_mean_gap_days, prior_std_gap_days |
| count_30d/90d/180d/365d, spend_30d/90d/180d/365d | Corresponding purchase_count_* and spend_* columns |
| customer.customer_id | Compatible numeric identity, excluded from model features |

### New customers

New plus history source none explicitly means first purchase in the source-data
convention: prior counts, spending totals and tenure are zero. No existing ID is
accepted. The internal identity is missing to avoid matching a real training
customer accidentally. Undefined recency/statistics remain missing for the
existing structural rules. No browser/backend median is calculated.
The first-purchase convention was checked against source rows with prior count zero.

### Returning customers

Require a manual snapshot with as-of equal to purchase date, plus:
- prior_count (at least one), prior_total and tenure_days;
- all four rolling counts and all four rolling spending totals;
- a numeric reference compatible with the saved int64 identity.

Unknown history returns 422, never zero history. Missing descriptive statistics
may use existing saved recovery/imputation and are noted in diagnostics.
Neither an as-of date nor a confirmation proves upstream completeness or the
exclusion of same-day/current purchases. No training/customer CSV is queried.

Current purchase values remain finite/nonnegative; line/invoice counts positive
integers. Known history counts must be coherent. No accounting identity or
unverified aggregate formula is invented. Values unavailable at purchase time
must not be supplied retrospectively; nullable nonmandatory fields remain missing.

Category strings are passed exactly, not translated into invented model levels.
Missing/unseen values use frozen Unknown/rare/frequency/one-hot behavior, with no
learning from query rows. Exact vocabulary remains artifact state. The saved
prediction start is enforced; later dates do not guarantee future performance.
Frozen history may be stale, and probabilities are not certified confidence intervals.

## Approved artifact provisioning record — 12 December 2026

The user separately approved one controlled final refit. The destination and its
parent directory were absent at preflight; destination absence was checked again
immediately before execution. Training completed successfully without overwriting
any existing artifact. This record is not authorization for another training run.

Read-only preflight on 12 December 2026:

| Item | Verified value |
| --- | --- |
| Training file | Project_data/train.csv, 2,537,097 bytes |
| Training SHA-256 | 93963c048b6be0da2b932714e938961c087db6aa6144903fbb3042bbdb37e5b5 |
| Config SHA-256 | 79dd468d45de0007f03bf6ae2b44e23b4cb9ade7be6aac5ed81f9b7f15e9cd6b |
| Eligible rows | 6,469; labels 1: 3,621 and 0: 2,848 |
| Eligible purchase dates | 2015-07-11 through 2025-02-15 |
| Availability rule | purchase_date + 90 days < 2025-05-24; valid binary labels |
| Final profile | finalists / logistic_regression; C=0.0010286911464514252; liblinear; max_iter=5000; threshold=0.425 |

Exact command executed, exit code 0:

~~~powershell
.\webapp\.venv\Scripts\python.exe -B -m src.classification_delivery train --profile finalists --model logistic_regression
~~~

The existing CLI atomically replaces its destination, so the pre-execution absence
guard was mandatory. The destination now exists: do not rerun this command or
overwrite it. No training configuration or ML source was changed.

Only permanent model output:
<code>models/classification_finalists_logistic_regression.joblib</code>.
The writer created models, used its transient temporary file, and atomically saved
the artifact. No submission CSV, experimental output or tuning cache was written.
Do not run the CLI predict command: it writes an existing submission path.
All subsequent comparisons used memory, not the submission writer.

| Saved artifact property | Verified value |
| --- | --- |
| Size | 319,772 bytes |
| SHA-256 | 28776a6845a2f5af06ef9ad2dc2028edf643aa6eda8c4ab079f8354a014bc5c7 |
| Pipeline / estimator | src.imputation.TaskPipeline / sklearn.linear_model.LogisticRegression |
| Fitted training rows / donor-history rows | 6,469 / 6,469 |
| Raw predictors / encoded candidates / final selected predictors | 34 / 115 / 38 |
| Saved threshold / prediction start | 0.425 / 2025-05-24 |

The artifact contains fitted numeric medians, categorical encoding/scaling state,
and the mRMR/RFECV/Boruta/L1 selection decisions. RFECV reported best inner F1
0.7502 and retained 98/115 candidates; this is an internal selector score, not a
new unbiased performance estimate. Final consensus retained 38 predictors.
Neither target occurs in the raw predictors, selected predictors or saved donor
history. Donor history contains customer_id, purchase_date, payment_type, warehouse
and salesperson, and satisfies the existing label-availability cutoff. These
checks do not establish that every caller-supplied snapshot has honest provenance.

All saved estimator parameters, including current sklearn defaults:

~~~json
{"C":0.0010286911464514252,"class_weight":null,"dual":false,"fit_intercept":true,"intercept_scaling":1,"l1_ratio":0.0,"max_iter":5000,"n_jobs":null,"penalty":"deprecated","random_state":42,"solver":"liblinear","tol":0.0001,"verbose":0,"warm_start":false}
~~~

The penalty value above is the installed sklearn version's reported default;
no parameter was changed for provisioning. The artifact remains ignored and
untracked. Its Git/distribution policy requires separate review; a fresh clone
without trusted provisioning still reports Classification unavailable.

This is substantive training: fitted preprocessing and enabled selectors are
refitted as well as Logistic Regression. It is not just loading an estimator.
No existing ML algorithm/configuration changes are proposed.

### Environment compatibility

Use the isolated web environment for both the approved training and serving.
Python 3.14.5, 64-bit Windows. Its ML dependencies now match all exact pins in the
unchanged root requirements; pip check passes. All 64 distinct declared package
requirements across the root and web requirements were checked against installed
versions, with no mismatches. HTTPX is 0.29.0 and pytest is 9.2.0.

| Package | Web environment | Existing root environment |
| --- | --- | --- |
| NumPy | 2.5.5, declared pin | 2.5.4 |
| pandas | 3.1.1, declared pin | 3.0.6 |
| scikit-learn / joblib | 1.9.1 / 1.6.0 | Same |
| SciPy / PyYAML | 1.18.1 / 6.0.3 | Same |
| Boruta / mrmr_selection | 0.4.3 / 0.2.8 | Same |
| FastAPI / Pydantic / Uvicorn | 0.168.0 / 2.14.4 / 0.56.0 | Not installed |

The old root environment also lacks the declared notebook tools
nbformat==5.11.1 and nbclient==0.11.0. It has not been changed. The web environment
includes those through the existing root requirements. NumPy/pandas differences
matter to reproducibility; they are not established causes of any historical
differences. The specific submission comparison below passed, but does not prove
reproduction of every historical score or artifact.

## Verification results and remaining acceptance

Unit fixtures explicitly use mock loading/probabilities and manually declared
schema/state. They never train or serialize a fitted model. They exercise
compatibility rejection, raw mapping, load-once behavior, safe errors, threshold
boundaries and no fitting. They are **not final-model equivalence evidence**.

Real-artifact tests load the actual trusted file when present. New/returning
declared test inputs, missing/unseen categories, reversed raw column order,
direct/API agreement, repeated/mixed requests, row independence, fit guards and
pipeline/artifact hashes are checked without training or result writes.
With an absent artifact these tests explicitly skip; none skipped in this run.

The complete webapp suite has **64 passed, 0 skipped**, including the four
previously skipped real-artifact cases and a new explicit raw-batch limitation
test. The earlier isolated run had 59 passed and 4 deselected. Initial strengthened
real tests failed on cross-kind raw batching; this unsupported path is documented
below rather than repaired in protected ML code. Same-kind distinct-neighbour and
reversed-row batches pass. Mixed new/returning HTTP request sequences also pass.
The final suite reported 37 warnings: one Starlette HTTPX deprecation and 36
Timestamp.dayofweek deprecations from unchanged ML source. None was suppressed.
The Node presentation unit uses an explicit DOM double to verify returned-value
rendering, threshold consistency and clearing results; it is not a browser test.
An actual API response was also rendered and checked with that DOM-double approach.
JavaScript syntax and dependency consistency passed. A live Windows Uvicorn
process returned 200 for UI/static/health/capabilities and valid prediction;
unconfirmed purchase-time availability returned 422. Missing/corrupt/incompatible
artifact and invalid-input cases remain covered by the complete suite.
Fit-entry-point guards and object/file hashes passed during real inference.
All 381 protected project-file SHA-256 hashes matched preflight, including existing
data, configuration, notebooks, results and tracked files outside webapp.

Declared synthetic test purchases (not real customers or performance evidence)
used 2025-06-02, amount_paid=1250 and line_count=8; the returning fixture supplies
an explicit dated history. See [test_inference.py](tests/test_inference.py) for all
input values. Both null and explicitly unseen payment/transport categories gave:

| Input kind | Direct probability | API probability | Decision at saved 0.425 |
| --- | --- | --- | --- |
| New | 0.35888532090638336 | 0.35888532090638336 | No repeat predicted |
| Returning | 0.5539981764068871 | 0.5539981764068871 | Repeat predicted |

Absolute direct/API differences were zero in all four cases. Raw column reversal,
repeated/interleaved requests and valid same-schema batches passed at tolerance
1e-12 without fitting or pipeline/artifact mutation.

### Historical reproducibility: distinct claims

- **Successful final training:** verified for this environment and eligible data.
- **Direct/API equivalence:** verified on the actual artifact and declared inputs.
- **Historical experiment metrics:** not rerun; development/2024 metrics and old
  fitted artifacts are not claimed reproduced.
- **Recorded Kaggle CSV reproduction:** predictions on the existing test rows,
  aligned to the sample IDs in memory, matched
  [the existing Logistic Regression CSV](../results/kaggle_submission_finalists_logistic_regression.csv)
  on all 986 IDs/labels, with 768 positives and zero label differences. The
  in-memory CSV bytes also matched the existing 11,856-byte file exactly. That
  binary CSV has no probabilities, so historical probability differences cannot
  be measured. No submission writer or leaderboard submission was executed, and
  no leaderboard score was reverified. This does not imply byte-identical joblib
  artifacts or equality of every historical experiment.

### Existing raw-batch limitation

The HTTP endpoint predicts one purchase at a time. Concatenating its new-customer
raw frame (missing ID) and returning-customer raw frame (int64 ID) promotes the ID
column to float64. The existing pandas history as-of join then rejects float64
versus saved int64 IDs. An explicit real-artifact test records this rejection;
it is not a passing batch-integration claim. No IDs are invented, no input is
silently repaired and no ML source is changed. Future mixed-customer batch clients
need a separately reviewed dtype/partition contract. Valid same-kind batches and
separate new/returning requests are verified.

During Phase 2, agent browser verification was unavailable under the computer-use
restriction. The user subsequently reported successful manual Classification and
Classification XAI browser testing. No agent visual pass or redesign is claimed;
Scenario Lab requires a separate manual browser review.

## Phase 3: actual Classification SHAP

### Method and mathematical verification

SHAP 0.54.1 supplies the actual `shap.LinearExplainer` over the saved estimator's
38 selected transformed predictors, in `model.feature_names_in_` order. Its
`shap.maskers.Independent` uses every reference row (`max_samples=5634`), avoiding
the default background subsampling. Serving recreates the same independent linear
explainer from one row of stored reference means: only these means affect this
linear attribution. No raw reference rows are loaded or transformed per request.

This is not a surrogate, raw-input conditional SHAP or an explanation of the binary
decision function. It decomposes the classifier's class-1 log-odds score:

~~~text
score = intercept + sum(coefficient[j] * transformed_value[j])
baseline = intercept + sum(coefficient[j] * reference_mean[j])
analytical[j] = coefficient[j] * (transformed_value[j] - reference_mean[j])
baseline + sum(actual_SHAP[j]) = decision_function(selected_X)
sigmoid(reconstructed_score) = authoritative class-1 probability
decision = probability >= saved threshold
~~~

Every explanation checks actual SHAP against the independent analytical formula,
then checks score/probability reconstruction against the actual model and
ClassificationService. Absolute tolerance is **1e-10**; failure returns no
contributions. SHAP is the attribution source; the formula is the verification.
See [LinearExplainer's documented independent formula](https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html).

Positive contributions raise model log-odds relative to this reference; negative
ones lower them. They are **not percentage-point probability changes**, confidence
intervals, causal effects or evidence that changing a field will improve retention.
Sigmoid(baseline) is not generally mean(reference probabilities). Coefficients of
scaled variables are not effects per raw euro/day. Correlated rolling aggregates
and derived ratios retain shared information; independent attribution does not
estimate conditional or causal credit. Centred inactive one-hot levels can have
nonzero SHAP values. Missing cells can contribute through saved replacement values;
this does not quantify an intervention on missingness.

### Fitted representation and traceable labels

The saved pipeline applies domain rules and median replacement, 13 offered
engineered features with saved replacement medians, fitted categorical encoding,
RobustScaler, then saved consensus selection (115 candidates to 38 predictors).
Regular categories are one-hot; rare transport/salesperson/zone levels are grouped
before one-hot; payment type uses training-frequency encoding. No frequency column
survived this final selection. Imputation flags are excluded; anomaly detection is
off. No selection, encoding, scaling or preprocessing fit occurs during XAI.

Mapping uses the fitted transformer branches, output indices and encoder category
arrays, not splitting names on underscores. Exact technical names accompany
business labels. The 38 predictors map to 33 groups; month/weekday and categorical
levels are grouped by their original variable. Engineered predictors remain their
own meaningful groups. A ratio's attribution is not arbitrarily distributed to its
raw ingredients. Directly unselected raw columns can still affect derived features.
The API exposes selected transformed values/reference means/coefficients, clearly
distinguished from raw purchase amounts. Historical Random Forest importance under
`results/feature_importance_2026-11-24_21-49-50-061826` is never used for this view.

### Approved reference and aggregate artifact

The reference contains all **5,634** valid development purchases from **2015-07-11
to 2023-12-31**, one vote per purchase. `load_development_data` filters the training
CSV before preparation; neither target nor ID enters the transform. Customer/date
context is retained for existing frozen preprocessing. No outcomes are used to
balance/select the reference. No 2024 holdout or Kaggle test purchase enters it.
The final model's own approved training included later eligible data, so its frozen
statistics reflect that population. This reference is descriptive and historical,
not an independent test, a current-traffic sample or a customer-weighted population.

Explicit preparation command, executed once successfully:

~~~powershell
.\webapp\.venv\Scripts\python.exe -B -m webapp.backend.explanations prepare
~~~

Output: `webapp/artifacts/classification_explanations.json`, **27,107 bytes**.
SHA-256: `d4848dc13c8ff1a749ab03d00955a828d039097bd01a7e318d338238427b8ad8`.
Reference identity:
`reference:sha256:5c4ef29c7bd22602a573691d43b98713ceec2673644318a422021583e4a9dc93`.
The JSON is ignored by [webapp/.gitignore](.gitignore) and **not committed**. It
contains means, mapping, aggregate statistics and provenance, not purchase records.

Creation uses exclusive `open("x")` and refuses an existing destination before
preparation; there is no overwrite flag or HTTP preparation route. For a separately
approved regeneration/reproducibility review, select an absent alternative path:

~~~powershell
.\webapp\.venv\Scripts\python.exe -B -m webapp.backend.explanations prepare --output webapp/artifacts/classification_explanations_review.json
~~~

Do not delete/replace the current reference to make that command succeed. Compare
new metadata explicitly before any separate deployment decision. An alternative
can be checked with `ClassificationExplanationService(classifier, alternative_path)`;
the app factory also accepts operator-only `reference_path`, never a request path.

Startup validates JSON content identity, loaded model SHA/profile identity, source
training-file SHA, ordered selected schema/mapping, means, baseline, global schema,
fixed cohort dates/count and dependency versions. The reference fingerprint hashes
the ordered predictor/context cohort serialization; the source-file hash also
detects changed source data. These are integrity/provenance checks, not signatures
against a malicious party able to rewrite metadata. Use trusted local files.
The reference is loaded once per process; no background recalculation occurs.

Reference baseline: **0.5640630502249984 log-odds**; sigmoid:
**0.6373921294904769**. Across all reference rows:

| Verification | Maximum absolute error |
| --- | --- |
| Actual SHAP versus coefficient formula | 0.0 |
| Reconstructed decision score | 3.552713678800501e-15 |
| Reconstructed probability | 2.220446049250313e-16 |

Global importance is `mean(abs(SHAP))` per transformed predictor. For a business
group, signed SHAP values are first summed **within each purchase**, then absolute
values are averaged. Summing individual mean absolute importances is a different
measure. The largest grouped reference importance is prior purchases over 180 days
(0.29935482043222483 mean absolute log-odds); this is not predictive performance or
an actionable causal effect. Global results and their identities come from this
final Logistic Regression, not historical forest diagnostics.

### Environment and availability

Before installation, a binary-only pip dry run accepted SHAP's Windows abi3 wheel
in Python 3.14.5 and retained NumPy 2.5.5, pandas 3.1.1, sklearn 1.9.1, SciPy 1.18.1
and joblib 1.6.0. Installation added only **shap==0.54.1** and **slicer==0.0.8**;
no working ML dependency was upgraded/replaced. Both are pinned only in the web
requirements. Actual-estimator SHAP execution and dependency checks passed.

Classifier and XAI readiness are separate. Missing/corrupt/stale references or a
missing SHAP dependency yield structured explanation 503 responses while valid
Classification prediction remains operational. Invalid purchase/history yields
422; numerical/inference failures yield sanitized 500 responses. No stack traces,
reference customer records or invented contributions are returned. The local
response includes authoritative classification output, baseline, log-odds score,
individual/grouped SHAP, technical/business names, identities and residuals. Global
responses contain only cohort metadata, ranked importance and interpretation notes.

### Frontend and verification boundary

After a successful Predictor response, open Explainability and choose **Explain
last prediction**. The browser uses that exact submitted snapshot, retained only
in memory. Edits/reset/new submissions clear it and abort/invalidate older XAI
requests. Returned model/probability/decision/threshold must match the saved result.
No customer input is written to local/session storage. Local signed bars and global
importance bars show up to twelve groups; expandable lists contain every group and
all 38 transformed predictors. Values are actual API responses, not placeholders.

The tests distinguish actual-artifact/SHAP evidence from explicit dependency-failure
doubles and Node DOM doubles. Actual tests cover new/returning, missing/unseen,
analytical parity, score/probability reconstruction, fitted feature order, grouped
aggregation, complete reference reproduction, target/date isolation, fit guards,
artifact/state immutability and safe errors. DOM-double tests use actual response
data and exercise rendering and an input edit while an explanation is outstanding.
They do **not** establish visual/browser acceptance. The user separately reported
successful Classification and Classification XAI manual browser testing.

Final Phase 3 verification on 12 December 2026:

- Complete suite: **91 passed, 0 skipped** (64 existing tests and 27 new XAI
  cases). The old unavailable-model capability assertion now correctly expects
  Classification XAI unavailable, while Regression XAI remains not implemented.
- 156 unsuppressed warnings: the existing Starlette/HTTPX deprecation plus 155
  Timestamp.dayofweek deprecations from unchanged ML source. No ML source or
  dependency replacement was made to silence them.
- `pip check`, JavaScript syntax, HTML IDs/static DOM bindings and documentation
  links passed. The full suite includes actual reference reproduction in memory;
  it does not overwrite the saved JSON.
- A separate live Windows Uvicorn process served UI/JS/health and both XAI routes
  with 200 responses. New/returning explanation probabilities matched Predictor
  exactly; both local analytical residuals were zero. Invalid purchase-time
  provenance returned 422. Port 8000 was occupied and left untouched; this smoke
  check used an available loopback port and stopped only its own server afterward.
- All **382 protected file hashes**, including the fitted model, match preflight.
  No training/configuration, Regression, dataset, notebook or historical result
  changed. Source work remains confined to webapp and the approved aggregate JSON.

Restart an existing development server to load the new code, or start a separate
loopback instance on an available port. A previously running process may still
serve older loaded code. Neither generated model nor reference JSON is included
in the source commit; fresh clones need separately reviewed trusted provisioning.

Regression XAI awaits its final fitted estimator, target/inverse/clipping contract
and conditional population. Do not exponentiate individual log-target SHAP values
and present their sum as euros. Do not gate conditional spending on a negative
Classification decision. No regressor-specific abstraction or integration is added.

## Phase 4: restricted categorical Scenario Lab

### Allowed operations and interpretation

Only identity, payment-type change and transport-method change are supported.
Every monetary amount, historical fact, purchase date, customer identity/kind,
salesperson, zone, warehouse, document series and derived predictor is locked.
The typed modification permits exactly one field, not arbitrary overrides.

An edit requires a known retained original category, a retained real replacement
and strict `terms_unchanged_confirmed=true`. Missing/unseen originals and
unknown/pooled/unseen replacements are rejected. Locked optional missing/unseen
fields retain the existing prediction contract. Identity requires no fictitious
change or confirmation; selecting the same original value is a checked no-op.
Options come from saved encoders: six payment and 34 transport codes. Anonymized
codes are not interpreted as cash/express/etc. without supporting documentation.

The confirmation is **supplied by the user**. The app cannot verify fees, shipping
charges, pricing, availability or physical feasibility. Retained categories do
not establish joint-distribution support. No monetary equation is guessed: the
observed gross-minus-discounts/net identity does not establish a complete tax,
payable or shipping contract. Monetary, date and line-count scenarios are locked.

This is predictive sensitivity, not causal retention/revenue uplift, an optimized
category recommendation or a confidence interval. There is no search for the
highest-probability payment/delivery choice.

### Comparison contract

Both purchases use independent calls to the existing ClassificationService.
Selected matrices use its read-only fitted explanation-context method; there is
no second engineering implementation or mixed-customer batch. Deep-copying and
whole-envelope comparison preserve every locked input, null and provenance field.

POST `/api/scenarios/classification` accepts:

~~~text
baseline: existing PredictionRequest
expected_model_id: identity from the successful Predictor result
modification: null OR {field: payment_type | transport_method, value: retained string}
terms_unchanged_confirmed: strict boolean
~~~

The server recomputes the baseline instead of trusting browser scores. Responses
contain model_id, saved threshold, baseline/alternative ClassificationPrediction,
delta_probability_pp, threshold_crossing, exact raw/public changes,
selected_features_changed, representation_changed and interpretation warnings.
Delta is `100 * (alternative - baseline)` from unrounded probabilities. Crossing
is `none`, `negative_to_positive` or `positive_to_negative`, using the inclusive
saved threshold. A representation change need not cross that threshold.

Invalid baseline/edit/confirmation gives structured 422; stale model identity
gives 409 and requires a fresh prediction; unavailable classifier/category state
gives 503; sanitized inference/consistency failure gives 500 with no partial result.
Scenario readiness is independent of SHAP/reference readiness. Options are read
from GET `/api/scenarios/classification/options`. No HTTP study route exists.

The final model has no selected payment-frequency column or engineered payment
dependency. Payment edits are negative controls. Transport has two selected
indicators: Delivery 11 and Delivery 68, using their full saved names. Other
retained codes can differ in raw input while having identical selected matrices.
Equal representations must yield equal probabilities within 1e-12 percentage
points. This expected behavior is displayed explicitly, not called an API error.

### Frontend

After a real Predictor success, Scenario Lab automatically clones and recursively
freezes that exact submitted snapshot in memory. Locked inputs are inspectable.
Model-bound options load from the backend. Select identity or one approved field,
choose a category, confirm unchanged terms and compare actual predictions side by
side. Raw change, representation change, percentage-point delta and decision
change are separately labelled. Category changes require fresh terms confirmation.
Predictor edits/reset/new submissions and scenario changes invalidate old results,
abort outstanding operations and discard stale responses. No customer data enters
browser storage. Existing design classes are reused; no global redesign or new
SHAP comparison flow was added.

Scenario readiness is calculated in one function after every state change;
clearing a result cannot independently enable Compare. Missing/nonretained original
categories disable replacement and confirmation, with a reason beside the controls.
Eligible edits start with **Choose an alternative category**, exclude the original
value (use Identity for no change), and require confirmation after selection.
Backend field errors are displayed as text, separately from readiness guidance.
Predictor datalist suggestions come from retained model categories and never assign
or replace input values. Blank/unseen prediction inputs retain their original
contract; they cannot become categorical-scenario originals.

Manual smoke test after restarting the server and refreshing the page:

1. Load the explicitly fictional example in Predictor. Choose payment
   **Maybe Tomorrow Payment 10** from its suggestions. Under Additional purchase
   details, choose transport **Maybe Tomorrow Delivery 10**. Confirm purchase-time
   availability and run Predict. These are declared test inputs, not inferred facts
   about an actual customer. The unedited example leaves both categories blank.
2. In Scenario Lab choose payment modification. Compare stays disabled at the
   placeholder. Choose **Maybe Tomorrow Payment 12**; confirm unchanged terms and
   click Compare. Expect actual results, with unchanged representation/probability
   because payment encoding is not selected by this classifier.
3. Switch to transport modification. The old result and confirmation clear. Choose
   **Maybe Tomorrow Delivery 11**, confirm terms again, then Compare. Inspect
   actual raw/representation/probability/decision changes; no threshold crossing
   or business improvement is promised.
4. Change category or uncheck confirmation: obsolete results disappear and Compare
   stays disabled until readiness is satisfied. Switch to Identity: no category or
   confirmation is needed. Edit Predictor input and verify the old baseline cannot
   still be compared.
5. Predict a valid purchase with the original category blank: Identity remains
   usable, but that category's edit explains why it is unavailable. Toggling
   confirmation cannot re-enable it. Scenario-only edits never fill missing facts.

Automated frontend checks execute production state/render functions with DOM
doubles and real saved-model response data for both customer types and edit
operations. They verify cancellation/stale replies and visible 422 errors, but do
not constitute a new manual browser pass. Customer Explorer/geographic features
remain future work; no model, SHAP, Regression or study behavior changes here.
UX-repair verification: full suite **134 passed, no skips**; JavaScript syntax and
HTML/DOM bindings passed. Existing dependency/source deprecation warnings remain.

### Offline study — separate execution approval required

Research question: **How sensitive is the final classifier to controlled changes
in transport categories, and how frequently do different raw categories produce an
unchanged selected model representation?** Payment changes are negative controls.

The study retains original pre-2024 dates/history and uses the existing frozen
pipeline directly, one original row at a time with customer dtype preserved.
It does not relax the operational HTTP rule rejecting dates before 2025-05-24.
No holdout/Kaggle test rows are selected. The final model was fitted on this
historical population and later eligible rows: results would be **in-sample
descriptive sensitivity**, not generalization evaluation or causal evidence.

Eligibility requires valid source purchase/history facts and retained known payment
and transport categories. Missing required facts, invalid values or unsupported
original categories exclude rows. Exact scalar conversions do not repair
fractional counts, impute gaps or change dates. First-purchase source facts must
not contradict zero prior history. The raw predictor/context frame is preserved.

Selection uses **seed 42**, sorting eligible records by SHA256 of
`42:<original ID>` (ID tie-break) and taking the first 300. IDs must be unique and
nonmissing. Targets, scores, crossings and effects never influence selection.
Fingerprints cover source bytes and ordered cohort/sample predictors/context;
labels are excluded from cohort/sample fingerprints. The whole-source hash is
an integrity check. Neither IDs nor customer/transaction histories are exported.

| Predefined arm | Transformation / exclusions |
| --- | --- |
| identity | No raw change |
| payment_control | Next category in sorted retained payment vocabulary, cyclically |
| transport_11 | Replace with Maybe Tomorrow Delivery 11; exclude rows already using it |
| transport_68 | Replace with Maybe Tomorrow Delivery 68; exclude rows already using it |
| transport_equivalent | For a nonselected retained baseline code, use the next nonselected retained code cyclically; exclude selected-code baselines |

These fixed transformations are not chosen by predicted benefit. Transport edits
are hypothetical substitutions, not certified business interventions. The
known-category/complete-fact sample and repeated customers limit interpretation;
purchase-level summaries do not establish independent experimental units.

Planned metrics: signed delta mean and 5th/50th/95th percentiles; mean/median
absolute delta; 25th/75th/95th absolute percentiles and maximum; directional
crossing counts/rate; unchanged-representation fraction; pair/exclusion counts;
and discrepancies for identity/payment/equivalence controls. All deltas are
percentage points. Empty arms report null statistics. Failed controls abort before
academic outputs are written. No accuracy, profit or causal uncertainty is estimated.

Read-only preflight (no predictions, directories or output files):

~~~powershell
.\webapp\.venv\Scripts\python.exe -B -m webapp.backend.scenarios preflight --output-dir webapp/artifacts/scenario_lab/phase4_seed42_v1
~~~

The following **future command requires separate explicit user approval**:

~~~powershell
.\webapp\.venv\Scripts\python.exe -B -m webapp.backend.scenarios study --output-dir webapp/artifacts/scenario_lab/phase4_seed42_v1
~~~

Only `manifest.json` and `summary.json` would be written, containing provenance
and aggregates. No identifying or pair-level purchase records are exported. The
destination must be a new child of webapp/artifacts/scenario_lab; outside paths
and existing files/directories are rejected. Exclusive directory/file creation
occurs after successful calculations and frozen model/state/hash checks. The
generated study directory is ignored by Git. No real study or final study-output
write has been executed.

Tests distinguish actual saved-model operational comparisons from read-only study
selection and a tiny synthetic writer fixture in pytest temporary storage. That
fixture is not a real-data study or academic finding. Classification/XAI browser
checks are user-reported; Scenario Lab DOM doubles do not replace manual review.

### Verified implementation and read-only preflight

The complete webapp suite passed **131 tests, no skips**: 91 prior tests plus 40
Scenario Lab cases. Actual-artifact tests cover both customer types, nullable/unseen
locked categories, payment/equivalence controls, selected transport changes,
direct/API equality, locked-history preservation and no fits/model mutation.
Explicit synthetic probability fixtures cover both inclusive threshold-crossing
directions. Frontend DOM doubles use actual response data to test frozen snapshots,
rendering, option/baseline edits during requests and model conflicts.

The suite reports 516 unsuppressed existing deprecation warnings (one Starlette/
HTTPX and 515 Timestamp.dayofweek occurrences). `pip check`, JavaScript syntax,
HTML/DOM bindings and documentation links passed. A separate live loopback Uvicorn
process returned 200 for options/comparisons, 409 for stale identity and 422 for
unconfirmed terms; existing servers were left untouched. With the declared test
purchase, identity/payment/equivalent-transport deltas were zero; changing Delivery
10 to Delivery 11 changed selected representation and probability. These are
synthetic-input integration checks, not results from the retrospective study.
All **383 protected file hashes**, including classifier and SHAP reference, match
preflight. No ML/configuration, Regression, dataset, notebook or historical result
changed. No dependencies were installed or changed in this phase.

The final read-only study preflight found:

| Item | Verified value |
| --- | --- |
| Only source | Project_data/train.csv, restricted to pre-2024 development purchases |
| Source SHA-256 | 93963c048b6be0da2b932714e938961c087db6aa6144903fbb3042bbdb37e5b5 |
| Development / eligible / selected | 5,634 / 4,960 / 300 |
| Category exclusions | 486 missing/nonretained original categories |
| Fact-validation exclusions | 188 invalid/incomplete purchase or history records |
| Eligible not sampled | 4,660 |
| Selected new / returning | 27 / 273 |
| Selected date range | 2015-07-12 through 2023-12-09 |
| Cohort fingerprint | 598828d5e4e608ede2306f6846b6a2bac2568f9e9b9b2e23a13ed7e584116df0 |
| Sample fingerprint | b0f73396c021ae926cd369b4ed39847fb49a0b87d1fe50c4c534defdc0ffb5a3 |
| Planned identity / payment pairs | 300 / 300 |
| Planned Delivery 11 / Delivery 68 pairs | 288 / 290; 12 / 10 no-op targets excluded |
| Planned equivalent-transport pairs | 278; 22 selected-code baselines excluded |
| Proposed output | webapp/artifacts/scenario_lab/phase4_seed42_v1, confirmed absent |

These are selection/eligibility counts, **not sensitivity results**. The preflight
did not predict scenarios or create output directories/files. The full study and
its manifest/summary writes require the user's separate approval checkpoint.

Regression comparisons await its own verified fitted conditional-output contract.
No estimator, target scale, inverse transform or combined rule is assumed. A
negative classification must not silently zero conditional spending. Regression,
Regression XAI and monetary scenarios remain outside Phase 4.

## Next action

Review this verification record and the local documentation/test commit. Review
artifact distribution separately; do not commit the binary by implication. Review
Scenario Lab in the browser and the read-only study preflight. Explicitly approve
the full study before its execution or any final research-output writes.
Regression, Regression XAI, LIME, monetary scenarios, combined spending and new
batch/terminal clients remain outside this phase. Stop for review.
