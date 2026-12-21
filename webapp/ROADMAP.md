# Customer Intelligence — persistent development roadmap

> **Historical roadmap:** the phases and stop boundaries below describe earlier checkpoints. Regression, combined inference and Regression SHAP are implemented; consult [webapp setup](README.md), the [Regression report](../docs/regression.md) and the [submission checklist](../docs/SUBMISSION_CHECKLIST.md) for current status.

This was the development reference across Codex sessions. Read with [README.md](README.md)
and the existing [defense guide](../docs/DEFENSE_GUIDE.md). At that checkpoint,
**Phase 5 Customer Explorer and coded Territory Intelligence were implemented on
`bruno-etai-webapp`.** The user reports successful Predictor, Classification XAI
and Scenario Lab manual browser testing; Customer Explorer browser review remains
separate. The Phase 4 study was subsequently approved, executed and accepted,
and its aggregate artifacts remain unchanged and ignored. The separately
approved final artifact was trained once and remains local, ignored and untracked.
See README for its identity, environment and verification record. This roadmap is
not authorization to retrain, distribute artifacts, integrate teammates' work or
start the next phase. The user moved Classification XAI, Scenario Lab and Customer Explorer ahead of Regression;
the phase ordering below follows that approval. Existing API phase=2/schema=1.0
fields remain stable for client compatibility; capabilities describe readiness.

## Architecture Decisions and Non-Negotiable Invariants

1. **One fitted ML implementation.** Website, future terminal single/batch clients,
   explainers and Scenario Lab call the same inference service, which delegates
   to existing fitted pipelines. No second preprocessing pipeline in Python or JS.
2. **Prediction never retrains.** No `fit`, `fit_transform`, selector fitting,
   training endpoint or automatic artifact regeneration in a prediction path.
3. **Row independence.** Other test/request rows must never supply history, donors,
   encodings or replacement statistics. A row predicted alone or in a batch must
   agree. Saved state is read-only across requests.
4. **No fabricated outputs.** Predictions/explanations must come from verified
   fitted models. Null/unavailable is different from zero. Examples are labelled
   fictional input, not fake users, scores, SHAP values or performance evidence.
5. **Explicit task coherence.** Classification probability, saved-threshold decision
   and conditional spending are different quantities. Do not zero conditional
   spend solely because a binary classifier is negative. The eventual combined
   rule needs team agreement, correct target units and explicit labelling. A
   probability-weighted estimate is not automatically a calibrated expectation.
6. **True model explanations.** Explain actual transformed selected inputs and the
   served function/scale. Do not present log-odds contributions as probability
   points, exponentiate contributions to obtain euros, or reuse importance from
   an unrelated historical model. Keep background/cohort/artifact provenance.
7. **Scenario sensitivity is not causality.** Restrict editable prediction-time
   attributes, lock history/context and enforce internal consistency. Scenario
   differences cannot establish an intervention's business effect.
8. **Respect parallel work.** No changes to colleagues' branches, configurations,
   methods or Regression code without explicit authorization. Coordinate semantic
   integration, not wholesale replacement of shared modules.
9. **Truthful capability states.** File presence does not mean ready. Successful
   health does not mean inference works. Missing artifacts or unsupported layouts
   must fail clearly; no silent model/profile fallback.
10. **Approved scope only.** Application changes stay in `webapp/`. The one separately
    approved final Classification joblib was provisioned without overwriting an
    artifact. ML configuration, other models, results, root requirements and historical notebooks are protected.
    Local commits are authorized; push/merge are not. Existing `bruno` stays intact.
11. **Known information only.** No future labels, retrospective aggregates or
    inference from a customer ID that the source cannot support. Unknown history
    and no history differ. All history must be available before the purchase.
12. **Small architecture.** Semantic HTML/CSS/vanilla ES modules, FastAPI/Pydantic,
    same-origin delivery. No framework migration, DB/auth/cloud/Docker by default.
    Public production exposure requires a separate design, not just another bind host.
13. **Stable, versioned boundaries.** UI labels → API envelope → Python raw-schema
    adapter → saved fitted transformations → output contract. Model details must
    not leak into unrelated frontend logic. Phase 1 future output types are a
    starting vocabulary, not a finalized Regression contract.
14. **No outcome overstatement.** Classification completed in PR #12 does not mean
    the complete application/Regression/XAI is done. Revisited 2024 comparisons
    remain exploratory. Public Kaggle scores remain reported evidence.

## Phase 1 — application foundation and Purchase Predictor

**Status:** historical foundation implemented in `413ae31`; API/static behavior is
retained. The current Phase 2 contract extends inputs/readiness without redesign.
Browser visual/runtime verification remains blocked by computer-use policy.

**Objectives:** sustainable HTTP/UI structure, validated envelopes, progressive
inputs, explicit availability and documentation for later sessions.

**Dependencies:** Python 3.11+, pinned web/test dependencies, local browser for
manual review. No ML data/model files are needed. Separate ignored environment.

**Deliverables:** `backend/{main,schemas,capabilities}.py`, semantic frontend,
API tests, isolated requirements, README and this roadmap. Navigation includes
Explainability/Scenario Lab as labelled plans, not finished controls. Customer
input covers all currently identified raw input groups through API-friendly names.

**Acceptance:** startup and static serving work; health/capabilities truthful;
valid requests return structured 503/null predictions; invalid envelopes return
422; labelled example supplies no history/outputs; no ML imports/training; only
webapp files added. Remaining manual review: desktop/mobile layout, keyboard
navigation, sample validation, field errors, offline/retry and unavailable states.

## Phase 2 — saved Classification integration

**Status:** real-artifact backend acceptance verified; manual Classification browser
testing subsequently passed as reported by the user. The approved finalists Logistic Regression artifact is provisioned
locally. Direct/API equivalence and saved-threshold decisions passed; no model was
substituted. Artifact distribution is not approved by this result.

**Objectives:** serve the company-recommended finalists Logistic Regression using
its actual saved preprocessing and threshold, with matching web/terminal/batch
semantics. No new model selection or training during HTTP requests.

**Entry dependencies/blockers:**

- Local artifact dependency is satisfied by the separately approved official
  delivery command: 6,469 eligible purchases, frozen finalists parameters and
  threshold 0.425. The artifact has 34 raw predictors and 38 selected predictors.
  Fresh clones still need trusted provisioning; the binary is not in Git.
- Actual schema/state/threshold inspection passed against the finalist profile
  (base Logistic C differs). Do not overwrite or refit the artifact automatically.
- Agree returning-customer snapshot/ledger provenance and observation time. Saved
  imputer history does not compute every rolling aggregate. Confirm cost/invoice
  fields are available at prediction time. Do not change old feature definitions.
- Validate identifier dtypes, dates, missing cells versus missing columns, new
  customer structural representation and schema completeness.

**Application deliverables implemented:** `backend/inference.py` with startup loading,
artifact identity/readiness checks, raw-row adapter and shared inference calls;
extend existing routes/schemas/frontend/tests. Add a terminal single/batch client
only when approved, using the same service; do not duplicate the Kaggle CLI or
create forwarding modules. Preserve existing `src.classification_delivery` commands.

**Acceptance tests:** probability equals direct `TaskPipeline.predict` on identical
inputs; decision uses `>=` saved threshold; known/new/unknown histories behave
according to the fitted contract; no labels/features leak; no fitting or artifact
writes; single/batch predictions agree; reordered requests retain identity/order;
missing/incompatible artifact yields structured failure, not another model; saved
state unchanged after requests; existing ML/results unchanged. No promise of
calibration or performance for later dates without evidence.

### Phase 2 checkpoint for the next session

- One trusted saved pipeline is initialized per application process, with strict
  finalist/profile/schema/state checks. Missing/corrupt/incompatible artifacts fail
  closed; the UI and health endpoint remain usable. No fallback model.
- Requests explicitly confirm prediction-time availability. Returning customers
  need a snapshot for the purchase date and the declared mandatory history facts;
  ID-only/unknown history is rejected. First-purchase facts match the verified
  source convention. Optional descriptors remain missing for saved preprocessing.
- The raw adapter, existing endpoint and frontend success/error rendering are
  implemented. The frontend displays the actual returned probability/decision/
  threshold and never supplies a separate classification threshold.
- Web requirements reuse unchanged root ML pins inside webapp/.venv. The old root
  environment remains unchanged; its NumPy/pandas differ from declared pins.
- Current verification: complete webapp suite **64 passed, no skips**. The four
  formerly skipped actual-artifact cases now pass for new/returning purchases and
  missing/unseen categories. Direct/API probabilities were exactly equal; saved
  threshold, column order, fit guards and state/file integrity passed. Unit doubles
  remain explicitly distinct from this evidence. See README for actual probabilities.
- The original Phase 1 import prohibition has become the correct Phase 2 invariant:
  inference imports are allowed, but initialization and HTTP requests never fit.
- Artifact preflight reconfirmed destination absence and matching data/config
  fingerprints immediately before the single approved run. The official command
  exited 0; only its intended permanent joblib was written. Size 319,772 bytes;
  SHA-256 28776a6845a2f5af06ef9ad2dc2028edf643aa6eda8c4ab079f8354a014bc5c7.
  Full command, parameters and dependency versions are recorded in README.
- All 986 historical Logistic Regression Kaggle labels and the in-memory CSV bytes
  matched the existing reference; zero differences. No CSV was written and no
  leaderboard score or historical development/2024 experiment was re-evaluated.
  Historical probability parity is unmeasurable from that binary reference.
- Mixed new/returning HTTP request sequences and valid same-kind distinct-row
  batches pass. A concatenated cross-kind raw batch promotes customer IDs to
  float64 and fails the unchanged history join. A real test records this existing
  limitation. No batch endpoint exists; any future mixed batch contract requires
  separate review rather than silent input repair or an unauthorized ML change.
- Live Uvicorn UI/static/health/capabilities and real prediction returned 200;
  invalid provenance returned 422. Actual response rendering passed a DOM-double
  check, not browser acceptance. Deprecation warnings remain documented.
- All 381 protected project-file hashes matched preflight. Existing branches,
  configuration, ML source, notebooks and historical results are unchanged.
- STOP after review. Another training run, artifact distribution/commit and later
  phases require separate approval. The existing destination must not be overwritten.
- No terminal/batch client, Regression, SHAP/LIME or Scenario Lab was added. Those
  remain separate later approvals. No source/config/result or visual redesign.

## Phase 3 — actual local/global Classification SHAP

**Status:** implemented using the actual final Logistic Regression and SHAP 0.54.1.
Reference generation and numerical tests passed; Classification XAI browser testing
subsequently passed as reported by the user. No training, model/configuration
change or historical-result overwrite.

**Method:** actual `shap.LinearExplainer` in the exact 38 selected transformed
features, with an explicit independent masker. The complete 5,634-row pre-2024
development cohort supplies reference means; default SHAP subsampling is disabled.
Startup recreates independent linear SHAP from those means, which preserves this
linear method exactly. An independent coefficient formula verifies every SHAP
value. Baseline plus SHAP reconstructs decision_function and sigmoid reconstructs
the authoritative probability within absolute tolerance 1e-10. Decisions retain
the saved threshold. Contributions are log-odds, never probability point effects.

**Deliverables:** `backend/explanations.py`, read-only classifier explanation
context, typed local/global DTOs, two routes, independent XAI capabilities, actual
SVG/list rendering and tests. Existing Predictor snapshots are kept in memory only;
edits/reset/new submissions invalidate them and stale HTTP responses. The XAI
page never explains an edited form under an older displayed prediction.

**Reference artifact:** `webapp/artifacts/classification_explanations.json`, 27,107
bytes, ignored/untracked. Explicit command:
`python -B -m webapp.backend.explanations prepare` using webapp/.venv. Exclusive
creation refuses existing paths. Reproduction for review uses a separately approved
absent `--output` path, never overwriting this artifact. See README for hashes,
reference identity, exact Windows command and full dependency/provenance record.
The JSON contains means and aggregate metadata only, not purchase records. Its
source/model/schema/mapping/version/cohort/baseline compatibility is checked once
at startup. Missing/incompatible metadata or SHAP leaves predictions usable.

**Global interpretation:** each group's signed contributions are summed per row
before absolute averaging. Reference purchases are weighted equally; frequent
customers have more weight. The final model was itself fitted on later eligible
data, so pre-2024 reference selection does not make these explanations an
independent performance evaluation. Correlated/derived predictors limit causal or
conditional interpretations. Historical Random Forest importance is not reused.

**Verification evidence:** reference SHAP/analytical maximum difference 0;
score reconstruction maximum residual 3.552713678800501e-15; probability maximum
residual 2.220446049250313e-16. Baseline 0.5640630502249984 log-odds, sigmoid
0.6373921294904769, explicitly not mean predicted probability. Actual-artifact
tests cover new/returning purchases, missing/unseen categories, global reproduction,
alignment, no fits/mutation and safe failure. Node DOM doubles use actual response
data but do not replace browser visual/runtime acceptance.

Final verification: **91 passed, no skips** across the full webapp suite, including
27 XAI cases. Dependency consistency, JS syntax, HTML/DOM bindings and documentation
links passed. A live Uvicorn smoke check confirmed actual new/returning local
explanations and global summaries (200), with invalid provenance rejected (422).
The occupied port 8000 and its process were left untouched. All 382 protected
project-file hashes, including the final model artifact, matched preflight.
Existing dependency/source deprecation warnings remain documented in README.

**Historical stop boundary:** review this phase. No Regression, Regression XAI, Scenario Lab,
new terminal/batch client, combined spending rule or overall visual redesign.
Generated model/reference distribution remains separate from source commits.

## Phase 4 — restricted Scenario Lab and sensitivity-study checkpoint

**Status:** comparison API/frontend, study execution and UX repair completed.
The original preflight checkpoint below was followed by separate execution approval
and acceptance. User-reported Scenario Lab browser testing passed. Do not rerun or
overwrite the accepted study; distinguish its in-sample descriptive results from
causal/generalization claims.

**Approved operations:** identity, payment-type change and transport-method change.
Exactly one typed categorical change; all monetary/history/identity/date/context
fields stay locked. Edits need a retained known original category and retained real
replacement, excluding Unknown/pooling/unseen choices. Explicit unchanged-terms
confirmation is supplied by the user, not independently verified commercial
feasibility. No monetary equations, fee rules or logistics availability are guessed.

**Architecture:** one `ClassificationScenarioService` in backend/scenarios.py,
sharing the existing classifier. GET `/api/scenarios/classification/options` binds
choices to its identity; POST `/api/scenarios/classification` revalidates the deep
copy and independently predicts both purchases. Return raw changes, exact selected
representation differences, signed percentage-point delta and saved-threshold
crossing direction. Model conflicts require a fresh prediction (409). Errors remain
sanitized. SHAP/reference unavailability does not disable valid comparisons.

**Frontend:** exact successful Predictor snapshot is cloned/frozen in memory, with
locked inputs shown. Baseline/option changes invalidate stale results and responses.
New categories require fresh terms confirmation. Actual results distinguish raw,
representation, probability and decision changes. No storage, optimization,
causal/retention/revenue claim, overall redesign or additional SHAP flow.

**Scientific controls:** payment has no surviving predictor/dependency in this
artifact and is a negative control. Only Delivery 11/68 have selected transport
indicators. Other retained transport codes can be representation-equivalent, so
raw changes may leave predictions unchanged. Existing customer concentration,
correlation and unverified joint support prevent causal interpretation.

**Study:** up to 300 pre-2024 development purchases with valid source facts and
retained payment/transport categories; seed 42, rank SHA256('42:<original ID>'),
unique stable IDs and no outcome/score/effect-based selection. Keep original
dates/history, using the existing pipeline directly one row at a time; do not
relax the operational prediction-period gate. Frozen final-model training overlaps
this cohort, so the intended results are in-sample descriptive sensitivity.

**Fixed arms:** identity; cyclic retained payment control; replacements to Delivery
11 and Delivery 68, excluding no-op targets; cyclic nonselected retained transport
replacement for nonselected-code baselines. No search for the best outcome.
Report signed/absolute delta distributions, directional crossing counts/rates,
unchanged-representation fraction, controls and actual pair/exclusion counts.

**Commands and protections:** read-only `python -B -m webapp.backend.scenarios
preflight` chooses and fingerprints the sample but never predicts or writes.
Full `study` execution required separate approval, which was subsequently granted.
The approved output is webapp/artifacts/scenario_lab/phase4_seed42_v1; absence was
verified before creation and it now exists. Only
aggregate manifest.json/summary.json are written, with exclusive directory/file
creation; no IDs, histories or pair-level records are exported. Source/model/cohort
hashes, sample rules, arms, versions, dates, counts and limitations are recorded.
See README for exact Windows commands and the final preflight findings.

**Historical stop boundary:** commit verified source locally, present the read-only preflight,
then request explicit approval before the full study/final output writes. Do not
begin Regression, Regression XAI, monetary scenarios or visual redesign.

**Verified handoff:** full webapp suite 131 passed, no skips (40 new scenario
cases); actual saved-model/direct/API equivalence and state integrity passed.
Live loopback options/comparison returned 200, stale identities 409, unconfirmed
terms 422. JS syntax, dependency consistency and HTML/document links passed.
All 383 protected hashes, including classifier and SHAP reference, are unchanged.
Scenario browser acceptance remains manual; prior Classification/XAI browser
success is user-reported. No dependency or protected source change.

**Read-only study preflight:** 5,634 source development purchases; 4,960 eligible;
486 category exclusions and 188 invalid/incomplete-fact exclusions. Seed-42 sample
is 300 (27 new/273 returning), dated 2015-07-12 to 2023-12-09. Planned pairs:
identity/payment 300 each, Delivery 11 288, Delivery 68 290, equivalence 278.
No scores/effects were calculated. Source/cohort/sample fingerprints and exact
commands are in README. Proposed webapp/artifacts/scenario_lab/phase4_seed42_v1
was absent at that checkpoint. After separate approval, aggregate manifest.json and
summary.json were written there and accepted. No customer-level records were exported.

**Accepted execution:** 1,456 valid comparisons. Identity/payment/equivalence
controls had zero discrepancies and unchanged representations. Delivery 11 mean
signed change +0.0905655257242962 percentage points with one negative-to-positive
crossing; Delivery 68 -0.48746759395395195 with two positive-to-negative crossings.
Full metrics, fingerprints and accepted output hashes are recorded in README and
the original ignored JSON. No rerun occurred in Phase 5. The preflight test was
isolated from the production path in cf63d12; Scenario Lab readiness/suggestions
were repaired in cac7df2 (134 passing tests). Neither altered study methodology.

## Phase 5 — Customer Explorer and coded Territory Intelligence

**Status:** read-only directory integrated with existing FastAPI/vanilla UI. No
database, map, dependency, model/pipeline change or history reconstruction.

**Source:** actual clientes.csv schema verified before changes. 1,143 unique IDs;
37 represented commercial regions and 114 missing-region customers, distinct from
11 coded countries. IDs are strings for lookup (leading zeros preserved). Company
names are not unique keys. All UI counts are computed from the loaded source.
No coordinates or real geographic correspondence exist. The source snapshot date
is unknown; registration year is not tenure or a verified historical profile.

**Architecture:** backend/customers.py uses stdlib CSV, validates exact schema,
unique IDs and record/year formats, loads once and returns allowlisted copies.
Routes: GET /api/customers, /api/customers/territories and /api/customers/{id}.
Exact numeric ID / case-insensitive literal partial-name search, intersecting
commercial-region or missing-region filters, stable bounded pagination. Empty
unfiltered search returns no catalogue dump. Unknown IDs return 404, invalid source
503 without disabling model services. Profiles exclude address/street/postal-code
and empty customer_type. No transaction/model access in this service.

**Territories:** catalogue customer counts only, one ID per row; denominator is all
customers including missing commercial_region. Accessible categorical bars/list
filter search, with explicit coded-label notes. No regional outcomes, spending,
predictions, real boundaries or coordinates are implied.

**Handoff:** user selects a verified profile and explicitly declares first/returning
purchase. Opening Predictor resets prior inputs/history/results. Returning mode
fills only ID and requires the original validated snapshot; first-purchase ID/name
remain UI context, not a model identity. No catalogue fields enter the fitted 34
predictors. New/unknown standalone workflows remain. Search/profile/handoff use
versioned abortable in-memory state, never browser storage or automatic prediction.

**Future Fictional Territory Atlas:** optional separate synthetic/demo namespace
after mandatory integrations. No arbitrary coordinates tied to actual IDs, no
invented mapping between fictional shapes and real counts, and no synthetic
geography entering prediction. No mapping package or map is added in Phase 5.

**Stop boundary:** verify, commit only approved app source/tests/docs locally and
wait for review. Regression and Regression XAI remain mandatory priorities requiring
teammates' finalized artifacts/contracts and explicit integration approval. Final
deployment, clean-clone artifact provisioning and visual polish remain separate.

**Verified handoff:** full suite 158 passed, no skips (24 new catalogue/frontend
cases); actual CSV counts/lookup and live API integration passed. Prediction, SHAP
and Scenario Lab remain operational; a selected returning ID without history is
still rejected. Source hashes show no dataset/model/SHAP/study/config/ML changes;
no new artifact or dependency. Customer Explorer manual browser acceptance remains
open. Restart the backend after updating code to expose the new routes.

## Phase 6 — Regression and coherent combined predictions

**Status:** pending teammates' finalized contract/artifact and explicit approval.

**Objectives:** predict conditional next-90-day spending and communicate its
relationship with Classification accurately. Support terminal/batch combined
prediction as required by the final project brief.

**Dependencies:** teammates' selected model and saved preprocessing; euro/log
transformation and inverse contract; treatment of nonnegative clipping; training
and inference population definitions; agreed input schema and terminal training
entry point. `TaskPipeline` infrastructure is not proof of final Regression delivery.

**Expected deliverables:** extend shared inference adapter, output types, status,
UI labels and terminal/batch workflow. Add integration tests for the actual final
artifact and written combination rule. Coordinate old imports in active branches
(`feature_engineering`, `tuning_validation`, `tuning_cache`, moved runners), as
documented in [REFACTOR_HANDOFF](../docs/REFACTOR_HANDOFF.md).

**Acceptance:** outputs match teammates' reference path including inverse
transformation/clipping; conditional estimate is not presented as unconditional;
probability/decision/spend are not contradictory due to hidden gating; missing
Regression does not break valid Classification; new/returning and batch invariance
tested; Classification unchanged. Do not merge colleagues' branches implicitly.

## Phase 7 — Regression XAI and consolidated explanation views

**Status:** Regression XAI not started; Classification local/global SHAP is supplied
by Phase 3. Do not infer Regression readiness from working Classification SHAP.

**Objectives:** all four views (local/global × Classification/Regression) explain
the actual served models, using commercial labels and correct scales.

**Dependencies:** ready model artifacts; versioned, legitimate reference/background
data/cohort; transformed-feature provenance; compatibility and latency evaluation.
Classification uses LinearExplainer with additive log-odds, as verified in Phase 3.
Regression method depends on the real estimator and
wrappers. TreeExplainer cannot be assumed compatible with arbitrary custom objects.
Model-agnostic methods must explain the actual served function when transforms
or clipping change its output. SHAP/LIME is post-hoc, not retraining the predictor.

**Expected deliverables:** extend the existing cohesive explanation module only
after inspecting the final Regression artifact and output contract. Add dedicated
real-artifact tests, reference provenance and local/global views. Pick an actual
supported method rather than assuming a tree or linear regressor. Do not install
LIME without a demonstrated need. Record artifact/background hash, method, seed
where relevant and output units. Do not retrofit Classification-only assumptions.

**Acceptance:** local baseline + contributions reconstruct the stated model output
within a documented tolerance; grouped attributions preserve sums; global means
state the cohort/scale; no invented narratives or causal claims; transformed names
match exactly; inverse transforms not applied to contributions naively; stability
and runtime checked; no request-driven background learning; unavailable states stay
honest; no use of holdout outcomes to select pleasing explanations.

## Phase 8 — end-to-end testing and final reproducibility

**Status:** not started beyond Phase 1 checks.

**Objectives:** reproducible demonstration from a clone, with all approved tasks
available and evidence accurately recorded.

**Dependencies:** finalized artifacts and provenance, installation/environment
compatibility, coordinated Regression integration, approved combined rule and XAI
background, tested scenario constraints. Obtain/verify the official statement.

**Expected deliverables:** Windows and useful cross-platform commands, end-to-end
tests, documented training and saved-model terminal/batch inference, browser manual
matrix, complete model/task metadata, expanded user/defense docs. Store new app
artifacts separately from historical experiments; never overwrite existing results.

**Acceptance:** clean-clone startup; trusted model provisioning; no training on
startup/requests; terminal/web/batch parity; new/returning customer flows; four
explanation views validated; scenario study reproducible; desktop/mobile/keyboard
and offline/error states verified; protected-file integrity; truthful remaining
limits; no implication that serving a model establishes unbiased model performance.
Any production hosting/security work remains a separately approved scope.

## Checklist for the next Codex session

1. Read this roadmap and README; inspect current branch/status before edits.
2. Confirm which phase the user approved. Stop at its acceptance boundary.
3. Preserve the existing `bruno` branch and modelling branches. Do not create
   `bruno/etai-webapp` while the `bruno` ref exists. Work on `bruno-etai-webapp`.
4. Check existing artifacts and interfaces rather than assuming anything is ready.
5. Do not infer no history from missing history. Do not infer availability from a
   model filename, or readiness from a healthy API.
6. Run focused tests, report unexecuted/browser checks explicitly and update only
   approved documentation with actual results.
7. Commit only intended application files. Never commit `.venv`, caches or model
   binaries; do not push/merge without explicit permission.


## Phase 6 ? controlled workflow and terminology cleanup

Implemented customer-history ownership independent of catalogue context, clearing
history on genuine identity/mode changes while retaining it for equivalent trimmed
IDs. Existing request-version and abort protections remain in use. The catalogue
context banner spans the Predictor grid; no visual redesign was introduced.
Visible labels distinguish repeat-purchase probability, decision threshold,
purchase-history snapshots, catalogue profiles, SHAP log-odds and scenario
probability changes in percentage points. Regression/XAI remain unavailable.

See the README's **Phase 6: local validation and clean-clone limitations** for the
verified Python 3.14.5 environment, artifact hashes, Node prerequisite, test
acceptance requirements and regeneration safeguards. Historical Phase 1 Python
3.11+ guidance does not establish current saved-reference compatibility.
The current Windows CRLF training-file hash differs from Git's LF blob despite
identical parsed data; exact-version/raw-byte SHAP validation remains unchanged.
The local application is validated, but clean-clone artifact provisioning and
macOS compatibility remain unresolved. No artifact distribution, regeneration,
fingerprint change, model/configuration change or Regression implementation was
included. Accepted Phase 4 results remain intact.

Customer Explorer and the identity/handoff/layout changes require manual browser
acceptance in addition to DOM-double tests. Future Regression integration must
verify its real input schema, conditioning target, output units/transforms and
independent task states. No negative Classification decision should silently
become a zero conditional-spend prediction. Final visual design remains separate.

Phase 6 verification: **160 passed, no skips** in the full webapp suite; 545
existing dependency deprecation warnings remain unsuppressed. Both JavaScript
syntax checks, `pip check` and `git diff --check` passed. Actual startup reports
Classification/local-global SHAP/Scenario Lab/Customer Explorer available,
Logistic Regression threshold 0.425, and Regression/XAI not implemented.
All 321 protected non-webapp tracked files and model/research artifacts match
preflight hashes. No ML source, dataset, configuration or accepted output changed.


## Phase 7A ? reproducibility foundations

Implemented a reviewed format-1 artifact manifest and standard-library read-only
preflight (`python -B -m webapp.preflight`, optional `--json`). It checks exact
Python/direct dependency versions, safe paths, required/optional file status,
hashes/sizes, source fingerprints and Classification/reference metadata coherence.
It never deserializes joblib, trains, downloads, repairs or generates artifacts.
Missing optional research outputs warn; present corrupt files fail integrity checks.
Model loading and scientific acceptance remain the existing integration suite's job.

The targeted `Project_data/train.csv text eol=crlf` rule was approved conditionally
and applied only after disposable Git checkout verification under three LF/CRLF
settings produced the accepted raw SHA-256 and unchanged parsed CSV/blob content.
No active dataset was rewritten; SHAP fingerprint format and accepted files remain
unchanged. This is Git-semantics evidence on Windows, not macOS runtime acceptance.
README setup instructions now distinguish source-only checks from provisioned
acceptance, trust requirements, version constraints and remaining distribution gaps.

Official requirements include terminal delivery for both tasks, saved prediction
without retraining, a single-purchase interface, local/global explanations and
reproducible execution. Regression delivery/verified transformations/XAI and combined
terminal behavior remain incomplete; no complete-compliance claim is made.

Phase 7B still requires separate decisions/approval for trusted artifact distribution
and privacy review, any CLI output/overwrite safeguards, clean Windows/macOS setup
execution, final Regression delivery and eventual ZIP packaging. No binary/model,
reference or research JSON is committed by Phase 7A. No CLI writer, ML algorithm,
configuration, historical submission, teammate branch or experimental result changed.

Phase 7A acceptance: **195 passed, no skips** in the complete webapp suite,
including 35 new preflight cases and existing real Classification/SHAP/scenario
checks. The 545 existing dependency deprecation warnings remain unsuppressed.
Real local preflight returned PASS with no errors/warnings; all five source files
and all four accepted artifacts matched. JavaScript syntax, dependency consistency
and diff checks passed. Model/reference/study/data/ML integrity is unchanged.
No macOS installation, clean-clone dependency install, artifact generation,
packaging, publication or CLI writer modification was performed.
