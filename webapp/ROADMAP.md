# Customer Intelligence — persistent development roadmap

This is the development reference across Codex sessions. Read with [README.md](README.md)
and the existing [defense guide](../docs/DEFENSE_GUIDE.md). Current implementation:
**Phase 3 actual local/global Classification SHAP is implemented on
`bruno-etai-webapp` on 12 December 2026; manual browser acceptance remains outstanding.** The separately
approved final artifact was trained once and remains local, ignored and untracked.
See README for its identity, environment and verification record. This roadmap is
not authorization to retrain, distribute artifacts, integrate teammates' work or
start the next phase. The user moved Classification XAI ahead of Regression;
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

**Status:** real-artifact backend acceptance verified; manual browser acceptance
outstanding. The approved finalists Logistic Regression artifact is provisioned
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
Reference generation and numerical tests passed; visual browser acceptance remains
manual. No training, model/configuration change or historical-result overwrite.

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

**Stop boundary:** review this phase. No Regression, Regression XAI, Scenario Lab,
new terminal/batch client, combined spending rule or overall visual redesign.
Generated model/reference distribution remains separate from source commits.

## Phase 4 — Regression and coherent combined predictions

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

## Phase 5 — Regression XAI and consolidated explanation views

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

## Phase 6 — Scenario Lab and sensitivity study

**Status:** not started; navigation is informational only.

**Objectives:** meaningful, reproducible creative component comparing original and
valid alternative purchases using the shared inference service.

**Dependencies:** working inference; approved editable prediction-time attributes;
validated accounting/attribute dependencies; fixed historical context. A first
study may compare legitimate payment alternatives. Discounts/amount sliders must
wait for verified gross/net/tax/discount relationships, not invented formulas.

**Expected deliverables:** side-by-side baseline/scenario UI, validated override
schema, comparisons/deltas and threshold-crossing display, small reproducible
study definition with actual findings only after execution. Extend existing files
unless a cohesive scenario module becomes justified; no optimization framework.

**Acceptance:** unchanged scenario reproduces baseline; context/history immutable;
only approved attributes editable; dependent values consistent; out-of-support
inputs handled explicitly; same artifacts/threshold used; batch composition cannot
change outcomes; delta units correct (percentage points versus relative percent);
no sensitivity presented as causal uplift, guaranteed retention or profit.

## Phase 7 — end-to-end testing and final reproducibility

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
