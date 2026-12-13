# ETAI submission readiness

Deadline supplied by the team: **22 December 2026, 18:00 Europe/Lisbon**.
This is a release checklist, not a claim that the project is finished.

## Requirement authority and status meanings

The original project PDF is not available in the inspected repository. The
official requirements identified below come from the team's supplied summary:
terminal delivery for both tasks, prediction without retraining, a single-purchase
interface, local/global explanations and reproducible execution. Batch/creative,
platform and packaging items are included from the team's requested checklist;
verify their exact assessment rules against the PDF before submission. This cannot
certify that every rule in the missing statement has been captured.

- **Verified:** supported by stated executed evidence, with its platform/scope.
- **Implemented but not independently verified:** code/instructions exist, but the
  relevant fresh execution or manual acceptance has not been completed.
- **Pending Regression:** requires the final verified team delivery.
- **Pending packaging:** cannot close until the reviewed delivery is assembled and checked.
- **Blocked:** requires missing authority, permission, platform access or publication approval.

## Requirement matrix

| Requirement | Status | Evidence / remaining gate |
|---|---|---|
| Classification terminal training | Implemented but not independently verified | Final local provisioning was previously completed; Phase 7B.2 checked parser/early refusal with fitting prohibited. A full fresh training reproduction was deliberately not run. |
| Classification saved-model prediction, no retraining | Verified | Phase 7B.2 clean Windows checkout: actual CLI, 986 labels matching historical LR CSV, no-clobber repeat. Existing scientific tests prohibit fitting and check immutability. |
| Classification CSV schema/order | Verified | `ID,repeat_purchase_90d`, sample-ID order, saved threshold 0.425. Probabilities remain a distinct API output. |
| Regression terminal training/save/load | Pending Regression | No final delivery CLI/artifact verified on this branch. Temporal evaluation is not final delivery. |
| Regression batch schema | Pending Regression | Must receive target, units, conditioning, transforms, missing/not-run representation and ID/order contract. Do not invent columns. |
| Combined prediction CLI/schema | Pending Regression | Classification-only Kaggle output does not satisfy a combined workflow. Agree gating/combined rules explicitly. |
| Single-purchase Classification API | Verified | Clean Windows live HTTP: declared first/returning fixtures, saved threshold, direct/original equivalence. |
| New/returning history contract | Verified | Automated mapping, required facts, dated snapshots, first-purchase structure and stale-state tests. No ID-only reconstruction. |
| Interactive single-purchase browser flow | Implemented but not independently verified | Prior Predictor/XAI/scenario checks include user reports; Phase 7B.2 browser host was unavailable. Customer Explorer handoff and latest full workflow still need observed browser acceptance. |
| Classification local/global explainability | Verified | Actual model SHAP reconstruction; 38 transformed predictors, 33 groups, 5,634-row reference; clean Windows HTTP checks. Browser display acceptance remains separate. |
| Regression local/global explainability | Pending Regression | Final estimator/transform/schema and scientifically appropriate explainer/reference required. |
| Creative implementation | Verified | Scenario Lab controls/accepted sensitivity study, read-only Customer Explorer and coded territories implemented and tested. This is implementation evidence, not assessment approval. |
| Creative-component assessment compliance | Blocked | Confirm exact original-statement requirements and obtain academic review; coded territories are not real coordinates. |
| Manifest/preflight | Verified | Format-1 trusted hashes and metadata; clean Windows provisioned preflight passed. No joblib loading or repair in preflight. |
| Readme/dependencies/Windows setup | Verified | New Python 3.14.5 venv installed unchanged requirements; all 99 versions matched original; pip check passed. This is the Phase 7B.2 commit's evidence, not a new clean install of later changes. |
| macOS instructions | Implemented but not independently verified | Commands documented; wheels alone do not establish native import, inference or SHAP compatibility. |
| macOS runtime acceptance | Blocked | No macOS execution environment tested. |
| Model/data redistribution permission | Blocked | Model retains 6,469 customer/date/category rows for 607 IDs. Permission and intended recipients need human confirmation. |
| Trusted bundle/source-only distinction | Verified | Source-only clone lacks ignored model/reference; provisioning was explicitly performed for clean acceptance. |
| Final ZIP structure/content/hash verification | Pending packaging | Proposed structure below; no ZIP or distribution folder created. Check extracted bytes, not just Git blob hashes. |
| GitHub delivery branch | Blocked | Read-only `git ls-remote origin refs/heads/bruno-etai-webapp` on 13 December 2026 returned no advertised branch. Local work is not proof of remote publication; pushing needs approval. Other branches were not queried. |
| Complete official submission compliance | Blocked | Original statement, Regression/terminal delivery, permissions and final release acceptance remain open. |

## Evidence and maintained verification

Phase 7B.2 at commit `6ccacb1` used a separate local clone and a NEW Windows
Python 3.14.5 environment: **217 tests, no skips**, 19 live HTTP/static checks,
preflight PASS, exact first/returning probability equivalence. It did not retrain,
test macOS, observe browser interaction or reproduce all historical experiment
scores. Its temporary logs are useful evidence but are not a setup dependency.

Maintained commands from the repository root, using the approved environment:

```text
python -B -m webapp.preflight
python -B -m webapp.submission_check
python -B -m webapp.submission_check --json
python -B -m pytest -q -p no:cacheprovider webapp/tests tests/test_classification_delivery.py
```

Use the explicit `webapp/.venv/Scripts/python.exe` on Windows or
`webapp/.venv/bin/python` on macOS/Linux unless that environment is activated.
The maintained `test_live_acceptance.py` promotes the temporary harness's actual
localhost/API/static checks into pytest. It reserves a free socket, uses existing
declared synthetic fixtures, verifies hashes before model startup, and stops its
own servers. Existing delivery, preflight and API tests already cover CLI outputs,
no-clobber, artifact identity and unavailable states; these are reused rather than
duplicated. No test depends on Phase 7B.2's temporary directory or recorded JSON.
HTTP and Node DOM doubles do not establish visual/browser acceptance.

## Proposed bundle and allowlist

```text
ETAI_Group13/
  README.md, requirements.txt, config.yaml, .gitattributes, .gitignore
  Project_data/{train.csv,test.csv,clientes.csv,sample_submission.csv}
  src/, experiments/, tests/, docs/, notebooks/, results/    [tracked files only]
  models/classification_finalists_logistic_regression.joblib [explicit manifest]
  webapp/{backend/,frontend/,tests/,README.md,ROADMAP.md,requirements.txt,
          artifact_manifest.json,preflight.py,submission_allowlist.json,
          submission_check.py}
  webapp/artifacts/classification_explanations.json          [explicit manifest]
  webapp/artifacts/scenario_lab/phase4_seed42_v1/*.json       [two manifest files, optional]
  [verified Regression additions only after separate integration review]
```

`webapp/submission_allowlist.json` defines permitted source files/directories and
exclusions. `submission_check` inventories only tracked regular source files and
the exact generated files in the reviewed artifact manifest. Unknown tracked
top-level paths, non-regular entries, unsafe paths and missing required tracked
datasets fail verification. Untracked files are not recursively discovered.
Excluded tracked paths are reported for review; do not assume exclusion repairs
past publication of secrets. Dirty tracked source is reported separately and must
be committed/reviewed before any final package. A successful inventory is NEVER
distribution permission or complete-submission approval.

Exclude `.git`, all virtual environments, caches/bytecode, `data/cache`, notebook
checkpoints, secrets/environment files, temporary outputs, acceptance logs,
node_modules and ZIPs. Do not sweep arbitrary `models/` or `webapp/artifacts/`
contents into the bundle. Keep the existing tracked scientific results and code;
there is no deletion/consolidation of experiments in this phase.

## Privacy and release gates (human confirmation required)

- [ ] Confirm institutional/dataset permission for source CSVs and fitted donor history.
- [ ] Record approved recipients/channel; public GitHub publication is a separate decision.
- [ ] Explain that the joblib contains IDs, dates and category history, not coefficients only.
- [ ] Do not strip/hash fitted history without a separately reviewed behavioral change.
- [ ] Distribute reviewed source/manifest together; a hash does not authenticate an untrusted manifest.
- [ ] Match every artifact hash/size before deserialization; never download/repair automatically.
- [ ] Add Regression only after the [team handoff checklist](REGRESSION_HANDOFF.md).
- [ ] Re-run preflight, maintained tests and observed browser acceptance on the release commit.
- [ ] Verify `Project_data/train.csv` has accepted CRLF raw SHA-256 after extraction.
- [ ] Recheck extracted source/artifact inventory and excluded files; source archives omit ignored artifacts.
- [ ] Confirm official filename, file-size limit, platform and final upload requirements from the PDF.
- [ ] Obtain explicit packaging/distribution/push approval before those actions.

The checker does not copy files, build a ZIP, regenerate anything, load joblib or
change Git state. It uses Git without optional locks. Do not extend the allowlist
to capture unknown Regression files automatically; verify their contract, hashes,
dependencies and privacy first, then approve exact entries.


## Phase 7B.3 verification record

The full current local webapp and Classification CLI suites passed **233 tests,
no skips**, in 110.26 seconds (575 existing dependency deprecation warnings).
This adds seven packaging-dry-run tests and nine live localhost acceptance cases
to the previously verified 217 tests. Preflight, pip check, JavaScript syntax and
diff checks passed. Live acceptance uses owned temporary sockets/servers and no
external service or copied acceptance-record dependency. All existing model,
reference, study, dataset, configuration, historical-result and ML-source hashes
remain unchanged. No ZIP, distribution folder, copied model bundle or speculative
Regression implementation was created. Final dry-run candidates are metadata only;
permissions, actual browser/macOS acceptance and Regression gates remain open.
