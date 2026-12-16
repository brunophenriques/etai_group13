# Submission checklist: current integrated checkpoint

The authoritative [requirements audit](REQUIREMENTS_AUDIT.md) links the original seven-page project statement to code, saved evidence and outstanding actions. The final deliverables are `Group13_ETAI_2627.zip`, a final GitHub link and a Kaggle submission matching the pipeline (official PDF pp.4-6). Deadline: 22 December 2026 at 18:00; confirm course timezone. The PDF says results absent from the submitted ZIP or repository are not considered and every member may be questioned on any code.

The [release content review](RELEASE_CONTENT_REVIEW.md) and its file-by-file [proposed manifest](RELEASE_MANIFEST.json) classify the current inventory, privacy decisions and platform instructions. The manifest is a review snapshot, not an authorized bundle.

## Related Source Files

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [preflight.py](../webapp/preflight.py) | Check required artifacts | `check` |
| [classification_delivery.py](../src/classification_delivery.py) | Saved classifier delivery | `train_classifier`, `write_submission` |
| [test_combined.py](../webapp/tests/test_combined.py) | Test combined predictions | `test_gate_boundary_and_unavailable` |

## Release blockers

- **Submission inventory:** the updated allowlist explicitly includes the Regression profile, portable aggregate evidence and two exact private Regression artifacts. A local read-only inventory reports four matching runtime hashes; it does not authorize distribution or replace extracted-bundle testing. The pre-existing Classification inventory still includes tracked historical `results/`, including row-level prediction and submission CSVs: every historical result is marked for human distribution review, not approved for release.
- **Scientific evidence:** the [portable aggregate set](../scientific_evidence/regression/README.md) includes original source fingerprints, corrected outer-fold summaries and the Phase 8J/9H records. Full originals remain in the audit worktree; review the derived subset and permissions before release.
- **Historical log transform:** restored to match the reviewed `log_clipped` fit/inverse/range behavior and checked with focused synthetic tests. The full historical comparison has not been rerun.
- **Privacy:** agree rights and recipients for training data, fitted models and SHAP references; fitted state includes historical customer information and aggregate reference information. The statement of hashes does not authorize distribution.
- **External clone:** source-only Git excludes four needed private artifacts. Verify trusted provisioning and exact versions on a clean Windows and a clean macOS machine, then test the final extracted bundle. No macOS execution has been established.
- **Kaggle and GitHub:** `results/kaggle_submission_finalists_logistic_regression.csv` is the available candidate matching the integrated Logistic model: 986 IDs/decisions agree with the preserved baseline and the untracked Phase 9C combined verification CSV. The Classification report separately recommends CatBoost for Kaggle based on recorded public scores, while the app uses Logistic. The group must choose the actual final Kaggle submission and confirm its account receipt, pipeline/artifact match, GitHub destination and permissions. Do not equate a CSV with a live submission receipt.
- **Configuration:** assess whether hard-coded model identities, approved alpha/grid, threshold and reference cohort, together with separate frozen profiles, meet the PDF's requirement that choices be configurable without editing code.
- **Academic references:** verify external claims and cite appropriate peer-reviewed sources. Do not cite an LLM; remove or substantiate claims whose source cannot be established. Test labels are unavailable, so no final competition-test Regression RMSE/MAE/R2 can be claimed.

## Current local checks

The Phase 10A starting integration commit is `c2d35e555d0eb473c563888c5331899b301ae876`. Prior Phase 9H reported 320 passing tests and verified unchanged 986 Classification probabilities/decisions, Regression predictions and both SHAP implementations. Phase 9G/9H headless Edge acceptance included new/returning users, Scenario Lab, Customer Explorer, SHAP and a mobile viewport. Phase 10A ran only focused synthetic tests and bounded read-only diagnostics; it did not rerun the full suite, browser suite, accepted-model fitting or full-data predictions.

The approved Regression candidate uses alpha 100. Phase 9H reproduced its 34-feature schema, fitted state, coefficients and predictions exactly on the checked inputs; binary serialization was not identical. See [Regression](regression.md). No 2024 holdout was rerun and no new test score was created.

## Read-only and user-run checks

From the integration repository in Windows PowerShell, with the approved locally provisioned web environment:

```powershell
$py = '.\webapp\.venv\Scripts\python.exe'
& $py -B -m webapp.preflight --json
& $py -B -m webapp.submission_check --json
```

Preflight does not validate the Regression SHAP reference; check `/api/capabilities` after app startup. The inventory separately reports `combined_ready`, `regression_explanations_ready` and `full_runtime_ready`; these are local hash/metadata checks, not distribution approval or a clean-clone execution. If the team chooses a later comprehensive verification, run the following in a prepared environment and share failures for diagnosis; this documentation phase does not authorize or execute it:

```powershell
& $py -B -m pytest webapp/tests tests/test_classification_delivery.py tests/test_feature_selection.py tests/test_pipeline_integration.py tests/test_regression_protocol.py tests/test_regression_temporal_isolation.py tests/test_regression_rfecv.py tests/test_regression_training_readiness.py -q
```

Some tests generate temporary outputs and synthetic fits; review any expensive test selection and permissions before running. For UI startup and optional browser acceptance see [webapp setup](../webapp/README.md); the browser script needs the untracked local `phase9b_baseline.json`, a specific Edge installation and provisioned artifacts. It is not a portable proof for a source-only clone.

## Packaging review after blockers are resolved

Include the code and relevant experiment evidence permitted by the assignment, `config.yaml`, requirements and reviewed runtime artifacts if distribution is lawful. Confirm the final chosen Classification submission is reproduced by the saved pipeline, combined CSV schema and null gating, required supporting evidence, checksums and clean extracted-clone instructions. Check the exact ZIP name, final GitHub link and Kaggle receipt. Do not create the ZIP, publish or push as part of this audit.
