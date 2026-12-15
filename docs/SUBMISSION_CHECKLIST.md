# Submission checklist: current integrated checkpoint

The authoritative [requirements audit](REQUIREMENTS_AUDIT.md) links the original seven-page project statement to code, saved evidence and outstanding actions. The final deliverables are `Group13_ETAI_2627.zip`, a final GitHub link and a Kaggle submission matching the pipeline (official PDF pp.4-6). Deadline: 22 December 2026 at 18:00; confirm course timezone. The PDF says results absent from the submitted ZIP or repository are not considered and every member may be questioned on any code.

## Release blockers

- **Submission inventory:** the actual read-only `webapp.submission_check --json` failed because tracked `regression_training.yaml` is outside the old allowlist. That policy also predates the Regression model/reference. A later authorized implementation must fix and test the policy without relaxing hash checks; do not treat this inventory as a complete package.
- **Historical evaluation defect:** `regression_training.yaml` requests `log_clipped`, but the integrated transformation factory rejects it. Restore and verify this path in an authorized code phase before claiming the historical comparison is reproducible. The approved EUR candidate is a separate path.
- **Evidence:** Phase 8 Regression correction, multi-model and final selection evidence is mostly in an untracked sibling audit worktree, outside the deliverable. Review [the index](SCIENTIFIC_EVIDENCE.md), permissions and a portable inclusion path. Preserve originals.
- **Privacy:** agree rights and recipients for training data, fitted models and SHAP references; fitted state includes historical customer information and aggregate reference information. The statement of hashes does not authorize distribution.
- **External clone:** source-only Git excludes four needed private artifacts. Verify trusted provisioning and exact versions on a clean Windows and a clean macOS machine, then test the final extracted bundle. No macOS execution has been established.
- **Kaggle and GitHub:** a tracked 986-row Logistic CSV matches the saved local baseline, and scores are recorded historically; the current accepted group submission, final intended CSV, remote publication and ownership still need confirmation. Do not equate a CSV with a live submission receipt.
- **Configuration:** assess whether hard-coded model identities, approved alpha/grid, threshold and reference cohort, together with separate frozen profiles, meet the PDF's requirement that choices be configurable without editing code.
- **Academic references:** verify external claims and cite appropriate peer-reviewed sources. Do not cite an LLM; remove or substantiate claims whose source cannot be established. Test labels are unavailable, so no final competition-test Regression RMSE/MAE/R2 can be claimed.

## Current local checks

The starting integration commit for this documentation audit is `31ada08df35d8460e9d12a11dc2eb541d0683281`. Prior Phase 9H reported 320 passing tests and verified unchanged 986 Classification probabilities/decisions, Regression predictions and both SHAP implementations. Phase 9G/9H headless Edge acceptance included new/returning users, Scenario Lab, Customer Explorer, SHAP and a mobile viewport. This documentation audit did not rerun the full suite, browser suite, fitting or predictions.

The approved Regression candidate uses alpha 100. Phase 9H reproduced its 34-feature schema, fitted state, coefficients and predictions exactly on the checked inputs; binary serialization was not identical. See [Regression](regression.md). No 2024 holdout was rerun and no new test score was created.

## Read-only and user-run checks

From the integration repository in Windows PowerShell, with the approved locally provisioned web environment:

```powershell
$py = '.\webapp\.venv\Scripts\python.exe'
& $py -B -m webapp.preflight --json
& $py -B -m webapp.submission_check --json
```

Preflight does not validate the Regression SHAP reference; check `/api/capabilities` after app startup. The inventory is expected to report the known allowlist error until separately fixed. If the team chooses a later comprehensive verification, run the following in a prepared environment and share failures for diagnosis; this documentation phase does not authorize or execute it:

```powershell
& $py -B -m pytest webapp/tests tests/test_classification_delivery.py tests/test_feature_selection.py tests/test_pipeline_integration.py tests/test_regression_protocol.py tests/test_regression_temporal_isolation.py tests/test_regression_rfecv.py tests/test_regression_training_readiness.py -q
```

Some tests generate temporary outputs and synthetic fits; review any expensive test selection and permissions before running. For UI startup and optional browser acceptance see [webapp setup](../webapp/README.md); the browser script needs the untracked local `phase9b_baseline.json`, a specific Edge installation and provisioned artifacts. It is not a portable proof for a source-only clone.

## Packaging review after blockers are resolved

Include the code and relevant experiment evidence permitted by the assignment, `config.yaml`, requirements and reviewed runtime artifacts if distribution is lawful. Confirm the final chosen Classification submission is reproduced by the saved pipeline, combined CSV schema and null gating, required supporting evidence, checksums and clean extracted-clone instructions. Check the exact ZIP name, final GitHub link and Kaggle receipt. Do not create the ZIP, publish or push as part of this audit.
