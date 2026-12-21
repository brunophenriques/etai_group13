# Submission checklist: current integrated checkpoint

The authoritative [requirements audit](REQUIREMENTS_AUDIT.md) links the original seven-page project statement to code, saved evidence and outstanding actions. The final deliverables are `Group13_ETAI_2627.zip`, a final GitHub link and a Kaggle submission matching the pipeline (official PDF pp.4-6). Deadline: 22 December 2026 at 18:00; confirm course timezone. The PDF says results absent from the submitted ZIP or repository are not considered and every member may be questioned on any code.

The [release content review](RELEASE_CONTENT_REVIEW.md) and its file-by-file [proposed manifest](RELEASE_MANIFEST.json) classify the current inventory, privacy decisions and platform instructions. The manifest is a review snapshot, not an authorized bundle.

## Final local verification (21 December 2026)

- **Classification:** rebuilt finalist Logistic (threshold 0.425) and CatBoost (threshold 0.450) each reproduce all 986 historical IDs and decisions. CatBoost remains the chosen Kaggle candidate; the account receipt must be confirmed separately.
- **Regression:** the approved Lasso alpha 100 is unchanged. The rebuilt Logistic and saved Lasso produce 768 returners, with the local output byte-identical to the prior reference. The assignment requires `ID,repeat_purchase_90d,spend_next_90d` for returners.
- **Runtime:** local Windows preflight and loopback API report both models and all four SHAP capabilities available; new and returning purchase and explanation endpoints were exercised. Clean-clone installation, macOS and browser acceptance remain to be verified.
- **Final submission:** approve recipients and distribution of datasets, models, references and row-level results, then inspect the extracted ZIP and verify the Kaggle receipt and repository destination. Preflight is an inventory, not distribution authorization.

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
- **Regression output:** the local returners CSV, `results/regression/final_returners_predictions.csv`, reproduces the saved reference byte for byte. It is ignored pending distribution approval. The rebuilt Logistic model reproduced all 986 historical decisions, and its combined inference reproduced this file byte for byte.
- **Privacy:** agree rights and recipients for training data, fitted models and SHAP references; fitted state includes historical customer information and aggregate reference information. The statement of hashes does not authorize distribution.
- **External clone:** source-only Git excludes four needed private artifacts. Verify trusted provisioning and exact versions on a clean Windows and a clean macOS machine, then test the final extracted bundle. No macOS execution has been established.
- **Kaggle and GitHub:** the team selected finalist CatBoost for Kaggle and finalist Logistic Regression for the app and Regression gate. A prior Windows refit reportedly reproduced all 986 CatBoost IDs and decisions; verify the trusted artifact and output in the final environment. Confirm the account receipt, GitHub destination and permissions separately. For the company workflow, the saved Logistic model controls which IDs appear in the official returners-only Regression CSV.
- **Configuration:** assess whether hard-coded model identities, approved alpha/grid, threshold and reference cohort, together with separate frozen profiles, meet the PDF's requirement that choices be configurable without editing code.
- **Academic references:** verify external claims and cite appropriate peer-reviewed sources. Do not cite an LLM; remove or substantiate claims whose source cannot be established. Test labels are unavailable, so no final competition-test Regression RMSE/MAE/R2 can be claimed.

## Rebuilt delivery

The Windows Python 3.14.5 refits used the two configured finalist profiles. CatBoost at 0.450 and Logistic Regression at 0.425 each reproduced all 986 IDs and decisions in their respective historical CSVs. The rebuilt Logistic SHAP reference uses the pinned runtime and the documented pre-2024 cohort. The [active manifest](../webapp/artifact_manifest.json) records the current files and keeps the historical Scenario Lab fingerprints. The CatBoost artifact participates in the delivery inventory independently of app readiness.

The Lasso refit reproduced the archived ordered feature schema, alpha, nonzero coefficient count and both synthetic audit predictions. Its new binary and SHAP reference are recorded in the [Regression manifest](../webapp/regression_manifest.json) and [submission inventory](../webapp/submission_allowlist.json). A Windows run of the terminal commands verified the combined CSV against all 986 Logistic decisions and the official Regression CSV against all 768 predicted returners.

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
