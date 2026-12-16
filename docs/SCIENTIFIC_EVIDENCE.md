# Scientific evidence index

The [portable Regression evidence set](../scientific_evidence/regression/README.md) contains exact byte copies of reviewed aggregate reports and manifests, a labelled aggregate projection of the corrected nested study, source SHA-256 fingerprints, an aggregate Phase 9H reproduction record and a bounded target discrepancy diagnostic. It excludes individual predictions, customer histories, fitted coefficient arrays and private SHAP references. The `.gitattributes` entries for the four exact copies preserve raw source bytes across checkouts. Source fingerprints are not signatures or permission to distribute; human privacy and provenance review is still required.

## Related Source Files

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [audit_models.py](../experiments/audit_models.py) | Inspect saved scores | `run_audit` |
| [tune_regression.py](../src/tune_regression.py) | Corrected Regression evaluation | `prepare_inner_folds`, `nested_evaluation` |
| [train_regression_candidate.py](../src/train_regression_candidate.py) | Candidate fitting and inspection | `inspect`, `main` |

| Class | Evidence | What it supports / qualification |
| --- | --- | --- |
| Essential Classification | [Classification report](classification.md), [results index](../results/README.md), [Logistic 2024 summary](../results/tuning_finalist_holdout_2026-12-09_12-57-10-013689/tuning_summary.txt) | Multi-model experiments, 38-feature model and exploratory, previously consulted 2024. The threshold-selected follow-up is partly in the executed notebook. |
| Essential Regression | [Original multi-model aggregate](../scientific_evidence/regression/historical_model_comparison.txt), [historical 2024 aggregate](../scientific_evidence/regression/historical_2024_summary.txt) | Original team comparison of more than four methods, and previously examined 2024 performance. The older tuning procedure had inner leakage; do not treat it as corrected. |
| Essential corrected evidence | [Nested aggregate projection](../scientific_evidence/regression/corrected_nested_aggregate.json), [correction methodology](../scientific_evidence/regression/methodology.md) | 2021-2023 corrected outer procedure, earlier pilot and relevant source hashes. Projection omits individual rows and fitted coefficients. |
| Essential final fit | [Phase 8J manifest](../scientific_evidence/regression/phase8j_manifest.json), [Phase 9H verification](../scientific_evidence/regression/phase9h_verification.json), [runtime manifest](../webapp/regression_manifest.json) | Pre-2024 alpha choice, mature candidate, exact numerical reproduction and nonidentical serialized bytes. Not an independent score. |
| Supporting SHAP | [Top-three aggregate](../scientific_evidence/regression/shap_aggregate.json) | Descriptive mean absolute grouped values, cohort and numerical check; the private background is not copied. |
| Supporting data quality | [EDA](eda_findings.md), [83-discrepancy diagnostic](../scientific_evidence/regression/target_discrepancies.md) | Target distribution, cleaning and bounded reconciliation; upstream differences remain unresolved. |
| Original full research, local only | `etai_group13_regression_audit` sibling worktree | Full Phase 8 summaries, original research report and audit remain outside an ordinary clone; their fingerprints are recorded in [source provenance](../scientific_evidence/regression/source_provenance.json). Review before relying on additional results. |
| Private / not automatically publishable | Four model/reference artifacts, datasets, local predictions and raw customer histories | Separate trusted provisioning and recipient/rights decision needed. No private binary or reference background was copied. |

Classification's historical reported public Kaggle scores are not computable from unlabeled predictions. In a read-only CSV comparison, the saved Logistic CSV and local Phase 9C combined verification CSV each have 986 IDs in the same order and identical decisions; 768 positives have spend and 218 negatives have blank spend. This is not a Kaggle receipt or proof that these are the final group-submitted files.
