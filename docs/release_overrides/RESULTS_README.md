# Classification result inventory: release-only documentation variant

This is a new documentation variant for a proposed protected academic release. The original `results/README.md` remains unchanged in the source repository. Use this file as the release copy of `results/README.md` only after release approval and after validating the full package; no copy or ZIP is created by this instruction. It deliberately contains no links to row-level Kaggle submissions or other withheld records. Original experiment files, if permitted for distribution, retain their original paths and hashes.

## Essential evidence paths from the project root

- `docs/classification.md`: baseline and finalist comparisons, reported metrics and scientific limitations.
- `docs/regression.md`: original and corrected Regression work, final candidate and limitations.
- `docs/SCIENTIFIC_EVIDENCE.md`: portable aggregate evidence and provenance.
- `results/2026-11-28_13-00-22-945575/classification_cv.csv` and sibling summary: original comparison of 11 classifiers plus dummy.
- `results/rolling_calendar_2026-12-09_01-52-21/fold_results.csv`, `comparison.csv`, `selected_new_features.csv` and configuration snapshots: later feature and baseline comparisons.
- Five `results/tuning_finalist_analysis_*` directories: fixed-threshold development fold summaries, outer results, trials and configuration provenance.
- Five `results/tuning_finalist_holdout_*` directories: historical 2024 follow-ups, already consulted and not independent final evaluation.
- `results/historical_tuning_train_validation.csv`: historical training/validation replay.
- `scientific_evidence/regression/`: original aggregate comparison and 2024 report, corrected nested aggregate projection, methodology, final selection manifest, reproduction summary, SHAP aggregate and source hashes.

Retain appropriate supporting imputation, feature-selection, anomaly, drift and temporal-window studies where permitted and needed to defend the selected pipeline. The selected-threshold Classification comparison is partly in saved cells of `notebooks/classification_modeling.ipynb`; that notebook requires privacy review before release, not automatic omission. Some historical result indices describe obsolete directory layouts and must not be interpreted as a complete current map.

## Restricted material and limitations

The eight existing Kaggle CSVs and row-level validation/OOF prediction files are intentionally not linked in this variant. They require a separate authorization decision; the final Kaggle submission and account receipt are not established by this document. Historical execution logs are unnecessary for the aggregate results and can expose local paths. Datasets, fitted models, SHAP references and notebooks with customer rows require separate permission and secure provisioning.

This variant is documentation, not a package, permission to distribute, an independent model evaluation or a claim that macOS was tested. Do not copy it over the original historical working-tree file.
