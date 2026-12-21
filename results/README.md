# Results inventory

The local Regression returners deliverable, `results/regression/final_returners_predictions.csv`, contains 768 predicted returners and is Git-ignored pending distribution authorization. See the [Regression report](../docs/regression.md) for schema and verification.

Classification modelling was completed in [PR #12](https://github.com/brunophenriques/etai_group13/pull/12).
Local conditional Regression and model-specific SHAP are implemented; production deployment and approved artifact distribution remain open. This inventory documents existing evidence; it does not regenerate runs.
The saved-results audit found 244 tracked files, including 162 CSVs, and all 77
result files added by PR #12 unchanged. See the [classification report](../docs/classification.md)
and [defense study guide](../docs/DEFENSE_GUIDE.md) for interpretation.

## Related Source Files

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [evaluate_models.py](../src/evaluate_models.py) | Evaluate model comparisons | `evaluate_predictions`, `evaluate_regression_predictions` |
| [audit_models.py](../experiments/audit_models.py) | Inspect saved scores | `run_audit` |
| [compare_rolling_calendar.py](../experiments/compare_rolling_calendar.py) | Compare engineered features | `evaluate_variant` |
| [evaluate_feature_selection.py](../experiments/evaluate_feature_selection.py) | Compare selection strategies | `main` |
| [tune_regression.py](../src/tune_regression.py) | Corrected Regression evaluation | `prepare_inner_folds`, `nested_evaluation` |

## Contents

- [1. Baselines, feature studies, and historical diagnostics](#baselines-feature-studies-and-historical-diagnostics)
- [2. Tuning and finalist run identities](#tuning-and-finalist-run-identities)
- [3. Committed submissions versus local saved models](#committed-submissions-versus-local-saved-models)
- [4. Read-only score inspection](#read-only-score-inspection)
- [5. Historical organization record (not the current directory map)](#historical-organization-record-not-the-current-directory-map)


<a id="baselines-feature-studies-and-historical-diagnostics"></a>

## 1. Baselines, feature studies, and historical diagnostics

All paths below are relative to `results/`. `*` groups historical runs; it does
not imply that their configurations or scores may be pooled. Where available,
read each run's text summary, configuration snapshot, and notebook context.
Older runs without sufficient configuration cannot be assigned invented provenance.

| Evidence | Existing files / directories | Purpose and interpretation |
| --- | --- | --- |
| Initial full comparison | [2026-11-28_13-00-22-945575/classification_cv.csv](2026-11-28_13-00-22-945575/classification_cv.csv), sibling `classification_summary.txt` | 11 classifiers plus dummy, expanding 2020-2023, 90-day embargo, threshold 0.50; RF F1 0.7381. |
| Baseline and feature additions rerun | [rolling_calendar_2026-12-09_01-52-21/fold_results.csv](rolling_calendar_2026-12-09_01-52-21/fold_results.csv), `comparison.csv`, `selected_new_features.csv`, four `*_config.yaml` snapshots | Original, purchase-average, calendar, and combined candidates; 192 fold/model/variant rows. RF baseline F1 0.7381; averages oblique F1 0.7397. Distinguish variants. |
| Earlier feature comparison | [rolling_calendar_2026-12-04_12-45-35/comparison.csv](rolling_calendar_2026-12-04_12-45-35/comparison.csv), `fold_results.csv`, configuration snapshots | Earlier separate four-variant run; do not merge with December 9. |
| Selector votes and stability | `feature_selection_2026-11-24_13-13-40-269564/`, `feature_selection_2026-11-24_13-29-40-339190/`, `feature_selection_2026-11-24_18-17-02-064024/` | Each has `selection_2020.csv` through `selection_2023.csv`, `selection_all_folds.csv`, `feature_stability.csv`; historical four-selector decisions, not finalist explanation. |
| Consensus removal comparison | [consensus_comparison_2026-11-24_18-44-46-681227/consensus_cv.csv](consensus_comparison_2026-11-24_18-44-46-681227/consensus_cv.csv), `consensus_summary.csv`, `removed_features.csv`, `selection_votes.csv` | Alternative consensus strategies and their F1/AP effects. |
| Consensus across models | [consensus_models_2026-11-24_18-54-13-520084/consensus_models_cv.csv](consensus_models_2026-11-24_18-54-13-520084/consensus_models_cv.csv), `consensus_models_summary.csv`, votes/removals | Model/strategy-specific exploratory comparisons. |
| Imputation | [imputation_selection/imputation_summary.txt](imputation_selection/imputation_summary.txt), `scores.csv`, `selection_summary.csv`, `config_snapshot.yaml`, `selected.json` | Five-candidate task-specific selection; `previous_24_combinations/` preserves earlier separate evidence. Shared regression diagnostics do not establish final regression delivery. |
| Temporal validation | [temporal_diagnostics_2026-11-24_21-19-21-464333/fold_summary.csv](temporal_diagnostics_2026-11-24_21-19-21-464333/fold_summary.csv), `numeric_drift.csv` | Embargo, fold population, and distribution diagnostics. |
| Window comparison | [temporal_window_comparison_2026-11-24_22-50-43-681526/strategy_summary.csv](temporal_window_comparison_2026-11-24_22-50-43-681526/strategy_summary.csv), `strategy_results.csv`, `fold_comparison.csv` | Expanding versus sliding F1, ranking, Brier, and calibration diagnostics. |
| Historical threshold diagnostics | [threshold_diagnostics_2026-11-24_22-07-41-158504/fold_metrics.csv](threshold_diagnostics_2026-11-24_22-07-41-158504/fold_metrics.csv), `threshold_sensitivity.csv`, `calibration_by_fold.csv`, `validation_predictions.csv` | Earlier threshold sensitivity/calibration; distinct from finalist inner-selected thresholds. |
| Monthly drift | [monthly_drift_2026-11-24_22-34-48-923226/monthly_drift.csv](monthly_drift_2026-11-24_22-34-48-923226/monthly_drift.csv) | Monthly outcomes/probabilities, sample-size flags, classification/calibration metrics. |
| Historical importance | [feature_importance_2026-11-24_21-49-50-061826/feature_importance_stability.csv](feature_importance_2026-11-24_21-49-50-061826/feature_importance_stability.csv), `feature_importance_by_fold.csv`, `fold_performance.csv` | Permutation/native importance; not a final-model SHAP or causal analysis. |
| Historical RFECV | [rfecv_diagnostics_2026-11-24_13-46-33/rfecv_diagnostics_summary.csv](rfecv_diagnostics_2026-11-24_13-46-33/rfecv_diagnostics_summary.csv), four `rfecv_scores_<year>.csv` | Older outer-prepared diagnostic; not proof of the current inner-refitted selector's safeguards. |
| Anomaly scores | [outliers_classification/2026-11-27_13-22-15/fold_results.csv](outliers_classification/2026-11-27_13-22-15/fold_results.csv), `summary.txt`; `2026-11-27_13-11-59-163558/`, `2026-11-27_13-16-51-144420/`, `2026-11-27_13-22-12-745989/` | None, Isolation Forest, and LOF comparisons; later default remains none. |
| Earlier baseline archive | `baselines_commuitasvariaveis/` and eight `2026-11-24_*/classification_cv.csv` / `classification_summary.txt` pairs | Historical imputation/window/feature settings; insufficient snapshots must remain explicitly uncertain. |
| Ablations | [classification notebook](../notebooks/classification_modeling.ipynb), exploratory follow-up section | Removing engineered features: mean F1 0.7431 versus 0.7381; balanced weights: 0.7201. Development-only checks added after original holdout review; not a replacement finalist selection. |

<a id="tuning-and-finalist-run-identities"></a>

## 2. Tuning and finalist run identities

Each directory below contains `outer_results.csv`, `comparison_summary.csv`,
`trials.csv`, and `tuning_summary.txt`. The summary records the run configuration.
Use outer rows for per-year metrics and trials for search provenance.

Earlier ordinary tuning directories: `tuning_2026-11-24_12-19-06-199480/`,
`tuning_2026-11-28_13-14-06-053911/`, `tuning_2026-11-28_13-32-32-135175/`,
and `tuning_2026-11-28_13-33-41-377737/`. The [historical replay](historical_tuning_train_validation.csv)
contains 36 rows across three models, four years, and three threshold/settings cases.
The original RF run is older evidence, not the five-finalist company recommendation.

Constrained searches are preserved separately in `tuning_regularization_2026-12-09_02-48-18-764757/`,
`tuning_regularization_2026-12-09_02-49-33-415139/`, and
`tuning_regularization_2026-12-09_02-51-06-096289/`. Their training-ceiling/gap
selection rule differs from finalist analysis's highest inner validation F1.

| Model | Development directory (fixed 0.50) | Exploratory 2024 directory (fixed 0.50) |
| --- | --- | --- |
| Random Forest | [tuning_finalist_analysis_2026-12-09_03-28-01-070092](tuning_finalist_analysis_2026-12-09_03-28-01-070092/comparison_summary.csv) | [tuning_finalist_holdout_2026-12-09_03-29-13-856936](tuning_finalist_holdout_2026-12-09_03-29-13-856936/comparison_summary.csv) |
| Oblique Random Forest | [tuning_finalist_analysis_2026-12-09_03-29-35-168661](tuning_finalist_analysis_2026-12-09_03-29-35-168661/comparison_summary.csv) | [tuning_finalist_holdout_2026-12-09_03-31-09-727458](tuning_finalist_holdout_2026-12-09_03-31-09-727458/comparison_summary.csv) |
| Histogram Gradient Boosting | [tuning_finalist_analysis_2026-12-09_12-54-54-664755](tuning_finalist_analysis_2026-12-09_12-54-54-664755/comparison_summary.csv) | [tuning_finalist_holdout_2026-12-09_12-55-22-761772](tuning_finalist_holdout_2026-12-09_12-55-22-761772/comparison_summary.csv) |
| CatBoost | [tuning_finalist_analysis_2026-12-09_12-55-32-106430](tuning_finalist_analysis_2026-12-09_12-55-32-106430/comparison_summary.csv) | [tuning_finalist_holdout_2026-12-09_12-56-41-905645](tuning_finalist_holdout_2026-12-09_12-56-41-905645/comparison_summary.csv) |
| Logistic Regression | [tuning_finalist_analysis_2026-12-09_12-57-01-967165](tuning_finalist_analysis_2026-12-09_12-57-01-967165/comparison_summary.csv) | [tuning_finalist_holdout_2026-12-09_12-57-10-013689](tuning_finalist_holdout_2026-12-09_12-57-10-013689/comparison_summary.csv) |

Development uses 2020-2023; the five holdout runs use 2024 (757 purchases) after
5,403 eligible earlier training purchases. **2024 had already been reviewed; later
comparisons are exploratory, not untouched final validation.** Selected-threshold
scores live in stored notebook outputs (code cells 12 and 14, zero-based indices).
They are not extra rows in the fixed-threshold CSVs.

<a id="committed-submissions-versus-local-saved-models"></a>

## 3. Committed submissions versus local saved models

Five files named `kaggle_submission_finalists_<model>.csv` exist for the models in
the table above. Earlier submissions are [kaggle_submission.csv](kaggle_submission.csv),
[kaggle_submission_oblique_random_forest.csv](kaggle_submission_oblique_random_forest.csv),
and [kaggle_submission_catboost.csv](kaggle_submission_catboost.csv). All eight have
986 binary labels in sample-ID order. Public scores in the classification report
are reported evidence; labels alone cannot verify a leaderboard score.

The company recommendation is regularized Logistic Regression; CatBoost is the
five-finalist Kaggle recommendation. The earlier oblique score 0.81025 belongs to
a different round/configuration, not the finalist oblique submission.

Delivery binaries are not committed and `models/` is absent in the audited
checkout. `data/cache/tuning/` matrices are not fitted delivery pipelines.
Historical byte-for-byte reproduction checks are prior records, not newly executed
checks or proof that binaries are available here. No historical experiments or
submissions were regenerated for the saved-results audit.

<a id="read-only-score-inspection"></a>

## 4. Read-only score inspection

From the repository root:

```bash
python -m experiments.audit_models --results results/2026-11-28_13-00-22-945575/classification_cv.csv --scores-only
```

The auditor requires finite `pr_auc`, `roc_auc`, `f1` in [0, 1] and unique,
nonmissing `fold`/`model` pairs. It does not choose a run or pool variants.
The combined rolling/calendar tables intentionally fail that uniqueness check;
use one variant's nested `classification_cv.csv`. Tuning CSVs use a different
`outer_year` schema and must be inspected separately. Without `--scores-only`,
feature preparation uses the current configuration/full-data loader and prints
its feature counts separately; it does not reconstruct the selected saved run.
No model training is performed by this auditor.

<a id="historical-organization-record-not-the-current-directory-map"></a>

## 5. Historical organization record (not the current directory map)

The Portuguese text below preserves an earlier organization description. Its
`baselines/`, `tuning/`, and `sliding_tuning_analysis/` directories are absent here.
The existing `experiment_index.csv` and `organization_manifest.json` retain their
historical path mapping; none of their 50 destination directories currently
resolves. Do not treat that index as a complete/current inventory or infer that
PR #12's results are missing. Those provenance files have not been rewritten.

# Resultados das experiências

- `baselines/`: avaliações base, por estratégia, janela (quando aplicável) e imputação.
- `tuning/configured_sliding_batch_2026-11-11/`: lote de 16 experiências, por janela configurada (2 ou 3 anos) e modelo.
- `tuning/configured_batch_2026-11-11_22-52-30-578742/`: novo lote de 16 experiências (22:52–23:19), por estratégia, janela configurada e modelo; separado do lote anterior.
- `tuning/earlier_attempts/`: tuning anterior, separado em `complete`, `incomplete` e `empty`.
- `sliding_tuning_analysis/`: relatório, CSVs, figura e script de análise.

Os nomes originais das pastas e o conteúdo dos 166 ficheiros das experiências foram preservados. A pasta `1st` fica nas avaliações expanding com imputação `unknown`: não guarda configuração suficiente para identificar a imputação.

**Nota:** as janelas do lote de tuning descrevem a configuração guardada. A análise identificou indícios de validação externa expanding. O relatório histórico `sliding_tuning_analysis/analysis_report.md` está ausente neste checkout; esta descrição não verifica o lote como comparação entre janelas externas.

O [índice de experiências](experiment_index.csv) contém os caminhos antigos e novos, modelo, estratégia configurada, janela, imputação e estado das 50 pastas. `organization_manifest.json` regista os caminhos e hashes SHA-256 para verificar a integridade. `organize_results.py` preserva o índice existente e organiza novos resultados; `--dry-run` permite consultar os destinos antes de mover.

A análise em `sliding_tuning_analysis/` refere-se apenas ao primeiro lote. O novo lote foi organizado, sem recalcular a análise nem assumir que o problema identificado no lote anterior também se aplica a este.

O script `sliding_tuning_analysis/analyze.py` procura também em subpastas. Os caminhos em `source_manifest.json` foram atualizados.

`paths.results` e a pipeline não foram alterados. Os próximos runs continuam a criar pastas diretamente em `results/`; esta organização abrange os resultados já existentes. Nenhum treino foi executado.
