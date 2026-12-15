# Scientific evidence index

This index identifies evidence without copying or changing it. Paths into `../../etai_group13_regression_audit/` refer to a **separate local worktree**. Phase 8E-8J files there are untracked and absent from a source-only clone and the current submission inventory. The assignment p.6 says work absent from the submitted ZIP/repository will not be considered. Review privacy, permissions, provenance and an approved portable inclusion mechanism before relying on them for assessment. Git links to local sibling files will not work in an ordinary remote clone.

| Class | Evidence | What it supports / qualification |
| --- | --- | --- |
| Essential final, tracked | [Classification report](classification.md), [results index](../results/README.md), [Logistic 2024 summary](../results/tuning_finalist_holdout_2026-12-09_12-57-10-013689/tuning_summary.txt) | Classification comparisons; later 2024 follow-up is exploratory; threshold-selected results partly in notebook. |
| Essential final, tracked | [Regression runtime manifest](../webapp/regression_manifest.json), [Regression report](regression.md) | Model identity/schema and interpretation; report points to external originals, not a substitute for them. |
| Essential final, local untracked | [Phase 8I corrected nested summary](../../etai_group13_regression_audit/phase8i_nested_lasso/summary.json), [8H 2021 pilot](../../etai_group13_regression_audit/phase8h_lasso_pilot/summary.json), [8G target means](../../etai_group13_regression_audit/phase8g_outer_evaluation/summary.json) | Corrected 2021-2023 procedure and inputs for pooled scores; 2021 reused pilot. |
| Essential final, local untracked | [Phase 8J manifest](../../etai_group13_regression_audit/phase8j_candidate/manifest.json) | Final pre-2024 alpha choice, model identity, mature population and fit environment. |
| Supporting methodological, local | [8A audit](../../etai_group13_regression_audit/REGRESSION_AUDIT_PHASE_8A.md), [8B correction](../../etai_group13_regression_audit/REGRESSION_CORRECTIONS_PHASE_8B.md), [8E](../../etai_group13_regression_audit/phase8e_2021_inner1/summary.json), [8F](../../etai_group13_regression_audit/phase8f_2021_inner1/summary.json), [8G](../../etai_group13_regression_audit/phase8g_outer_evaluation/summary.json) | Defects, fold isolation, preprocessing-population check, fixed-alpha drift and error bands. 8A and phase summaries are untracked. |
| Historical, local | [Original Regression report](../../etai_group13_regression_audit/docs/Regression_Initial_Results_and_Next_Steps.md), [multi-model comparison](../../etai_group13_regression_audit/results/2026-12-09_11-46-22-668398/regression_summary.txt), [2024 summary](../../etai_group13_regression_audit/results/regression_holdout_2026-12-14_15-28-53/summary.txt) | Original team contribution, algorithm count and previously examined 2024 outcome. Not corrected nested evidence. |
| Superseded, retain | Historical outer-prepared tuning and classification-only phase records | Useful provenance, but do not describe them as the corrected selector, current integrated application or untouched holdout. |
| Private / not automatically publishable | Four saved models/references, `Project_data`, [Phase 9H verification](../models/phase9h_reproduction_retry/verification.json), customer-level CSVs | Some fitted objects retain customer history or sensitive aggregate reference information. Permission, recipients and appropriate packaging must be decided by the team. |

## SHA-256 fingerprints of selected local evidence

Raw-byte fingerprints observed during the documentation audit, not signatures or permission to distribute:

| File | SHA-256 |
| --- | --- |
| Phase 8E summary | `8a49eb328da740caa2afcd3bc54b545f5517277f693b45477e51d73803b35dc7` |
| Phase 8F summary | `0b8507d756d62dda1420609b05c30c41388275b3e7574340c5fdf43add3ec14c` |
| Phase 8G summary | `7a15c50d2c49204ab06d5f885281a46c18247acc6c67eff3c4faf93f0e47b771` |
| Phase 8H summary | `1feb51eeea68a61d25fa10546889ad2cef58833edb2fd7d8b4027bde55ea3be2` |
| Phase 8I summary | `681fcc73a49d085e961d41a5313665c4c8283c30ba1984679f6cc774cdfa40ce` |
| Phase 8J manifest | `d3586bbbfd72d652be90d948df88ef1c8a060fb8361412092fa13d3c5dbf265e` |
| Historical 2024 summary | `05748d8ed5ec233f9204d840f18be1331ee8337faa4a3c9a5670a26753a24500` |
| Phase 9H verification summary | `859e3d6d8686f89738f12c8084449618adfd024a83552be7a94cee34c43cfbbf` |

Classification's recorded Kaggle public scores are documented in the classification report, not recomputable from unlabeled predictions. The Logistic CSV in this checkout has 986 IDs and labels matching the preserved Phase 9B baseline. A CSV and a reported score do not establish which submission is the final accepted group submission or prove a current leaderboard entry.
