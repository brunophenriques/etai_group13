# Regression scientific evidence: compact review set

These files are aggregate study evidence, not customer records or model artifacts. Original audit sources remain untouched. Exact copied bytes retain their original SHA-256; `corrected_nested_aggregate.json` is a clearly marked aggregate projection from the original Phase 8 summaries, not a byte-identical copy. `source_provenance.json` records source hashes for both copied and projected evidence. Phase 8I reuses the 2021 Phase 8H pilot. No customer-level predictions, identifiers, fitted coefficients, customer histories or private SHAP backgrounds are included. Academic or external redistribution still requires human privacy/provenance review.

| Evidence | Contents | Interpretation |
| --- | --- | --- |
| `historical_model_comparison.txt` | Original 2020-2023 aggregate multi-model report and its configuration | Historical study; older supervised inner-feature selection was not leakage-safe. |
| `historical_2024_summary.txt` | Original aggregate holdout and spending bands | Previously consulted year; not independent final evaluation. |
| `corrected_nested_aggregate.json` | Phase 8I outer and alpha-grid aggregate metrics, Phase 8G target means and 8E/8F smoke metrics | Corrected 2021-2023 procedure, not a score for final alpha-100 model. Original source hashes are embedded. |
| `phase8j_manifest.json` | Exact original candidate-selection manifest, fixed grid, feature names, training population and synthetic fixture outputs | Final selection/refit record; contains no serialized model or customer-level inputs. |
| `phase9h_verification.json` | Exact aggregate reproduction summary | Numerical reproduction is not a new performance evaluation; bytes differ. |
| `methodology.md` | Curated correction and feasibility explanation, linked to code | Derived summary; raw audit report hashes are in source provenance. |
| `shap_aggregate.json` | Top-three grouped mean absolute SHAP values, reference-cohort rule and reconstruction check | Curated aggregate only; private reference means and customer data are excluded. |
| `target_discrepancies.md` | Read-only aggregate follow-up to 83 target reconstruction discrepancies | Causes remain unresolved; no leakage conclusion. |
| `source_provenance.json` | Original SHA-256 fingerprints and handling | Fingerprints do not grant publication or prove source authenticity. |

The original audit correction report is hashed in `source_provenance.json`; the implementation details and scientific limitations are summarized in [Regression documentation](../../docs/regression.md). The reference cohort and aggregate SHAP importances are summarized there; the private reference means and model binaries are deliberately not copied. The original source reports and full Phase 8 summaries are in the separate local Regression audit worktree, which is not included in an ordinary clone. Their absence means full underlying provenance and additional analyses cannot be independently checked from this subset alone.
