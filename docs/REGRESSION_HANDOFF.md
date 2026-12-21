# Regression team handoff and integration gates

> Historical record: this document describes a past checkpoint. Regression, combined inference and Regression SHAP have since been implemented; see the [Regression report](regression.md), [webapp setup](../webapp/README.md) and [defense guide](DEFENSE_GUIDE.md) for current status. The statements below describe the earlier planning state.

Planning only. No Regression model, schema or prediction is invented here.
Inspect/deliver the team's reviewed work explicitly; do not inspect or merge
colleagues' active branches automatically. The application currently reports
Regression and Regression XAI as not implemented, with null outputs.

## Information required from the team

| Handoff item | Required evidence |
|---|---|
| Final model name/estimator | Exact fitted class, wrapper structure, selected configuration and selection evidence. |
| Artifact | Actual relative path/format, SHA-256, size, trusted producer command and training source commit. No assumed filename. |
| Raw-input contract | Ordered names/types, date/ID context, required/optional fields and purchase-time availability. Supply valid first/returning cases where supported. |
| Fitted preprocessing | Saved imputers, encoders, scalers, feature engineering and selection. Demonstrate inference reuses fitted state. |
| Target/population | Exact label, horizon and eligibility; whether spending is conditional on observed return, predicted return or another event. |
| Target transform | Identity/log/other mapping, actual fitted inverse transform and treatment of bias. Verify prediction units after inverse transformation. |
| Output | Currency/units, scalar shape, nonfinite handling and any verified clipping policy. Do not silently convert errors into zero. |
| Missing/unseen inputs | Structurally undefined versus mandatory unavailable history; fitted behavior for missing/unseen categories. |
| Gating | Explicit behavior for negative Classification, unavailable tasks and rejected inputs. Not-run is distinct from zero conditional spend. |
| Terminal workflow | Actual train/save and load/predict commands, dependencies, input/output paths and no-clobber protection. Website inference is not terminal delivery. |
| Batch contract | ID/order preservation, exact columns, units, gating/missing statuses and any combined output rule. |
| Dependencies | Python and complete relevant package versions, OS/architecture evidence and serialization constraints. |
| Explainability | Appropriate explainer for the ACTUAL estimator/wrappers, output scale, reference cohort, transformations, aggregation and reconstruction checks. Do not choose LinearExplainer merely because Classification uses it. |
| Verification fixtures | Declared input provenance, valid/invalid/missing/unseen cases, exact expected outputs/tolerances and independent direct-pipeline comparison. No customer-record disclosure in documentation. |
| Privacy | Retained rows/identifiers/categories and approved distribution channel/recipients. |

## Existing boundaries to preserve

- `schemas.py` has a future `RegressionPrediction` envelope but not Classification's
  analogous complete output/state validation. Do not treat it as a final contract.
- `main.py` prediction orchestration and frontend rendering currently depend on
  Classification. Independent task availability/errors need an explicit design.
- Shared Customer Explorer metadata does not establish purchase history or the
  final Regression raw-input contract. Never inject catalogue geography implicitly.
- Existing `TaskPipeline` supports regression infrastructure; evaluation can use
  `with_target_transform`. That does not prove which transform a final saved
  regressor contains. Do not double-invert or assume automatic inverse handling.
- Classification probability, threshold decision, conditional spend and a future
  probability-weighted business quantity are different outputs. No multiplication
  or calibration/expected-revenue claim is approved by this checklist.

## Integration order after separate approval

1. Receive trusted artifacts/metadata without modifying existing Classification files.
2. Verify schema, fitted state, target scale and direct inference in an isolated environment.
3. Agree independent availability, error, gating and batch/combined contracts.
4. Integrate the verified delivery without retraining during requests.
5. Add appropriately verified local/global explanations, not placeholder importance.
6. Add fixtures for direct/API/CLI equivalence, no fit, no mutation and task independence.
7. Review privacy, extend the artifact manifest/allowlist with exact entries and repeat clean-install acceptance.

Every stage must preserve existing Classification probabilities, threshold 0.425,
saved model/reference identities, accepted research and CLI no-clobber guarantees.
