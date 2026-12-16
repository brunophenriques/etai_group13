# Technical demonstration: integrated local application

This is a live demonstration of the provisioned local implementation, not evidence of public deployment or an independent performance evaluation. Consult the [requirements audit](REQUIREMENTS_AUDIT.md), [Regression report](regression.md) and [defense guide](DEFENSE_GUIDE.md).

## Related Source Files

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [main.py](../webapp/backend/main.py) | Expose prediction and explanation endpoints | `create_app`, `predict_combined` |
| [inference.py](../webapp/backend/inference.py) | Validate input and serve Classification | `ClassificationService`, `validate_purchase_context` |
| [combined.py](../webapp/backend/combined.py) | Gate conditional spending with Classification | `combined_prediction` |
| [explanations.py](../webapp/backend/explanations.py) | Check and serve Classification SHAP | `checked_values`, `ClassificationExplanationService` |
| [regression_explanations.py](../webapp/backend/regression_explanations.py) | Check and serve Regression SHAP | `checked_explanations`, `RegressionExplanationService` |
| [test_combined.py](../webapp/tests/test_combined.py) | Check gating and combined predictions | `test_gate_boundary_and_unavailable`, `test_combined_missing_regressor_keeps_classification` |

## Prepare

Provision the four private, hash-verified artifacts and matching training source as described in [webapp setup](../webapp/README.md). Run read-only `python -B -m webapp.preflight` and check `/api/capabilities` after starting the application. Preflight alone does not validate the Regression SHAP reference. Never run training, reference generation or retrospective studies as a demonstration startup step. The accepted optional Scenario Lab study files are absent in the current local artifact directory, so do not claim they are provisioned.

## Coherent workflow

1. **Customer Explorer:** search/select a catalogue profile and show the data source.
   Catalogue membership is not proof of return status or complete purchase history.
   Registration year is not automatically purchase tenure. Snapshot date is unknown.
2. **Purchase Predictor handoff:** explicitly choose First purchase or Returning
   purchase. Handoff clears old purchase/history/prediction/XAI/scenario state.
   For a returning purchase, supply a valid dated snapshot; ID alone is insufficient.
3. **Known purchase inputs:** enter only facts available at purchase time. Do not
   invent a real customer's missing history for a demonstration. For a repeatable
   technical demo use the declared synthetic `first_purchase`/`returning` fixtures
   in `webapp/tests/test_inference.py`, clearly labelled as test purchases.
4. **Classification:** explain the next-90-day probability separately from the
   binary decision. The saved threshold is 0.425; the unrounded probability controls
   the decision. For a predicted returner show conditional Regression spending in EUR; for a predicted non-returner show not applicable, not EUR 0. Classification remains available if Regression is unavailable.
5. **Why this prediction?:** explain signed SHAP contributions in model log-odds.
   They reconstruct the real classifier score, not percentage-point causal effects.
   A feature with missing input can have a contribution after fitted preprocessing;
   that does not establish the effect of making data missing.
6. **Model drivers:** load global mean absolute grouped SHAP. Within each purchase,
   signed contributions are grouped before taking absolute values and averaging.
   The reference is 5,634 pre-2024 purchases, purchase-weighted; the final fitted
   model also used later eligible data. This is not independent performance evidence.
7. **Conditional spending SHAP:** for a predicted returner, explain the baseline, positive/negative grouped EUR contributions, raw Lasso value, nonnegative clipping adjustment and final value. The display checks reconstruction; it is not causal. Load the global grouped mean absolute SHAP reference: 2,997 observed returner purchases through 2023, descriptive and not an independent evaluation.
8. **Scenario Lab:** lock the exact successful prediction snapshot. Show identity
   first, then an eligible payment or transport alternative. Choose an explicit
   alternative and confirm every other term remains valid. Missing/unseen original
   categories must not be silently repaired. Explain probability changes in
   **percentage points**, with decisions changing only if threshold 0.425 is crossed.
9. **State safety:** changing customer identity clears the previous history; editing
   purchase inputs clears stale prediction/explanation/scenario results. Whitespace-only
   identity edits preserve the historical snapshot. Show that obsolete responses
   cannot restore an older purchase result.

The test fixtures' prior clean-Windows live probabilities were
0.35888532090638336 (first purchase, negative decision) and 0.5539981764068871
(returning fixture, positive decision). These are declared test-input outputs,
not real-customer forecasts, performance metrics or new experimental results.

## Accepted retrospective sensitivity evidence

The earlier project record describes an accepted `manifest.json` and `summary.json` under
`webapp/artifacts/scenario_lab/phase4_seed42_v1/`; they are not provisioned in this checkout. Do not claim to have newly verified or rerun that study. They are optional runtime files. Sampling: 5,634 source purchases, 4,960 eligible, 300 selected with seed 42;
486 excluded for categories and 188 for invalid/incomplete facts. The sample has
27 first and 273 returning purchases. The model was frozen.

| Arm | Valid pairs | Mean absolute change (pp) | Signed mean change (pp) | Threshold crossings | Unchanged selected representation |
|---|---:|---:|---:|---|---:|
| Identity | 300 | 0 | 0 | 0 | 100% |
| Payment control | 300 | 0 | 0 | 0 | 100% |
| Delivery 11 | 288 | 0.090566 | +0.090566 | 1 negative to positive | 0% |
| Delivery 68 | 290 | 0.487468 | -0.487468 | 2 positive to negative | 0% |
| Representation-equivalent transport | 278 | 0 | 0 | 0 | 100% |

The academically useful finding is that different raw categories can produce the
same selected model representation. Payment features were not retained, so the
payment control is unchanged. Transport 11/68 have retained indicators; most other
retained raw transport codes do not have distinct selected indicators.

These are **in-sample descriptive sensitivities**, not causal uplift, generalization,
confidence intervals or expected revenue gains. Correlated/derived history features
share information; repeated customers and the first/returning imbalance limit
interpretation. Commercial feasibility is not established by a probability increase.
The earlier 19-check live acceptance is a functional probe, not this study repeated.

## Territory, evidence and acceptance limits

Territories are coded commercial labels, not verified coordinates, boundaries, regional performance or customer locations. Prior Phase 9G/9H Edge headless browser checks covered the two customer workflows, both SHAP views, Scenario Lab, Customer Explorer and a mobile viewport. They are historical automated browser evidence, not a new human visual/accessibility review or macOS test. The professor-facing ZIP and remote clone still require separate release checks. Each member must be ready to explain the whole pipeline.
