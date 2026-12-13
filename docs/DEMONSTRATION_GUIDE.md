# Technical demonstration: current Classification application

This guide covers the current implementation, not a finished two-task product.
Use [submission readiness](SUBMISSION_CHECKLIST.md) and the detailed
[defense study guide](DEFENSE_GUIDE.md) for evidence and methodological depth.

## Prepare

Use the verified Python environment and trusted provisioned artifacts. Run
`python -B -m webapp.preflight`, then the maintained test suites and dry-run
inventory. Start Uvicorn on an available loopback port using the webapp README.
Check capabilities, not health alone. Regression and Regression explanations must
remain unavailable until verified integration. Never run training/reference/study
generation as a demonstration startup step.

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
   the decision. There is no Regression spend value to interpret yet.
5. **Why this prediction?:** explain signed SHAP contributions in model log-odds.
   They reconstruct the real classifier score, not percentage-point causal effects.
   A feature with missing input can have a contribution after fitted preprocessing;
   that does not establish the effect of making data missing.
6. **Model drivers:** load global mean absolute grouped SHAP. Within each purchase,
   signed contributions are grouped before taking absolute values and averaging.
   The reference is 5,634 pre-2024 purchases, purchase-weighted; the final fitted
   model also used later eligible data. This is not independent performance evidence.
7. **Scenario Lab:** lock the exact successful prediction snapshot. Show identity
   first, then an eligible payment or transport alternative. Choose an explicit
   alternative and confirm every other term remains valid. Missing/unseen original
   categories must not be silently repaired. Explain probability changes in
   **percentage points**, with decisions changing only if threshold 0.425 is crossed.
8. **State safety:** changing customer identity clears the previous history; editing
   purchase inputs clears stale prediction/explanation/scenario results. Whitespace-only
   identity edits preserve the historical snapshot. Show that obsolete responses
   cannot restore an older purchase result.

The test fixtures' prior clean-Windows live probabilities were
0.35888532090638336 (first purchase, negative decision) and 0.5539981764068871
(returning fixture, positive decision). These are declared test-input outputs,
not real-customer forecasts, performance metrics or new experimental results.

## Accepted retrospective sensitivity evidence

Read, do not rerun, the accepted `manifest.json` and `summary.json` under
`webapp/artifacts/scenario_lab/phase4_seed42_v1/`. They remain optional runtime
files. Sampling: 5,634 source purchases, 4,960 eligible, 300 selected with seed 42;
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

## Territory limits and unfinished functionality

Territories are coded commercial labels, not verified coordinates, boundaries,
regional performance or customer locations. No fictional map is added in this phase.
Regression, conditional spend, combined outputs and Regression explainability
remain pending. Do not demonstrate placeholder values or zero spend as a substitute.

Actual browser/keyboard/mobile acceptance is still required: HTTP and Node DOM
tests do not prove this complete visible workflow. The clean acceptance browser
host was unavailable. All group members should be able to explain the entire
pipeline; this guide does not assign isolated sections to individual students.
