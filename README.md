# Everything & Then Some: customer intelligence

An academic machine-learning project for a wholesale business: predict whether a customer will buy again within **90 days** of a purchase, and estimate their subsequent spending **if they return**. The project includes temporal model assessment, terminal pipelines and a business-facing web application.

## Contents

- [Project and results](#project-and-results)
- [The web application](#the-web-application)
- [Quick start: Windows](#quick-start-windows)
- [Quick start: macOS](#quick-start-macos)
- [Classification commands](#classification-commands)
- [Regression commands](#regression-commands)
- [Using the application](#using-the-application)
- [Configuration](#configuration)
- [Required files and deliverables](#required-files-and-deliverables)
- [Testing and verification](#testing-and-verification)
- [Troubleshooting](#troubleshooting)
- [Project structure and documentation](#project-structure-and-documentation)
- [References](#references)

## Project and results

Each row represents a purchase occasion. **Classification** estimates the probability of another purchase within 90 days. The company workflow uses regularized **Logistic Regression** with threshold **0.425**, chosen for its interpretability and temporal performance. The separate Kaggle workflow uses finalist **CatBoost** at **0.450**. **Regression** uses a **Lasso** model with alpha **100** to estimate subsequent 90-day spending in EUR for purchases classified as returning.

The classifier gates the regressor: a predicted non-return has no conditional spending estimate, rather than a prediction of zero. Conditional spending is not probability-weighted expected revenue; the application does not multiply the estimate by the return probability.

Temporal validation uses earlier purchases and a 90-day label-maturity boundary. Preprocessing, feature construction and supervised selection are fitted on training data; test purchases do not donate history to each other. The 2024 classification follow-up had already been consulted, and the regression nested result assesses a selection procedure, not an independent test of the final fitted model.

| Evidence | Result and scope |
| --- | --- |
| Classification | Logistic mean temporal validation F1 **0.7391** across 2020–2023. CatBoost's recorded finalist public Kaggle score was **0.80303**. [Details](docs/classification.md) |
| Regression | Corrected nested selection: pooled RMSE **EUR 2,194.86**, MAE **EUR 1,297.14**, R² **0.4641**, on 1,144 observed-returner validation purchases in 2021–2023. [Details and limitations](docs/regression.md) |
| Delivery reproduction | The rebuilt Logistic and CatBoost models each matched all **986** historical classification decisions. Logistic identifies **768** predicted returners; the Lasso returners output matched the earlier reference byte for byte. |

Test spending labels are unavailable locally, so no independent test-set regression score is claimed. See the [scientific evidence index](docs/SCIENTIFIC_EVIDENCE.md) and [requirements audit](docs/REQUIREMENTS_AUDIT.md).

## The web application

The **Everything & Then Some More** cockpit turns the project into a tool for exploring customers and evaluating a purchase. It uses the customer catalogue, purchase history, fitted Logistic and Lasso pipelines, and model-specific SHAP references. Figures describe the available data and model outputs, not causal effects.

| Area | How to use it and interpret it |
| --- | --- |
| **Overview** | Read customer and activity summaries; use the fictional territory map and links to explore the catalogue. The map uses coded commercial regions, not verified geographic coordinates. |
| **Customers** | Search, filter and sort customers with observed purchase history, then open a profile. Forecasts use a simulated reference order and recorded history; they are estimates, not observed outcomes. |
| **Territory intelligence** | Explore catalogue regions and activity through the overview/map and customer filters. Region labels are coded categories, not real boundaries or evidence of regional causation. |
| **Campaigns** | Select win-back, second-purchase or high-value retention audiences and examine the customers and evidence behind each rule. These are rule-based segments using recorded history, not measured campaign effects. |
| **Purchase Lab** | Enter a new purchase or open a customer profile and review its history. The saved Logistic model provides return probability and decision; for predicted returners the Lasso model provides conditional spend. |
| **Local explanations** | Inspect SHAP drivers for the current purchase. Classification contributions explain model log-odds; Regression contributions explain raw conditional spending in EUR, with clipping handled separately. They are predictive attributions, not causal effects. |
| **Scenario comparisons** | Compare supported changes to history, amount or date against the original scenario. The interface recalculates associated inputs where implemented; changes are hypothetical and do not establish commercial feasibility or causal impact. |
| **Model insights** | Inspect global SHAP importance for each model and its reference cohort. Global importance describes that cohort, not a holdout score or the effect of intervention. |

[Webapp operations and architecture](webapp/README.md) provides the API and implementation details. No customer screenshots are included because distribution approval for them has not been established.

## Quick start: Windows

Use PowerShell and Python **3.14.5**. The approved models, SHAP references and Regression deliverable are included in the repository; their paths are listed [below](#required-files-and-deliverables).

```powershell
git -c core.longpaths=true clone https://github.com/brunophenriques/etai_group13.git
cd etai_group13
py -3.14 --version
# The version must be Python 3.14.5.
py -3.14 -m venv webapp/.venv
$py = '.\webapp\.venv\Scripts\python.exe'
& $py -m pip install -r webapp/requirements.txt
& $py -m pip check
& $py -B -m webapp.preflight --json
& $py -B -m webapp.submission_check --json
& $py -B -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Check <http://127.0.0.1:8000/api/capabilities> for both predictions and all four explanation capabilities. Press **Ctrl+C** in the server terminal to stop. From the project root, restart with:

```powershell
$py = '.\webapp\.venv\Scripts\python.exe'
& $py -B -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
```

## Quick start: macOS

Install Python **3.14.5** using an appropriate trusted Python distribution, then run the following in Terminal. These commands are documented equivalents; a clean macOS installation and inference have **not** been independently verified for this release. The required artifacts are included at the same relative paths as on Windows.

```bash
git clone https://github.com/brunophenriques/etai_group13.git
cd etai_group13
python3.14 --version
# The version must be Python 3.14.5.
python3.14 -m venv webapp/.venv
webapp/.venv/bin/python -m pip install -r webapp/requirements.txt
webapp/.venv/bin/python -m pip check
webapp/.venv/bin/python -B -m webapp.preflight --json
webapp/.venv/bin/python -B -m webapp.submission_check --json
webapp/.venv/bin/python -B -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> and check <http://127.0.0.1:8000/api/capabilities>. Press **Control+C** to stop. Restart from the repository root:

```bash
webapp/.venv/bin/python -B -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
```

## Classification commands

Run from the repository root after setup. Commands use new output names: writers refuse existing destinations. **Training** fits new pipelines on eligible historical training data; it is not required for prediction and should not overwrite approved artifacts. Serialized model hashes can differ between fits; verify provenance and predictions before using a new artifact.

Windows:

```powershell
$py = '.\webapp\.venv\Scripts\python.exe'
# Train new finalist pipelines, only when a new fit is intended.
& $py -B -m src.classification_delivery train --profile finalists --model catboost --output models/new_catboost.joblib
& $py -B -m src.classification_delivery train --profile finalists --model logistic_regression --output models/new_logistic.joblib
# Predict with the included saved pipelines; no training.
& $py -B -m src.classification_delivery predict --profile finalists --model catboost --output results/new_kaggle_catboost.csv
& $py -B -m src.classification_delivery predict --profile finalists --model logistic_regression --output results/new_logistic.csv
```

macOS:

```bash
# Train new finalist pipelines, only when a new fit is intended.
webapp/.venv/bin/python -B -m src.classification_delivery train --profile finalists --model catboost --output models/new_catboost.joblib
webapp/.venv/bin/python -B -m src.classification_delivery train --profile finalists --model logistic_regression --output models/new_logistic.joblib
# Predict with the included saved pipelines; no training.
webapp/.venv/bin/python -B -m src.classification_delivery predict --profile finalists --model catboost --output results/new_kaggle_catboost.csv
webapp/.venv/bin/python -B -m src.classification_delivery predict --profile finalists --model logistic_regression --output results/new_logistic.csv
```

Both CSVs contain `ID,repeat_purchase_90d` in sample-submission order. CatBoost's file is the Kaggle candidate; Logistic is the company and Regression-gate model. To use a newly fitted pipeline for prediction, provide its path with `--artifact` and compare against the historical submission before treating it as equivalent. Prediction alone does not submit to Kaggle.

## Regression commands

The operational [config.yaml](config.yaml) selects Lasso alpha **100**, the 90-day target and Logistic gate. Training writes a new model and manifest, and can take substantial time. Inference loads trusted saved models and never retrains. The `predict` command writes an all-ID combined CSV and a returners-only CSV from the same predictions.

Windows:

```powershell
$py = '.\webapp\.venv\Scripts\python.exe'
# New fit only; keep approved files intact.
& $py -B -m src.regression_delivery train --model models/new_lasso.joblib --manifest models/new_lasso.json
# Saved-model inference, using included artifacts and the configured hashes.
& $py -B -m src.regression_delivery predict --output results/new_combined.csv --returners-output results/new_regression_returners.csv
```

macOS:

```bash
# New fit only; keep approved files intact.
webapp/.venv/bin/python -B -m src.regression_delivery train --model models/new_lasso.joblib --manifest models/new_lasso.json
# Saved-model inference, using included artifacts and the configured hashes.
webapp/.venv/bin/python -B -m src.regression_delivery predict --output results/new_combined.csv --returners-output results/new_regression_returners.csv
```

The combined file contains all 986 IDs with `ID,repeat_purchase_90d,spend_next_90d`; spend is blank for predicted non-returners. The assignment's returners-only file has the same columns and only decision-1 rows: the verified local run has 768. Outputs are rounded to cents. The [final returners CSV](results/regression/final_returners_predictions.csv) is included in Git. Use a new destination on each run. To predict with a new fitted model, supply its `--model`, matching `--manifest` and independently verified `--regression-sha256`; the app itself uses its pinned runtime artifacts.

## Using the application

1. Open **Overview** and use the sidebar to select **Customers**, **Campaigns** or **Purchase Lab**. **Model insights** is linked from the Lab.
2. In **Customers**, search or filter, select a profile and review its purchase history and forecast. Explore coded territories from Overview; select a campaign to inspect its audience and criteria.
3. For a first purchase, open **Purchase Lab**, choose the new-customer flow and enter the purchase facts. For a returning customer, open a profile or choose the returning flow and review the supplied history before predicting. Missing or uncertain history must be reviewed rather than assumed to be zero.
4. Submit the purchase. Read return probability against the displayed threshold and decision. A spending amount is conditional on return and appears only for a predicted returner.
5. Inspect local drivers beside the forecast, then open **Model insights** for global explanations. SHAP is a model attribution relative to a reference, not a causal explanation.
6. Use supported comparison controls to change a scenario and compare its output with the original. Treat the result as sensitivity to the specified assumptions, not an outcome guarantee.
7. If a capability is unavailable, inspect `/api/capabilities` and the preflight output. Classification can remain available when Regression or a SHAP reference is missing.

## Configuration

[config.yaml](config.yaml) defines paths, seed, validation, models, thresholds, preprocessing and the operational `regression` profile. The separate [regression_training.yaml](regression_training.yaml) preserves the historical frozen training profile. The finalist settings are under `classification_delivery.finalists.models`; the operational Lasso settings and hashes are under `regression.delivery`.

Changes to model, preprocessing, feature selection or training parameters require a new fit and validation; changing configuration does not alter an already fitted pipeline. Prediction uses the threshold stored in the classifier, not an edited configuration value. Some operational paths and output destinations can be selected with CLI options without editing code; output paths must be new. The webapp requires artifacts matching its pinned identities.

The [Classification artifact manifest](webapp/artifact_manifest.json), [Regression manifest](webapp/regression_manifest.json) and [submission inventory policy](webapp/submission_allowlist.json) describe artifact identities and dependencies. Hash checks establish byte integrity against a trusted manifest; they do not prove provenance or grant distribution permission. See [Classification delivery](src/classification_delivery.py), [Regression delivery](src/regression_delivery.py) and [preflight](webapp/preflight.py).

## Required files and deliverables

| File | Repository-relative path | Purpose | In Git? | Separate provisioning? | Workflow |
| --- | --- | --- | --- | --- | --- |
| Training data | `Project_data/train.csv` | Mature training history and SHAP cohort | Yes | No | Training, application, explanations |
| Test data | `Project_data/test.csv` | 986 later purchases | Yes | No | Batch prediction |
| Customer catalogue | `Project_data/clientes.csv` | Customer profiles and coded regions | Yes | No | Webapp |
| Sample submission | `Project_data/sample_submission.csv` | Expected IDs and order | Yes | No | Batch prediction |
| Logistic model | `models/classification_finalists_logistic_regression.joblib` | Return probability and gate | Yes | No | Webapp and Regression |
| CatBoost model | `models/classification_finalists_catboost.joblib` | Classification competition model | Yes | No | Kaggle batch |
| Lasso model | `models/regression_candidate.joblib` | Conditional spending | Yes | No | Webapp and Regression |
| Classification SHAP reference | `webapp/artifacts/classification_explanations.json` | Local/global Classification explanations | Yes | No | Webapp explanations |
| Regression SHAP reference | `webapp/artifacts/regression_explanations.json` | Local/global Regression explanations | Yes | No | Webapp explanations |
| CatBoost CSV | `results/kaggle_submission_finalists_catboost.csv` | Recorded two-column candidate | Yes | No | Kaggle comparison/submission |
| Returners CSV | `results/regression/final_returners_predictions.csv` | 768-row conditional-spend deliverable | Yes | No | Regression delivery |

The approved artifacts and deliverables are included in the repository. Check their hashes against the manifests. The group must still confirm the final Kaggle receipt and inspect the submitted ZIP.

## Testing and verification

Use the same environment as above. Windows:

```powershell
$py = '.\webapp\.venv\Scripts\python.exe'
& $py -m pip check
& $py -B -m webapp.preflight --json
& $py -B -m webapp.submission_check --json
& $py -B -m pytest -q -p no:cacheprovider webapp/tests/test_api.py webapp/tests/test_combined.py webapp/tests/test_inference.py webapp/tests/test_preflight.py tests/test_regression_delivery.py
```

macOS:

```bash
webapp/.venv/bin/python -m pip check
webapp/.venv/bin/python -B -m webapp.preflight --json
webapp/.venv/bin/python -B -m webapp.submission_check --json
webapp/.venv/bin/python -B -m pytest -q -p no:cacheprovider webapp/tests/test_api.py webapp/tests/test_combined.py webapp/tests/test_inference.py webapp/tests/test_preflight.py tests/test_regression_delivery.py
```

Preflight checks model metadata and hashes; it does not validate the Regression SHAP reference. Use `/api/capabilities` after startup and inspect `classification`, `regression` and all four `explainability` statuses. The submission inventory is read-only and does not authorize distribution. Some tests use synthetic fits and some require private fixtures; skips are reported by pytest.

The local Windows run reported **120 passed, 3 skipped** in the focused suite. Loopback API checks exercised new and returning purchases and both explanation types. The complete webapp suite subsequently reported **245 passed, 2 skipped**. A final visual browser acceptance attempt could not run because the browser automation host was unavailable. Clean macOS and extracted-package testing remain open. To validate a newly generated CSV, compare its unique IDs and order against the sample and verify the CatBoost decisions or the Regression returner rows and amounts against the approved local references; do not treat an unverified output as a submission receipt.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Wrong Python version | Use exactly 3.14.5, recreate `webapp/.venv` and reinstall; the saved references check runtime versions. |
| Dependency installation fails | Check the Python version, package access and platform-compatible wheels; resolve the reported dependency before starting. macOS has not been independently tested. |
| Missing model | Restore the tracked file from a trusted checkout and check its hash against the manifest. |
| Hash mismatch | Compare the raw file hash with the trusted manifest; obtain the matching model/reference pair. Do not bypass the identity checks. |
| Missing SHAP reference | Restore the tracked reference and matching training data; restart and inspect `/api/capabilities`. |
| Port 8000 in use | Stop the existing server or launch with another free `--port`, then open that port. |
| Windows path too long | Clone to a short path and use `git -c core.longpaths=true clone ...`, as in the Windows quick start. |
| Output already exists | Choose a new `--output` / `--returners-output`; the delivery writers refuse overwrites. |
| Feature unavailable | Inspect capabilities, preflight errors and server logs; check versions, hashes, data and both model/reference files. |

## References

These publications provide context for techniques used in this project. The reports describe the actual implementation and its limitations. The two-part modelling reference is conceptual context for the classifier-gated spending design, not a claim that the project fitted Cragg's statistical model.

<a id="ref-akiba"></a>
- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2623–2631. [DOI](https://doi.org/10.1145/3292500.3330701).

<a id="ref-bergmeir"></a>
- Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences, 191*, 192–213. [DOI](https://doi.org/10.1016/j.ins.2011.12.028).

<a id="ref-breiman"></a>
- Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. [DOI](https://doi.org/10.1023/A:1010933404324).

<a id="ref-cox"></a>
- Cox, D. R. (1958). The regression analysis of binary sequences. *Journal of the Royal Statistical Society: Series B, 20*(2), 215–232. [DOI](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x).

<a id="ref-cragg"></a>
- Cragg, J. G. (1971). Some statistical models for limited dependent variables with application to the demand for durable goods. *Econometrica, 39*(5), 829–844. [DOI](https://doi.org/10.2307/1909582).

<a id="ref-guyon"></a>
- Guyon, I., Weston, J., Barnhill, S., & Vapnik, V. (2002). Gene selection for cancer classification using support vector machines. *Machine Learning, 46*, 389–422. [DOI](https://doi.org/10.1023/A:1012487302797). The project uses recursive feature elimination with its own estimator and temporal validation.

<a id="ref-kaufman"></a>
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15. [DOI](https://doi.org/10.1145/2382577.2382579).

<a id="ref-kursa"></a>
- Kursa, M. B., & Rudnicki, W. R. (2010). Feature selection with the Boruta package. *Journal of Statistical Software, 36*(11), 1–13. [DOI](https://doi.org/10.18637/jss.v036.i11).

<a id="ref-liu"></a>
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. *2008 Eighth IEEE International Conference on Data Mining*, 413–422. [DOI](https://doi.org/10.1109/ICDM.2008.17).

<a id="ref-lundberg"></a>
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*. [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).

<a id="ref-menze"></a>
- Menze, B. H., Kelm, B. M., Splitthoff, D. N., Koethe, U., & Hamprecht, F. A. (2011). On oblique random forests. *Machine Learning and Knowledge Discovery in Databases: ECML PKDD 2011*, 453–469. [Publication record](https://portal.fis.tum.de/de/publications/on-oblique-random-forests/).

<a id="ref-peng"></a>
- Peng, H., Long, F., & Ding, C. (2005). Feature selection based on mutual information: Criteria of max-dependency, max-relevance, and min-redundancy. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 27*(8), 1226–1238. [DOI](https://doi.org/10.1109/TPAMI.2005.159).

<a id="ref-prokhorenkova"></a>
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *Advances in Neural Information Processing Systems, 31*. [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html).

<a id="ref-tibshirani"></a>
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B, 58*(1), 267–288. [DOI](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x).

### Course materials

ETAI 2026/27 course material and the official project statement informed the assignment requirements. The material is course-provided; no lecturer attribution or public URL is asserted here.

## Project structure and documentation

```text
Project_data/          Training, test, catalogue and sample CSVs
src/                   Preprocessing, models, validation and terminal delivery
webapp/                FastAPI backend, frontend and app tests
docs/                  Reports, methodology and defense guide
scientific_evidence/   Portable Regression evidence
results/               Saved research results and local prediction destinations
experiments/           Research and diagnostic runners
tests/                 Pipeline and delivery tests
config.yaml            Operational configuration
regression_training.yaml  Frozen historical Regression profile
```

- **Data and preparation:** [EDA](docs/eda_findings.md), [imputation](docs/imputation.md), [feature engineering and selection](docs/feature_engineering_selection.md), [temporal validation](docs/temporal_validation.md), [anomaly scoring](docs/anomaly_score.md).
- **Models and evidence:** [Classification](docs/classification.md), [Regression](docs/regression.md), [scientific evidence](docs/SCIENTIFIC_EVIDENCE.md), [Regression methodology](scientific_evidence/regression/methodology.md).
- **Application and explainability:** [webapp guide](webapp/README.md), [Classification SHAP implementation](webapp/backend/explanations.py), [Regression SHAP implementation](webapp/backend/regression_explanations.py), [demonstration guide](docs/DEMONSTRATION_GUIDE.md).
- **Submission and defense:** [defense guide](docs/DEFENSE_GUIDE.md), [submission checklist](docs/SUBMISSION_CHECKLIST.md), [release review](docs/RELEASE_CONTENT_REVIEW.md), [documentation map](docs/README.md).
