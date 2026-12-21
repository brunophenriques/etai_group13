# Release content review and clean-install plan

## Related Source Files

| File | Responsibility | Key functions / classes |
| --- | --- | --- |
| [preflight.py](../webapp/preflight.py) | Check required artifacts | `check` |
| [classification_delivery.py](../src/classification_delivery.py) | Saved classifier delivery | `train_classifier`, `write_submission` |
| [main.py](../webapp/backend/main.py) | Application endpoints | `create_app`, `predict_combined` |
| [regression_training.yaml](../regression_training.yaml) | Frozen Regression training settings | Configuration |

## Contents

- [Findings and proposed release content](#findings-and-proposed-release-content)
- [Release-only documentation and link closure](#release-only-documentation-and-link-closure)
- [Kaggle and combined CSV reconciliation](#kaggle-and-combined-csv-reconciliation)
- [Distribution decision checklist](#distribution-decision-checklist)
- [Runtime identities and secure provisioning](#runtime-identities-and-secure-provisioning)
- [Installation and verification](#installation-and-verification)
- [Remaining gates](#remaining-gates)

**Historical release review:** the owner subsequently authorized public inclusion, and the approved runtime artifacts and Regression CSV are now tracked. The following is the original pre-release review and its previous privacy and provisioning proposals, not the current installation guide. Use the [root README](../README.md) and [submission checklist](SUBMISSION_CHECKLIST.md) for current instructions. This is a proposed review manifest, not an instruction to copy, publish or ZIP files. The [machine-readable file-by-file review](RELEASE_MANIFEST.json) enumerates the inventory snapshot and its hashes; inclusion categories and exclusions are recommendations, not distribution permission. The initial local Phase 10B baseline was `3c672d995155e631f9387b4737b323079aa088c8`: 386 tracked source candidates and four private runtime candidates. The review document and a release-only results-index variant are included in the manifest snapshot; the manifest itself is one additional proposed file and cannot contain its own final hash.

## Findings and proposed release content

| Classification | Recommendation | Evidence / limitation |
| --- | --- | --- |
| Source, configurations, tests and docs | Keep reviewed tracked `src/`, `experiments/`, `tests/`, `webapp/`, `docs/`, `config.yaml`, `regression_training.yaml`, requirements and Git attributes, subject to private-content review. | The file-by-file manifest identifies each baseline path and raw SHA-256. `config.yaml` is metadata, even though the current inventory labels it as a dataset. |
| Essential scientific evidence | Keep the Classification baseline and five finalist development/2024 aggregate directories, configuration snapshots and [Classification report](classification.md); keep the [Regression evidence set](../scientific_evidence/regression/README.md), [EDA summary](eda_findings.md), [Regression report](regression.md), [temporal](temporal_validation.md) and [selection](feature_engineering_selection.md) guides. | Preserve train/validation context and source hashes. The 2024 comparisons were previously consulted; the corrected pooled Regression result is not the final candidate's holdout score. |
| Supporting research | Review and retain relevant feature-selection votes, imputation, temporal drift/window, calibration and comparison summaries. | Different configurations and years cannot be silently merged. Some additional historical material may be needed to defend choices; the per-file manifest marks it as supporting rather than automatically dropping it. |
| Redundant or obsolete records | The old `results/experiment_index.csv` and `results/organization_manifest.json` refer to an earlier directory scheme. Nine historical `.log` files are not needed to substantiate the aggregate results. | Recommend omitting logs from an external release; eight contain developer-home paths, including one UTF-16 log. Assess whether obsolete indices are needed for historical provenance. Do not delete the originals. |
| Row-level predictions | Hold all eight historical Kaggle submission CSVs, `results/imputation_selection/previous_24_combinations/selected_oof_predictions.csv`, and `results/threshold_diagnostics_2026-11-24_22-07-41-158504/validation_predictions.csv` from public distribution until specifically approved. | The CSVs are already tracked; identifying them in a dry-run inventory does not grant permission to republish. An anonymized modelling-row ID is not a guarantee of non-identifiability. |
| Notebook outputs and images | Hold `notebooks/eda.ipynb` and `notebooks/feature enginnering and selection.ipynb` pending review or an approved sanitized release copy. Review all other notebook outputs and three result PNGs before inclusion. | Static inspection found saved customer/transaction tables in the two named notebooks. The Classification modelling notebook is important because its saved cells support threshold-selected scores, so do not simply discard it without preserving that evidence. No image/OCR privacy review was completed. |
| Raw data | `Project_data/train.csv`, `test.csv`, `clientes.csv` and `sample_submission.csv` are separate distribution decisions. | `train.csv` and catalogue contain transaction/customer information. Public availability alone does not establish a right to redistribute. The accepted references require the exact train bytes and hash. |
| Four fitted artifacts | Private provision only, subject to authorization: Classification model/reference and Regression model/reference at the fixed paths below. | Saved models include fitted customer history; SHAP files contain reference information. Never commit or publish them by implication. |

A static review read each of the baseline inventory's text candidates, including the two UTF-16 logs, and classified each path; it checked common credential/token shapes, email-like strings and developer-home paths without emitting matched values. The initial pass found no matches to the specific credential/token or email patterns, but this is **not a security certification**: encoded secrets, images, notebook image outputs, indirect identifiers and novel formats require manual review. Three standalone result PNGs and embedded notebook images were not visually inspected. Eight logs contain local home paths. The current source inventory retains 244 historical result files for backwards compatibility, all flagged for distribution review; it is not the recommended public allowlist.

## Release-only documentation and link closure

In the original baseline, five Markdown links targeted proposed-withheld outputs: one to the EDA notebook, three to historical Kaggle CSVs from `results/README.md`, and one to the Logistic CSV from `webapp/README.md`. The active audit and webapp documentation now identify the protected paths without requiring those files as Markdown links. The original `results/README.md` remains unchanged; a new, link-free [release-only results-index variant](release_overrides/RESULTS_README.md) describes the same evidence paths without linking withheld predictions. Subject to explicit release review, a future packager can map that variant to `results/README.md` **inside a new release copy**, leaving the original working-tree file untouched. No ZIP or replacement has been made here.

The proposed manifest records that destination mapping. An in-memory path-only simulation withheld the ten row-level CSVs, two sensitive notebooks and nine logs, assumed approved private datasets/artifacts were provisioned, and used the proposed results-index variant: 340 local Markdown links had no missing target paths. This did not create or extract a package, validate heading anchors, inspect external URLs or establish permission. Link closure must be checked again in the actual extracted package, after all privacy, source, artifact and documentation decisions; the selected-threshold Classification notebook and all other retained outputs require individual review. If the team instead authorizes some protected files for private delivery, re-evaluate the exact final selection and links.

## Kaggle and combined CSV reconciliation

`config.yaml` and `src.classification_delivery.delivery_config` establish the named legacy/finalist output conventions. All eight existing `results/kaggle_submission*.csv` files were inspected without predicting: each has 986 binary labels in sample-ID order. A filename and profile configuration identify the *recorded* pairing; they do not prove a specific current leaderboard submission or, without the corresponding verified fitted binary, recreate the historical run.

| CSV | Recorded profile / threshold | Reported public score or role | Runtime traceability |
| --- | --- | --- | --- |
| `kaggle_submission_finalists_logistic_regression.csv` | Finalist Logistic, 0.425 | 0.79136; company/application recommendation | The provisioned verified Logistic model and Phase 9B/9C baselines previously matched its IDs and decisions. CSV SHA-256 `acc2d0b8e7002f9b325ae5b48e1d3fbe683e80f652ce7b4ac405c04a2d3ae112`. |
| `kaggle_submission_finalists_catboost.csv` | Finalist CatBoost, 0.450 | 0.80303; historical five-finalist Kaggle recommendation | Historical report and profile name support pairing. The finalist CatBoost binary is not provisioned in this checkout; its current hash/output was not reverified. CSV SHA-256 `30861b3482c2c4087676dafcf36140101f45f9699592d046048176c786d2a494`. |
| `kaggle_submission_finalists_hist_gradient_boosting.csv` | Finalist Histogram Gradient Boosting, 0.450 | 0.78802, historically reported | Profile/filename pairing; fitted finalist binary absent locally. |
| `kaggle_submission_finalists_random_forest.csv` | Finalist Random Forest, 0.425 | 0.77750, historically reported | Profile/filename pairing; fitted finalist binary absent locally. |
| `kaggle_submission_finalists_oblique_random_forest.csv` | Finalist Oblique Random Forest, 0.500 | 0.76530, historically reported | Different configuration from the earlier oblique submission. |
| `kaggle_submission.csv` | Legacy Random Forest, configured default | Earlier submission | Historical pairing only; legacy binary absent locally. |
| `kaggle_submission_catboost.csv` | Legacy CatBoost, 0.425 | Earlier submission | Distinct from finalist CatBoost; legacy binary absent locally. |
| `kaggle_submission_oblique_random_forest.csv` | Legacy Oblique Random Forest, 0.500 | Earlier project record reported as 0.81025 | Not the finalist oblique configuration; legacy binary absent locally. |

The local, untracked `phase9c_combined_verification.csv` is verification evidence, not an approved final academic file. The previously checked 986 rows align with the Logistic baseline: 768 predicted returners have conditional spend and 218 non-returners have blank spend. Decide whether this is the intended academic output, whether distribution is lawful and whether a separately approved final output is needed. The team must choose the final Kaggle model, confirm the account-level receipt and the model/CSV identity, and designate the GitHub target. No Kaggle or GitHub account was accessed here. The standalone Classification CLI directly loads a supplied joblib; it does not itself enforce the web service's model-hash guard. Preflight and trusted artifact verification must precede its use.

## Distribution decision checklist

Before any final packaging or publication, an authorized group member must decide and record:

1. Intended recipients and repository visibility; rights to redistribute the four raw datasets, row-level outputs and fitted customer-history data.
2. Whether the two notebooks with saved customer rows can be included, or an approved release-only sanitized copy must be prepared and verified without overwriting the originals. Review remaining notebook outputs/images and all aggregate evidence for disclosure risk.
3. Whether any row-level CSV is needed outside the private Kaggle submission. Obtain explicit permission before inclusion; verify the selected CSV and receipt. Preserve original historical files.
4. Whether to retain or omit old logs and obsolete indices. If omitting a file referenced by a retained document, prepare a reviewed release-only document or privately provision the referenced file; do not silently ship broken links.
5. A secure, separately approved channel for the four private artifacts and exact dataset bytes, including recipient access, local permissions, integrity verification and deletion/retention policy.
6. Confirmation of no credential leaks and of the final repository visibility. Pattern scans cannot substitute for manual review, access controls or legal/academic permission.

## Runtime identities and secure provisioning

A source-only clone omits the four Git-ignored private files. The local inventory verifies their hashes and Regression SHAP metadata, but `full_runtime_ready` is a local metadata/hash status, not proof of an extracted clean-clone execution. Provision only from a trusted source into a protected local checkout; `.gitignore` is not access control. Verify `Project_data/train.csv` separately against `93963c048b6be0da2b932714e938961c087db6aa6144903fbb3042bbdb37e5b5`; the stored Classification and Regression SHAP references depend on it. `.gitattributes` preserves its required CRLF bytes. Review distribution rights for all four datasets before transfer.

| Repo-relative destination | Required SHA-256 |
| --- | --- |
| `models/classification_finalists_logistic_regression.joblib` | `28776a6845a2f5af06ef9ad2dc2028edf643aa6eda8c4ab079f8354a014bc5c7` |
| `webapp/artifacts/classification_explanations.json` | `d4848dc13c8ff1a749ab03d00955a828d039097bd01a7e318d338238427b8ad8` |
| `models/regression_candidate.joblib` | `5bf21c88d91bd653dd54dd1f8322a19b232c11cddc65e0ed7f14c61d4ff6ce95` |
| `webapp/artifacts/regression_explanations.json` | `0cd759072d55a7b302e70ca7ccb6a777e4eee7c62bbcc47c5051d3b3408b10d9` |

Regression SHAP independently verifies the selected schema, model/source identity and dependency versions. `webapp.preflight` verifies Classification and Regression model prerequisites but **does not** validate the Regression SHAP reference; `webapp.submission_check` and the initialized explanation service check it separately. Missing Regression preserves standalone Classification. A hash comparison against a compromised manifest does not authenticate origin: obtain the artifacts and pinned identities through a trusted channel.

### Historical Windows provisioning example (superseded)

Run from the root of a protected checkout. The private source folder must have the same relative `models/` and `webapp/artifacts/` layout. This checks all source hashes before copying, uses exclusive creation, verifies destination hashes and never overwrites an existing artifact. It is an instruction for an authorized developer, not something executed by this review.

```powershell
$privateRoot = Read-Host 'Trusted private artifact root'
$items = @(
  @{Path='models/classification_finalists_logistic_regression.joblib'; Hash='28776a6845a2f5af06ef9ad2dc2028edf643aa6eda8c4ab079f8354a014bc5c7'},
  @{Path='webapp/artifacts/classification_explanations.json'; Hash='d4848dc13c8ff1a749ab03d00955a828d039097bd01a7e318d338238427b8ad8'},
  @{Path='models/regression_candidate.joblib'; Hash='5bf21c88d91bd653dd54dd1f8322a19b232c11cddc65e0ed7f14c61d4ff6ce95'},
  @{Path='webapp/artifacts/regression_explanations.json'; Hash='0cd759072d55a7b302e70ca7ccb6a777e4eee7c62bbcc47c5051d3b3408b10d9'}
)
$scope = Read-Host 'Enter C for Classification only, or A for all four artifacts'
if ($scope -eq 'C') { $items = $items[0..1] }
elseif ($scope -ne 'A') { throw 'Choose C or A.' }
foreach ($item in $items) {
  $src = Join-Path $privateRoot $item.Path
  if ((Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash -ne $item.Hash) { throw "Source hash mismatch: $($item.Path)" }
  if (Test-Path -LiteralPath $item.Path) { throw "Destination exists: $($item.Path)" }
}
foreach ($item in $items) {
  $src = Join-Path $privateRoot $item.Path
  $dst = [System.IO.Path]::GetFullPath($item.Path)
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
  [System.IO.File]::Copy((Resolve-Path -LiteralPath $src).Path, $dst, $false)
  if ((Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash -ne $item.Hash) { throw "Destination hash mismatch: $($item.Path)" }
}
```

If a source changes during copying or a copy is interrupted, stop and investigate; do not overwrite or use a mismatched file. Standalone Classification can be provisioned independently with only its model and reference, with Regression capability unavailable until separately provisioned.

### Historical macOS provisioning example (superseded)

From the protected checkout, supply the root of a trusted private source with the same relative layout. The Python standard library is used only to check/copy already approved bytes and rejects existing destinations. The command has not been executed on macOS.

```bash
python3.14 - <<'PY'
from pathlib import Path
from hashlib import sha256
root = Path(input('Trusted private artifact root: ').strip())
items = {
    'models/classification_finalists_logistic_regression.joblib': '28776a6845a2f5af06ef9ad2dc2028edf643aa6eda8c4ab079f8354a014bc5c7',
    'webapp/artifacts/classification_explanations.json': 'd4848dc13c8ff1a749ab03d00955a828d039097bd01a7e318d338238427b8ad8',
    'models/regression_candidate.joblib': '5bf21c88d91bd653dd54dd1f8322a19b232c11cddc65e0ed7f14c61d4ff6ce95',
    'webapp/artifacts/regression_explanations.json': '0cd759072d55a7b302e70ca7ccb6a777e4eee7c62bbcc47c5051d3b3408b10d9',
}
scope = input('Enter C for Classification only, or A for all four artifacts: ').strip().upper()
if scope == 'C':
    items = dict(list(items.items())[:2])
elif scope != 'A':
    raise ValueError('Choose C or A.')
checked = {}
for name, expected in items.items():
    data = (root / name).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'Source hash mismatch: {name}')
    if Path(name).exists():
        raise FileExistsError(name)
    checked[name] = data
for name, data in checked.items():
    dest = Path(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as f:
        f.write(data)
    if sha256(dest.read_bytes()).hexdigest() != items[name]:
        raise ValueError(f'Destination hash mismatch: {name}')
PY
```

## Installation and verification

Python **3.14.5** is required by the runtime manifest. The pinned Windows web environment uses NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, SHAP 0.54.1 and SciPy 1.18.1; `webapp/requirements.txt` includes the root requirements. The Phase 8J reproduction used Python 3.14.5 with NumPy 2.5.4 and pandas 3.0.6 instead. `pip check` passed on the existing local Windows environments, but a fresh install and macOS native wheels/imports/inference have not been tested for this release. Native build tools or compatible wheels and filesystem support for hard links may be needed; resolve actual install failures before claiming compatibility. Node and a standard Edge installation are needed only for the existing optional browser test, which also expects untracked local Phase 9B evidence.

Windows, from the checkout (installation is for the developer to execute after reviewing the dependency sources):

```powershell
py -3.14 -m venv webapp/.venv
$py = '.\webapp\.venv\Scripts\python.exe'
& $py --version  # Must report exactly Python 3.14.5.
& $py -m pip install -r webapp/requirements.txt
& $py -B -m pip check
& $py -B -m webapp.preflight --json
& $py -B -m webapp.submission_check --json
& $py -B -m pytest -q -p no:cacheprovider tests/test_regression_log_clipped.py tests/test_regression_evidence.py webapp/tests/test_submission_check.py
& $py -B -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
```

macOS equivalents, pending actual platform verification:

```bash
python3.14 -m venv webapp/.venv
webapp/.venv/bin/python --version  # Must report exactly Python 3.14.5.
webapp/.venv/bin/python -m pip install -r webapp/requirements.txt
webapp/.venv/bin/python -B -m pip check
webapp/.venv/bin/python -B -m webapp.preflight --json
webapp/.venv/bin/python -B -m webapp.submission_check --json
webapp/.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_regression_log_clipped.py tests/test_regression_evidence.py webapp/tests/test_submission_check.py
webapp/.venv/bin/python -B -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/api/capabilities` for initialized service readiness. A hash-only preflight cannot establish model loading or numerical predictions. The full relevant pytest suite and browser acceptance are separate user-run decisions, and were not repeated during this review. If a check fails, retain and share the output for diagnosis.

### Training and batch commands: explicit actions only

Training is expensive and is not required for a demo or to verify accepted artifacts. These commands illustrate the required terminal interface for a separately authorized new fit; they write to absent destinations and do not replace the approved candidates:

```powershell
& $py -B -m src.classification_delivery train --profile finalists --model logistic_regression --output models/NEW_classification.joblib
& $py -B -m src.train_regression_candidate --fit --alpha 100 --output-dir models/NEW_regression_run
```

Saved-model prediction also writes new customer-level CSVs; use only after authorization and with new paths:

```powershell
& $py -B -m src.classification_delivery predict --profile finalists --model logistic_regression --artifact models/classification_finalists_logistic_regression.joblib --output results/NEW_classification.csv
& $py -B -m webapp.combined_delivery --output results/NEW_combined.csv
```

On macOS replace `& $py` with `webapp/.venv/bin/python`; arguments are otherwise identical. Atomic publication requires hard-link support. Do not regenerate outputs merely for this review.

## Remaining gates

Before release, choose the final Kaggle artifact and confirm its receipt and approved model identity; decide distribution permissions for data, models and the proposed academic ZIP; review/sanitize the notebooks and linked sensitive outputs; confirm the target-construction discrepancies with the data owner if possible; complete peer-reviewed source checking; test a clean Windows and a clean macOS checkout and the extracted ZIP; and confirm the final GitHub destination and access. The original complete Regression research remains in a separate local worktree, so the portable projection does not prove every historical detail. The 2025 competition test labels are unavailable and no final Regression test RMSE/MAE/R2 can be claimed.
