"""Regression SHAP for the frozen conditional-EUR Lasso."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from .inference import PROJECT_ROOT
from .regression import RegressionService, EXPECTED_HASH

REFERENCE = PROJECT_ROOT / "webapp/artifacts/regression_explanations.json"
TOLERANCE = 1e-8
METHOD = "shap.LinearExplainer/independent"
DATA_HASH = "93963c048b6be0da2b932714e938961c087db6aa6144903fbb3042bbdb37e5b5"
REFERENCE_HASH = "afce3f07d2dca7a3c1b13decceb4cb5c1a51572b2451dde31457986b7205bc8f"


def versions():
    return {"python": platform.python_version(), **{name: version(name) for name in
            ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "shap", "slicer")}}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def feature_groups(pipeline):
    transformer = pipeline.features.transformer
    mapping = {}
    for branch, encoder, columns in transformer.transformers_:
        if branch == "remainder":
            if len(columns):
                raise ValueError("Unexpected remainder")
            continue
        names = transformer.get_feature_names_out()[transformer.output_indices_[branch]]
        if branch in ("categorical", "rare_categorical"):
            fitted = encoder.encoder_ if branch == "rare_categorical" else encoder
            if fitted.drop_idx_ is not None:
                raise ValueError("Dropped categories are unsupported")
            groups = [column for column, categories in zip(columns, fitted.categories_, strict=True)
                      for _ in categories]
        elif branch in ("numeric", "frequency"):
            groups = list(columns)
        else:
            raise ValueError("Unknown fitted encoder branch")
        for name, group in zip(names, groups, strict=True):
            if str(name) in mapping:
                raise ValueError("Ambiguous feature mapping")
            mapping[str(name)] = str(group)
    selected = list(pipeline.model.feature_names_in_)
    if selected != list(pipeline.selected_features_) or len(selected) != 34:
        raise ValueError("Regression feature order mismatch")
    return [mapping[name] for name in selected]


def make_explainer(model, background):
    import shap
    return shap.LinearExplainer(model, shap.maskers.Independent(background, max_samples=len(background)))


def checked_explanations(pipeline, values, means, explainer):
    import numpy as np
    if list(values.columns) != list(pipeline.model.feature_names_in_):
        raise ValueError("Feature order mismatch")
    result = explainer(values)
    phi = np.asarray(result.values, dtype=float)
    raw = np.asarray(pipeline.model.predict(values), dtype=float)
    baseline = float(explainer.expected_value)
    analytical = (values.to_numpy() - means) * pipeline.model.coef_
    errors = {
        "analytical": float(np.max(np.abs(phi - analytical))),
        "raw_reconstruction": float(np.max(np.abs(baseline + phi.sum(axis=1) - raw))),
    }
    if phi.shape != values.shape or not np.isfinite(phi).all() or not np.isfinite(raw).all() or max(errors.values()) > TOLERANCE:
        raise ValueError("Regression SHAP reconstruction failed")
    return phi, raw, baseline, errors


def build_reference(regression):
    import numpy as np
    import pandas as pd
    if not regression.available:
        raise ValueError("Regression unavailable")
    path = PROJECT_ROOT / "Project_data/train.csv"
    if sha256(path.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError("Reference source fingerprint mismatch")
    data = pd.read_csv(path)
    data["purchase_date"] = pd.to_datetime(data["purchase_date"], errors="coerce")
    data = data.loc[data.purchase_date.lt("2024-01-01") & data.repeat_purchase_90d.eq(1)
                    & data.spend_next_90d.notna()].copy()
    if len(data) != 2997:
        raise ValueError("Unexpected reference population")
    pipeline = regression.pipeline
    raw = data.drop(columns=["repeat_purchase_90d", "spend_next_90d"])
    with regression._lock:
        values = pipeline.features.transform(raw)
    means = values.mean(axis=0).to_numpy()
    explainer = make_explainer(pipeline.model, values)
    phi, raw_prediction, baseline, errors = checked_explanations(pipeline, values, means, explainer)
    groups = feature_groups(pipeline)
    feature_importance = np.mean(np.abs(phi), axis=0)
    grouped = {group: float(np.mean(np.abs(phi[:, [i for i, g in enumerate(groups) if g == group]].sum(axis=1))))
               for group in dict.fromkeys(groups)}
    payload = {
        "format_version": 1, "model_sha256": EXPECTED_HASH, "source_train_sha256": DATA_HASH,
        "method": METHOD, "units": "EUR", "selected_features": list(values.columns),
        "groups": groups, "reference_means": means.tolist(), "baseline_eur": baseline,
        "cohort": {"rows": len(data), "rule": "purchase_date < 2024-01-01 and actual return with known spend",
                   "date_min": str(data.purchase_date.min().date()), "date_max": str(data.purchase_date.max().date()),
                   "weighting": "purchase"},
        "versions": versions(), "verification": errors,
        "global_importance_eur": {name: float(value) for name, value in zip(values.columns, feature_importance)},
        "global_group_importance_eur": grouped,
        "notes": ["Conditional on return; not unconditional revenue or causal effects.",
                  "Independent-feature SHAP in transformed space; correlated predictors share information.",
                  "Reference cohort predates 2024; fitted candidate also used later mature training purchases.",
                  "Contributions reconstruct the raw Lasso output before nonnegative clipping."],
    }
    payload["reference_id"] = "regression-reference:sha256:" + sha256(canonical(payload)).hexdigest()
    return payload


def write_reference(regression, destination=REFERENCE):
    from src.classification_delivery import write_atomic
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Reference already exists")
    payload = build_reference(regression)
    write_atomic(destination, lambda path: path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"))
    return destination


class RegressionExplanationService:
    def __init__(self, regression, reference_path=REFERENCE):
        self.regression, self.path = regression, Path(reference_path)
        self.available = False
        self.reason = "Regression explanation reference unavailable"

    def initialize(self):
        try:
            import numpy as np
            if not self.regression.available:
                raise ValueError("Regression unavailable")
            reference_bytes = self.path.read_bytes()
            if sha256(reference_bytes).hexdigest() != REFERENCE_HASH:
                raise ValueError("Reference file fingerprint mismatch")
            payload = json.loads(reference_bytes)
            identity = payload.pop("reference_id")
            if identity != "regression-reference:sha256:" + sha256(canonical(payload)).hexdigest():
                raise ValueError("Reference hash mismatch")
            pipeline = self.regression.pipeline
            source = PROJECT_ROOT / "Project_data/train.csv"
            if (payload["model_sha256"] != EXPECTED_HASH or payload["source_train_sha256"] != DATA_HASH
                    or sha256(source.read_bytes()).hexdigest() != DATA_HASH
                    or payload["method"] != METHOD or payload["units"] != "EUR"
                    or payload["versions"] != versions() or payload["cohort"]["rows"] != 2997
                    or payload["cohort"]["rule"] != "purchase_date < 2024-01-01 and actual return with known spend"
                    or payload["selected_features"] != list(pipeline.model.feature_names_in_)
                    or payload["groups"] != feature_groups(pipeline)):
                raise ValueError("Reference provenance mismatch")
            means = np.asarray(payload["reference_means"], dtype=float)
            if means.shape != (34,) or not np.isfinite(means).all():
                raise ValueError("Invalid reference means")
            explainer = make_explainer(pipeline.model, means.reshape(1, -1))
            if abs(float(explainer.expected_value) - payload["baseline_eur"]) > TOLERANCE:
                raise ValueError("Invalid reference baseline")
            payload["reference_id"] = identity
            self.payload, self.means, self.explainer = payload, means, explainer
            self.available = True
            self.reason = "Regression explanations available"
        except Exception:
            self.available = False

    def explain_frame(self, frame):
        if not self.available:
            raise ValueError(self.reason)
        import numpy as np
        import pandas as pd
        pipeline = self.regression.pipeline
        with self.regression._lock:
            # Isolate requests: mixed missing/numeric customer IDs otherwise
            # change pandas' join-key dtype in the fitted history lookup.
            rows = []
            predictions = []
            for index in range(len(frame)):
                row = frame.iloc[[index]].copy()
                if "customer_id" in row and row["customer_id"].notna().all():
                    history_dtype = pipeline.features.numeric.preprocessor.history_["customer_id"].dtype
                    row["customer_id"] = row["customer_id"].astype(history_dtype)
                rows.append(pipeline.features.transform(row))
                predictions.append(pipeline.predict(row)[0])
            values = pd.concat(rows, ignore_index=True)
            phi, raw, baseline, errors = checked_explanations(pipeline, values, self.means, self.explainer)
            predicted = np.asarray(predictions, dtype=float)
        clipped = np.maximum(raw, 0)
        if not np.isfinite(predicted).all() or not np.allclose(predicted, clipped, rtol=0, atol=TOLERANCE):
            raise ValueError("Regression prediction mismatch")
        output = []
        groups = self.payload["groups"]
        for row in range(len(values)):
            contributions = [{"feature": name, "group": group, "contribution_eur": float(phi[row, i])}
                             for i, (name, group) in enumerate(zip(values.columns, groups))]
            grouped = {group: float(sum(phi[row, i] for i, g in enumerate(groups) if g == group))
                       for group in dict.fromkeys(groups)}
            output.append({"status": "available", "currency": "EUR", "model_id": "regression/lasso:sha256:" + EXPECTED_HASH,
                           "reference_id": self.payload["reference_id"], "baseline_eur": baseline,
                           "raw_prediction_eur": float(raw[row]), "clipping_adjustment_eur": float(clipped[row] - raw[row]),
                           "conditional_spend_90d": float(clipped[row]), "contributions": contributions,
                           "groups": grouped, "reconstruction_tolerance": TOLERANCE, "errors": errors,
                           "notes": self.payload["notes"]})
        return output

    def global_summary(self):
        if not self.available:
            raise ValueError(self.reason)
        return {key: self.payload[key] for key in ("reference_id", "model_sha256", "method", "units", "cohort",
                                                     "global_importance_eur", "global_group_importance_eur", "notes")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REFERENCE)
    args = parser.parse_args()
    regression = RegressionService()
    regression.initialize()
    print("Created", write_reference(regression, args.output))


if __name__ == "__main__":
    main()
