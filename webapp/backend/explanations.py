"""Classification SHAP in the saved selected space; no fitting or raw-row storage.

Explicit reference preparation is a local CLI operation, never an HTTP operation.
The reference distribution is independent/interventional in transformed space.
"""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform

from .inference import ClassificationService, DEFAULT_ARTIFACT, PROJECT_ROOT
from .schemas import (
    Contribution, ExplanationBaseline, GlobalExplanation, GroupContribution,
    GroupImportance, Importance, LocalExplanation, Reconstruction, ReferenceCohort,
)

DEFAULT_REFERENCE = PROJECT_ROOT / "webapp/artifacts/classification_explanations.json"
METHOD = "shap.LinearExplainer/independent"
TOLERANCE = 1e-10
LOGGER = logging.getLogger(__name__)
NOTES = [
    "SHAP values are additive model log-odds contributions, not probability percentage points or causal effects.",
    "Independent transformed-feature reference; correlated and derived predictors can share information.",
    "Reference probability is sigmoid(mean reference log-odds), not mean predicted probability.",
    "Pre-2024 purchase-weighted reference; the frozen final model itself was fitted on later eligible data too. This is not independent performance evaluation.",
    "Missing inputs use saved preprocessing; their contributions do not establish effects of missingness.",
]
LABELS = {
    "Total a Pagar": "Amount paid", "Total Bruto": "Gross amount", "Total Liquido": "Net amount",
    "Total Imp_": "Tax amount", "Total Portes": "Shipping amount", "Total Desc_ Global": "Global discount",
    "Total Desc_ Linha": "Line discount", "Custo": "Purchase cost", "N_ Detalhes": "Line count",
    "invoice_count_current_purchase": "Invoice count", "days_since_previous_purchase": "Days since previous purchase",
    "customer_tenure_days": "Customer tenure", "prior_purchase_count": "Prior purchase count",
    "prior_total_spend": "Prior total spend", "prior_mean_purchase_value": "Prior mean purchase value",
    "prior_std_purchase_value": "Prior purchase value deviation", "prior_min_purchase_value": "Prior minimum purchase value",
    "prior_max_purchase_value": "Prior maximum purchase value", "prior_mean_gap_days": "Prior mean purchase gap",
    "prior_std_gap_days": "Prior purchase gap deviation", "payment_type": "Payment type",
    "warehouse": "Warehouse", "salesperson": "Salesperson", "commercial_zone": "Commercial zone",
    "document_series": "Document series", "transport_method": "Transport method",
    "purchase_month": "Purchase month", "purchase_day_of_week": "Purchase weekday (Monday=0)",
    "purchase_year": "Purchase year", "recency_ratio": "Recency / prior mean purchase gap",
    "purchases_per_year": "Prior purchases per tenure year (minimum tenure 30 days)",
    "value_vs_usual": "Amount paid / historical mean value", "recent_count_share": "90-day / 365-day purchase count",
    "discount_pct": "Line discount / gross amount", "value_per_line": "Net amount per line",
    "value_cv": "Prior value deviation / historical mean value",
    "avg_purchase_value_90d": "Average purchase value over 90 days",
    "avg_purchase_value_365d": "Average purchase value over 365 days",
    "avg_purchase_value_ratio": "90-day / 365-day average purchase value",
    **{f"days_until_{event}": f"Days until {event.replace('_', ' ').title()}" for event in ("easter", "christmas", "black_friday")},
    **{f"{kind}_{days}d": f"Prior {'purchases' if kind == 'purchase_count' else 'spend'} over {days} days"
       for kind in ("purchase_count", "spend") for days in (30, 90, 180, 365)},
}


class ExplanationUnavailable(RuntimeError):
    """Safe unavailable state; the classifier may still predict successfully."""


class ExplanationFailed(RuntimeError):
    """A numerical or inference check failed; no attribution may be returned."""


def dependency_versions():
    """Return versions affecting the fitted transform and SHAP calculation."""
    return {"python": platform.python_version(), **{name: version(name) for name in
            ("shap", "slicer", "numpy", "pandas", "scikit-learn", "scipy", "joblib")}}


def canonical(value):
    """Serialize deterministic finite metadata for its content fingerprint."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def feature_mapping(pipeline):
    """Map selected names via fitted branch/category order, never underscore parsing.

    Parameters:
        pipeline: Verified fitted TaskPipeline containing the exact encoder state.
    Returns:
        list[dict]: Selected predictor IDs, business groups and labels in model order.
    Raises:
        ValueError: Ambiguous, unsupported or misaligned fitted representation.
    """
    transformer = pipeline.features.transformer
    mapping = {}
    for branch, encoder, columns in transformer.transformers_:
        if branch == "remainder":
            if len(columns): raise ValueError("Unexpected remainder")
            continue
        names = transformer.get_feature_names_out()[transformer.output_indices_[branch]]
        if branch in ("categorical", "rare_categorical"):
            fitted = encoder.encoder_ if branch == "rare_categorical" else encoder
            if fitted.drop_idx_ is not None: raise ValueError("Unexpected dropped category")
            sources = [(column, str(category)) for column, categories in zip(columns, fitted.categories_, strict=True)
                       for category in categories]
        elif branch in ("numeric", "frequency"):
            sources = [(column, None) for column in columns]
        else:
            raise ValueError("Unsupported transformer branch")
        for name, (column, category) in zip(names, sources, strict=True):
            if column not in LABELS or str(name) in mapping: raise ValueError("Unmapped/duplicate feature")
            label = LABELS[column]
            mapping[str(name)] = {"feature_id": str(name), "group_id": column, "group_label": label,
                                  "label": label if category is None else f"{label}: {category}"}
    selected = list(pipeline.features.selected_features_)
    if len(selected) != 38 or selected != list(pipeline.model.feature_names_in_):
        raise ValueError("Selected model schema mismatch")
    return [mapping[name] for name in selected]


def make_explainer(model, background):
    """Create actual LinearExplainer without default background subsampling.

    Only feature means affect independent linear SHAP. At runtime a single row of
    stored means exactly preserves the approved empirical-reference calculation.
    """
    import shap
    return shap.LinearExplainer(model, shap.maskers.Independent(background, max_samples=len(background)))


def checked_values(explainer, model, values, means, expected_probability):
    """Compute actual SHAP and reject disagreement with independent mathematics.

    Parameters:
        explainer: SHAP LinearExplainer for this fitted estimator and reference.
        model: Actual fitted binary LogisticRegression.
        values: Selected transformed DataFrame in estimator order.
        means: Ordered reference means.
        expected_probability: Authoritative pipeline/service class-1 probabilities.
    Returns:
        tuple: SHAP matrix, decision scores and scalar reconstruction diagnostics.
    """
    import numpy as np
    from scipy.special import expit
    result = explainer(values)
    phi = np.asarray(result.values, dtype=float)
    analytical = model.coef_[0] * (values.to_numpy() - means)
    baseline = float(explainer.expected_value)
    expected_baseline = float(model.intercept_[0] + model.coef_[0] @ means)
    score = model.decision_function(values)
    errors = {"analytical_max_absolute_error": float(np.max(np.abs(phi - analytical))),
              "log_odds_residual": float(np.max(np.abs(baseline + phi.sum(axis=1) - score))),
              "probability_residual": float(np.max(np.abs(expit(baseline + phi.sum(axis=1)) - expected_probability)))}
    if (phi.shape != values.shape or not np.isfinite(phi).all()
            or not np.isfinite([baseline, expected_baseline, *errors.values()]).all()
            or abs(baseline - expected_baseline) > TOLERANCE or max(errors.values()) > TOLERANCE):
        raise ValueError("Explanation reconstruction mismatch")
    return phi, score, errors


def grouped_values(phi, mapping):
    """Sum signed contributions per purchase before any global absolute averaging."""
    import numpy as np
    groups = {}
    for index, item in enumerate(mapping):
        key = item["group_id"]
        if key not in groups: groups[key] = {"label": item["group_label"], "values": np.zeros(len(phi))}
        groups[key]["values"] += phi[:, index]
    return groups


def build_reference(classifier):
    """Prepare aggregate-only reference from pre-2024 predictors without any fit.

    Uses all 5,634 development purchases, not an outcome-balanced sample. Saved
    final preprocessing remains frozen, including its later-data fitted statistics.
    No holdout/test row is transformed and no target is passed into transformation.
    """
    import numpy as np
    from scipy.special import expit
    from src.data_loader import load_development_data
    from src.preprocessing import prepare_rows
    if not classifier.available: raise ExplanationUnavailable("Classifier unavailable")
    pipeline = classifier.pipeline
    cfg = pipeline.config
    data = prepare_rows(load_development_data(cfg), cfg)
    pp = pipeline.features.numeric.preprocessor
    if len(data) != 5634 or data[pp.date_].isna().any() or not data[pp.date_].lt("2024-01-01").all():
        raise ValueError("Unexpected development cohort")
    raw = data[[*pp.feature_columns_, pp.customer_, pp.date_]].copy()
    fingerprint = sha256(raw.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
    values = pipeline.features.transform(raw)
    if list(values.columns) != list(pipeline.model.feature_names_in_): raise ValueError("Feature order mismatch")
    means = values.mean(axis=0).to_numpy()
    explainer = make_explainer(pipeline.model, values)
    phi, _, errors = checked_values(explainer, pipeline.model, values, means, pipeline.predict(raw))
    mapping = feature_mapping(pipeline)
    groups = grouped_values(phi, mapping)
    baseline = float(explainer.expected_value)
    report = GlobalExplanation(model_id=classifier.model_id, reference_id="pending",
        cohort=ReferenceCohort(row_count=len(raw), date_min=str(raw[pp.date_].min().date()),
            date_max=str(raw[pp.date_].max().date()), date_rule="purchase_date < 2024-01-01", dataset_fingerprint=fingerprint),
        baseline=ExplanationBaseline(log_odds=baseline, reference_probability=float(expit(baseline))),
        importance=sorted([Importance(**item, mean_absolute_shap=float(np.abs(phi[:, i]).mean()))
                           for i, item in enumerate(mapping)], key=lambda x: (-x.mean_absolute_shap, x.feature_id)),
        groups=sorted([GroupImportance(group_id=key, label=value["label"], mean_absolute_shap=float(np.abs(value["values"]).mean()))
                       for key, value in groups.items()], key=lambda x: (-x.mean_absolute_shap, x.group_id)),
        versions=dependency_versions(), notes=NOTES)
    payload = {"format_version": 1, "model_sha256": sha256(classifier.path.read_bytes()).hexdigest(),
        "source_train_sha256": sha256((PROJECT_ROOT / cfg["paths"]["train"]).read_bytes()).hexdigest(),
        "selected_features": list(values.columns), "reference_means": means.tolist(), "mapping": mapping,
        "verification": errors, "global": report.model_dump(mode="json")}
    # Identity covers every field except its own value; no raw purchase records.
    payload["global"]["reference_id"] = "reference:sha256:" + sha256(canonical(payload)).hexdigest()
    return payload


def write_reference(classifier, destination=DEFAULT_REFERENCE):
    """Explicit exclusive creation; return path, never replace an existing artifact."""
    destination = Path(destination)
    if destination.exists(): raise FileExistsError("Reference exists; refusing to overwrite")
    payload = build_reference(classifier)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return destination


class ClassificationExplanationService:
    """One read-only SHAP instance per process; failure never disables prediction."""

    def __init__(self, classifier, reference_path=DEFAULT_REFERENCE):
        self.classifier, self.path = classifier, Path(reference_path)
        self.available = False
        self.reason = "Classification explanations are not initialized."
        self._initialized = False

    def initialize(self):
        """Validate aggregate provenance and recreate SHAP from stored means only."""
        if self._initialized: return
        self._initialized = True
        try:
            if not self.classifier.available: raise ValueError("Classifier unavailable")
            import numpy as np
            from scipy.special import expit
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            report = GlobalExplanation.model_validate(payload["global"])
            identity = payload["global"]["reference_id"]
            payload["global"]["reference_id"] = "pending"
            if identity != "reference:sha256:" + sha256(canonical(payload)).hexdigest(): raise ValueError("Reference fingerprint")
            pipeline = self.classifier.pipeline
            source = PROJECT_ROOT / pipeline.config["paths"]["train"]
            if (payload["format_version"] != 1 or report.model_id != self.classifier.model_id
                    or payload["model_sha256"] != self.classifier.model_id.split(":")[-1]
                    or payload["source_train_sha256"] != sha256(source.read_bytes()).hexdigest()
                    or report.versions != dependency_versions() or report.notes != NOTES
                    or payload["selected_features"] != list(pipeline.model.feature_names_in_)
                    or payload["mapping"] != feature_mapping(pipeline)
                    or report.cohort.row_count != 5634 or report.cohort.date_min != "2015-07-11"
                    or report.cohort.date_max != "2023-12-31"):
                raise ValueError("Reference provenance mismatch")
            means = np.asarray(payload["reference_means"], dtype=float)
            if means.shape != (38,) or not np.isfinite(means).all(): raise ValueError("Invalid means")
            mapping = payload["mapping"]
            if ([x.model_dump(include=set(mapping[0])) for x in sorted(report.importance, key=lambda x: payload["selected_features"].index(x.feature_id))] != mapping
                    or {x.group_id for x in report.groups} != {x["group_id"] for x in mapping}
                    or len(report.importance) != 38 or len(report.groups) != len({x["group_id"] for x in mapping})
                    or max(payload["verification"].values()) > TOLERANCE):
                raise ValueError("Invalid global schema")
            explainer = make_explainer(pipeline.model, means.reshape(1, -1))
            baseline = float(explainer.expected_value)
            if (abs(report.baseline.log_odds - baseline) > TOLERANCE
                    or abs(report.baseline.reference_probability - float(expit(baseline))) > TOLERANCE):
                raise ValueError("Invalid baseline")
            self.means, self.mapping, self.explainer, self.report = means, mapping, explainer, report
            self.available = True
            self.reason = "Actual linear SHAP and compatible pre-2024 reference are ready."
        except Exception as error:
            LOGGER.error("Classification SHAP unavailable (%s)", type(error).__name__)
            self.reason = "Classification explanations are unavailable: the reference or SHAP environment is absent or incompatible. Prediction readiness is separate."

    def global_summary(self):
        """Return immutable aggregate DTO data, never cohort-level records."""
        if not self.available: raise ExplanationUnavailable(self.reason)
        return self.report.model_copy(deep=True)

    def explain(self, request):
        """Explain exactly the validated purchase; return only checked actual SHAP."""
        from .inference import InputError, ModelUnavailable, validate_purchase_context
        validate_purchase_context(request)
        if not self.available: raise ExplanationUnavailable(self.reason)
        try:
            classification, diagnostics = self.classifier.predict(request)
            values = self.classifier.explanation_context(request)
            phi, score, errors = checked_values(self.explainer, self.classifier.pipeline.model,
                values, self.means, [classification.probability])
            groups = grouped_values(phi, self.mapping)
            return LocalExplanation(model_id=self.classifier.model_id, reference_id=self.report.reference_id,
                classification=classification, baseline=self.report.baseline, log_odds=float(score[0]),
                reconstruction=Reconstruction(tolerance=TOLERANCE, **errors),
                contributions=[Contribution(**item, transformed_value=float(values.iloc[0, i]),
                    reference_mean=float(self.means[i]), coefficient=float(self.classifier.pipeline.model.coef_[0, i]),
                    contribution=float(phi[0, i])) for i, item in enumerate(self.mapping)],
                groups=[GroupContribution(group_id=key, label=value["label"], contribution=float(value["values"][0]))
                        for key, value in groups.items()], diagnostics=[*diagnostics, *NOTES])
        except (InputError, ModelUnavailable):
            raise
        except Exception as error:
            LOGGER.error("Classification SHAP failed (%s)", type(error).__name__)
            raise ExplanationFailed("The explanation could not be verified. No contributions were returned.") from None


def main():
    """Explicit local reference preparation; no training or existing-file replacement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--output", type=Path, default=DEFAULT_REFERENCE)
    args = parser.parse_args()
    classifier = ClassificationService(DEFAULT_ARTIFACT)
    classifier.initialize()
    path = write_reference(classifier, args.output)
    print(f"Created aggregate SHAP reference: {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
