"""Restricted categorical sensitivity; frozen predictions, not causal interventions.

The explicit offline preflight never predicts or writes. The study command is a
separate operator action requiring approval, and never relaxes HTTP date checks.
"""

import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform

from .inference import (ClassificationService, InputError,
                        ModelUnavailable, PROJECT_ROOT, PURCHASE_COLUMNS,
                        HISTORY_COLUMNS, HISTORY_FACTS, validate_purchase_context)
from .schemas import (History, PredictionRequest, ScenarioRequest, ScenarioChange,
                      ScenarioComparison, ScenarioOptions)
from .combined import conditional_spend

FIELDS = ("payment_type", "transport_method", "salesperson")
HISTORY_SPEND_FIELDS = {"prior_total", "spend_30d", "spend_90d", "spend_180d", "spend_365d"}
STUDY_ROOT = PROJECT_ROOT / "webapp/artifacts/scenario_lab"
DEFAULT_STUDY = STUDY_ROOT / "phase4_seed42_v1"
TOLERANCE = 1e-12
LOGGER = logging.getLogger(__name__)
NOTES = [
    "Predictive sensitivity only: probability differences are not causal retention or revenue uplift.",
    "Unchanged purchase terms are confirmed by the user, not independently verified by the application.",
    "Retained training vocabulary does not establish commercial feasibility or joint-distribution support.",
    "Missing amounts remain unknown. Customer history, identity and purchase date stay fixed.",
]


class ScenarioUnavailable(RuntimeError):
    """The saved classifier or supported category vocabulary is unavailable."""


class ScenarioConflict(RuntimeError):
    """The submitted snapshot belongs to a different model; predict again."""


class ScenarioFailed(RuntimeError):
    """A comparison failed validation of its model outputs or locked context."""


def retained_categories(pipeline):
    """Return real retained raw categories, excluding imputation/pooling sentinels.

    Uses the fitted encoder vocabulary, not query frequencies or hardcoded choices.
    This certifies representation support, not commercial interchangeability.
    """
    transformer = pipeline.features.transformer
    missing = pipeline.config["preprocessing"]["categorical_missing"]["fallback_value"]
    categories = {}
    for field, branch in (("payment_type", "frequency"), ("transport_method", "rare_categorical"),
                          ("salesperson", "rare_categorical")):
        encoder = transformer.named_transformers_[branch]
        excluded = {missing, encoder.other_labels_.get(field)}
        categories[field] = sorted(str(value) for value in encoder.kept_categories_[field] if value not in excluded)
        if len(categories[field]) < 2: raise ValueError("Insufficient retained categories")
    return categories


def scaled_purchase_amounts(purchase, target):
    """Scale known order components and reconcile both recorded identities."""
    penny = Decimal(".01")

    def money(value):
        return Decimal(str(value)).quantize(penny, rounding=ROUND_HALF_UP)

    try:
        amounts = {name: money(purchase[name]) for name in (
            "amount_paid", "net_amount", "tax_amount", "gross_amount", "global_discount", "line_discount", "cost"
        ) if purchase[name] is not None}
        base = amounts["amount_paid"]
        target = money(target)
        if base <= 0 or target <= 0:
            raise InputError({"modification.value": "Use positive amounts for both purchases."})
        if target == base:
            raise InputError({"modification.value": "Enter an amount different from the original."})
        net_tax = {"net_amount", "tax_amount"} <= amounts.keys()
        gross_net = {"gross_amount", "net_amount", "global_discount", "line_discount"} <= amounts.keys()
        if net_tax and abs(base - amounts["net_amount"] - amounts["tax_amount"]) > penny:
            raise InputError({"baseline.purchase.amount_paid": "The original amount payable must equal net amount plus tax."})
        if gross_net and abs(amounts["gross_amount"] - amounts["global_discount"] - amounts["line_discount"]
                             - amounts["net_amount"]) > penny:
            raise InputError({"baseline.purchase.net_amount": "The original net amount must equal gross amount minus discounts."})
        scaled = {name: money(value * target / base) for name, value in amounts.items()}
        if net_tax:
            scaled["net_amount"] = target - scaled["tax_amount"]
        if gross_net:
            scaled["gross_amount"] = scaled["net_amount"] + scaled["global_discount"] + scaled["line_discount"]
        if any(value < 0 for value in scaled.values()):
            raise InputError({"modification.value": "Recheck the original amounts before scaling this purchase."})
        return {name: float(value) for name, value in scaled.items()}
    except ArithmeticError as error:
        raise InputError({"modification.value": "Enter amounts that can be represented in cents."}) from error


def update_hypothetical_history(baseline, modification):
    """Build a coherent alternative history before the same purchase date."""
    history = baseline.history.model_dump(mode="json")
    if baseline.customer.kind != "returning":
        raise InputError({"modification.field": "Use a returning customer for a purchase history scenario."})

    if modification.field in HISTORY_SPEND_FIELDS:
        original = history[modification.field]
        if not original or modification.value == original:
            raise InputError({"modification.value": "Start with positive historical spending and enter a different total."})
        factor = modification.value / original
        for field in ("prior_total", "prior_mean", "prior_std", "prior_min", "prior_max",
                      "spend_30d", "spend_90d", "spend_180d", "spend_365d"):
            if history[field] is not None:
                history[field] *= factor
        history[modification.field] = modification.value
        return history

    amount, days, count = modification.amount, modification.days_before, modification.count
    additional_spend = round(amount * count, 2)
    history["prior_count"] += count
    history["prior_total"] = round(history["prior_total"] + additional_spend, 2)
    history["tenure_days"] = max(history["tenure_days"], days)
    recency = history["recency_days"]
    history["recency_days"] = min(recency, days) if recency is not None else days
    for window in (30, 90, 180, 365):
        if days <= window:
            history[f"count_{window}d"] += count
            key = f"spend_{window}d"
            history[key] = round(history[key] + additional_spend, 2)
    if history["prior_mean"] is not None:
        history["prior_mean"] = history["prior_total"] / history["prior_count"]
    if history["prior_min"] is not None:
        history["prior_min"] = min(history["prior_min"], amount)
    if history["prior_max"] is not None:
        history["prior_max"] = max(history["prior_max"], amount)
    for field in ("prior_std", "prior_mean_gap", "prior_std_gap"):
        history[field] = None  # The dated aggregate cannot reconstruct these statistics.
    return history


def change_order_component(purchase, field, target):
    """Update a known component and any totals that can be reconciled."""
    original = purchase.copy()
    changes = {field: round(target, 2)}
    gross = original["gross_amount"]
    net = original["net_amount"]
    tax = original["tax_amount"]
    discount = original["line_discount"]
    other = original["global_discount"]
    if field == "line_discount":
        if gross is not None and other is not None:
            changes["net_amount"] = round(gross - other - target, 2)
        elif net is not None and discount is not None:
            changes["net_amount"] = round(net + discount - target, 2)
        if "net_amount" in changes and tax is not None:
            changes["amount_paid"] = round(changes["net_amount"] + tax, 2)
        elif "net_amount" in changes and net is not None:
            changes["amount_paid"] = round(original["amount_paid"] + changes["net_amount"] - net, 2)
    elif field == "net_amount":
        if other is not None and discount is not None:
            changes["gross_amount"] = round(target + other + discount, 2)
        if tax is not None:
            changes["amount_paid"] = round(target + tax, 2)
        elif net is not None:
            changes["amount_paid"] = round(original["amount_paid"] + target - net, 2)
    elif field == "tax_amount":
        if net is not None:
            changes["amount_paid"] = round(net + target, 2)
        elif tax is not None:
            changes["amount_paid"] = round(original["amount_paid"] + target - tax, 2)
    if any(value < 0 for value in changes.values()):
        raise InputError({"modification.value": "The proposed component is incompatible with the known order totals."})
    return changes



def make_alternative(baseline, modification, confirmed, categories, portfolio=None):
    """Deep-copy, apply one permitted scenario and revalidate the other facts.

    Parameters:
        baseline: Existing validated PredictionRequest; it is never mutated.
        modification: One typed category change or None for identity.
        confirmed: User assertion that every other recorded term remains valid.
        categories: Model-bound retained category whitelist.
    Returns:
        tuple: Revalidated alternative and exact nonempty raw changes.
    """
    data = baseline.model_dump(mode="json")
    original = baseline.model_dump(mode="json")
    changes = []
    if modification is not None and modification.field == "amount_paid":
        if not confirmed:
            raise InputError({"terms_unchanged_confirmed": "Confirm the proportional change to the recorded amounts."})
        for field, value in scaled_purchase_amounts(data["purchase"], modification.value).items():
            before = data["purchase"][field]
            data["purchase"][field] = value
            if before != value:
                changes.append(ScenarioChange(public_field=f"purchase.{field}", raw_field=PURCHASE_COLUMNS[field],
                                              before=f"{before:.2f}", after=f"{value:.2f}"))
    elif modification is not None and modification.field == "purchase_date":
        if not confirmed:
            raise InputError({"terms_unchanged_confirmed": "Confirm the proposed date and unchanged order details."})
        if modification.value == baseline.purchase.purchase_date:
            raise InputError({"modification.value": "Choose a different purchase date."})
        data["purchase"]["purchase_date"] = modification.value.isoformat()
        changes.append(ScenarioChange(public_field="purchase.purchase_date", raw_field="purchase_date",
                                      before=original["purchase"]["purchase_date"], after=data["purchase"]["purchase_date"]))
        if baseline.customer.kind == "returning":
            if portfolio is None or baseline.customer.customer_id not in portfolio.histories:
                raise InputError({"modification.value": "Changing the date requires a recorded purchase history. Adjust the date and history in the Lab."})
            customer = baseline.customer.customer_id
            recorded = History.model_validate(portfolio.history_snapshot(customer, baseline.purchase.purchase_date)["history"])
            if baseline.history != recorded:
                raise InputError({"modification.value": "The original history contains manual changes. Adjust the date and history in the Lab."})
            replacement = History.model_validate(portfolio.history_snapshot(customer, modification.value)["history"])
            data["history"] = replacement.model_dump(mode="json")
            for field, value in data["history"].items():
                before = original["history"][field]
                if value != before:
                    changes.append(ScenarioChange(public_field=f"history.{field}",
                                                  raw_field=HISTORY_COLUMNS.get(field, "purchase_date"),
                                                  before=str(before) if before is not None else "Unknown",
                                                  after=str(value) if value is not None else "Unknown"))
    elif modification is not None and (modification.field == "prior_orders" or modification.field in HISTORY_SPEND_FIELDS):
        if not confirmed:
            raise InputError({"terms_unchanged_confirmed": "Confirm that the original order stays fixed."})
        data["history"] = update_hypothetical_history(baseline, modification)
        for field, value in data["history"].items():
            before = original["history"][field]
            if value != before:
                changes.append(ScenarioChange(public_field=f"history.{field}", raw_field=HISTORY_COLUMNS[field],
                                              before=str(before) if before is not None else "Unknown",
                                              after=str(value) if value is not None else "Unknown"))
    elif modification is not None and modification.field in {"line_discount", "net_amount", "tax_amount", "cost"}:
        if not confirmed:
            raise InputError({"terms_unchanged_confirmed": "Confirm the proposed order component."})
        for field, value in change_order_component(data["purchase"], modification.field, modification.value).items():
            before = data["purchase"][field]
            if before != value:
                data["purchase"][field] = value
                changes.append(ScenarioChange(public_field=f"purchase.{field}", raw_field=PURCHASE_COLUMNS[field],
                                              before=str(before) if before is not None else "Unknown", after=f"{value:.2f}"))
    elif modification is not None and modification.field == "line_count":
        if not confirmed:
            raise InputError({"terms_unchanged_confirmed": "Confirm that the other order details stay fixed."})
        before = baseline.purchase.line_count
        data["purchase"]["line_count"] = modification.value
        if before != modification.value:
            changes.append(ScenarioChange(public_field="purchase.line_count", raw_field=PURCHASE_COLUMNS["line_count"],
                                          before=str(before), after=str(modification.value)))
    elif modification is not None:
        field, value = modification.field, modification.value
        if field not in FIELDS: raise InputError({"modification.field": "This field is locked."})
        before = getattr(baseline.purchase, field)
        if before not in categories[field] and not (modification.supplement_missing and before is None):
            raise InputError({f"baseline.purchase.{field}": "An explicitly known retained original category is required for this edit."})
        if value not in categories[field]:
            raise InputError({"modification.value": "Choose a retained real model category; Unknown, pooled and unseen values cannot be scenario choices."})
        if not confirmed:
            raise InputError({"terms_unchanged_confirmed": "Confirm that all other recorded purchase terms remain valid. The app cannot verify commercial feasibility."})
        data["purchase"][field] = value
        if before != value:
            changes.append(ScenarioChange(public_field=f"purchase.{field}", raw_field=PURCHASE_COLUMNS[field], before=before if before is not None else "Unknown", after=value))
    from pydantic import ValidationError

    try:
        alternative = PredictionRequest.model_validate(data)
    except ValidationError as error:
        raise InputError({"modification.value": "These values produce an invalid purchase or history."}) from error
    validate_purchase_context(alternative)
    # Explicitly compare the entire envelope, including nulls and provenance.
    restored = alternative.model_dump(mode="json")
    for change in changes:
        group, field = change.public_field.split(".", 1)
        restored[group][field] = original[group][field]
    if restored != original: raise ScenarioFailed("Locked purchase context changed")
    return alternative, changes


def compare_outputs(baseline, alternative, before_x, after_x):
    """Calculate signed percentage points and inclusive saved-threshold crossings."""
    import numpy as np
    if (baseline.model_id != alternative.model_id or baseline.threshold != alternative.threshold
            or list(before_x.columns) != list(after_x.columns) or before_x.shape != after_x.shape
            or len(before_x) != 1 or not np.isfinite(before_x.to_numpy()).all()
            or not np.isfinite(after_x.to_numpy()).all()):
        raise ValueError("Inconsistent comparison contract")
    changed = list(before_x.columns[np.any(before_x.to_numpy() != after_x.to_numpy(), axis=0)])
    delta = 100. * (alternative.probability - baseline.probability)
    if not changed and abs(delta) > TOLERANCE:
        raise ValueError("Equivalent representation changed probability")
    crossing = "none" if baseline.decision == alternative.decision else (
        "negative_to_positive" if alternative.decision else "positive_to_negative")
    return delta, crossing, changed


class ClassificationScenarioService:
    """Reuse a process's ClassificationService; no second model or preparation fit."""

    def __init__(self, classifier, regression=None, portfolio=None):
        self.classifier = classifier
        self.regression = regression
        self.portfolio = portfolio
        self.available = False
        self.reason = "Scenario Lab is not initialized."
        self._initialized = False

    def initialize(self):
        """Read retained category state once; SHAP availability is independent."""
        if self._initialized: return
        self._initialized = True
        try:
            if not self.classifier.available: raise ValueError("Classifier unavailable")
            self.categories = retained_categories(self.classifier.pipeline)
            self.available = True
            self.reason = "Restricted categorical sensitivity is ready; commercial feasibility requires user confirmation."
        except Exception as error:
            LOGGER.error("Scenario Lab unavailable (%s)", type(error).__name__)
            self.reason = "Scenario Lab is unavailable: the classifier or supported category state is absent or incompatible."

    def options(self):
        """Return model-bound choices, not a recommendation or optimized category."""
        if not self.available: raise ScenarioUnavailable(self.reason)
        return ScenarioOptions(model_id=self.classifier.model_id, threshold=self.classifier.threshold,
                               categories=self.categories, notes=NOTES)

    def compare(self, request: ScenarioRequest, *, include_spend=False):
        """Validate and predict both isolated purchases through the existing service."""
        validate_purchase_context(request.baseline)
        if not self.available: raise ScenarioUnavailable(self.reason)
        if request.expected_model_id != self.classifier.model_id:
            raise ScenarioConflict("The saved model changed. Run a fresh Predictor request.")
        try:
            alternative, changes = make_alternative(request.baseline, request.modification,
                request.terms_unchanged_confirmed, self.categories, self.portfolio)
            baseline_prediction, _ = self.classifier.predict(request.baseline)
            alternative_prediction, _ = self.classifier.predict(alternative)
            before_x = self.classifier.explanation_context(request.baseline)
            after_x = self.classifier.explanation_context(alternative)
            delta, crossing, selected = compare_outputs(baseline_prediction, alternative_prediction, before_x, after_x)
            history_changed = any(change.public_field.startswith("history.") for change in changes)
            warnings = list(NOTES)
            if request.modification is not None and request.modification.field == "purchase_date":
                warnings = [NOTES[0], "The order date was changed. Any recorded customer history was recalculated for that date."]
            elif history_changed:
                warnings = [
                    NOTES[0],
                    "The alternative changes a hypothetical purchase history. The purchase and its date stay fixed.",
                ]
            if not changes: warnings.append("Identity control: no raw field changed.")
            elif not selected: warnings.append("The change left the inputs used by the return model unchanged.")
            before_spend = after_spend = spend_delta = None
            if include_spend and self.regression is not None:
                before_spend = conditional_spend(self.classifier, self.regression, request.baseline, baseline_prediction)
                after_spend = conditional_spend(self.classifier, self.regression, alternative, alternative_prediction)
                if before_spend["status"] == after_spend["status"] == "available":
                    spend_delta = after_spend["conditional_spend_90d"] - before_spend["conditional_spend_90d"]
            return ScenarioComparison(model_id=self.classifier.model_id, threshold=self.classifier.threshold,
                baseline=baseline_prediction, alternative=alternative_prediction, delta_probability_pp=delta,
                threshold_crossing=crossing, changes=changes, selected_features_changed=selected,
                representation_changed=bool(selected), warnings=warnings, baseline_spend=before_spend,
                alternative_spend=after_spend, delta_spend_eur=spend_delta)
        except (InputError, ModelUnavailable): raise
        except Exception as error:
            LOGGER.error("Scenario comparison failed (%s)", type(error).__name__)
            raise ScenarioFailed("The comparison could not be verified. No scenario result was returned.") from None


def study_destination(path):
    """Require an absent child directory under the approved study-output root."""
    destination = Path(path).resolve()
    if destination == STUDY_ROOT.resolve() or not destination.is_relative_to(STUDY_ROOT.resolve()):
        raise ValueError("Study output must be a new child directory inside webapp/artifacts/scenario_lab")
    if destination.exists(): raise FileExistsError("Study destination exists; refusing to overwrite")
    return destination


def study_input(row):
    """Validate historical source facts without changing their date or imputing gaps.

    Pydantic scalar conversions below only preserve exact numeric values/types.
    Missing mandatory facts and invalid source values exclude the row. This is not
    an HTTP date bypass; offline prediction retains the original raw source frame.
    """
    import pandas as pd
    import math
    def cell(raw, count=False):
        value = row[raw]
        if pd.isna(value): return None
        if count:
            if not math.isfinite(float(value)) or float(value) != int(value): raise ValueError("Nonintegral count")
            return int(value)
        return float(value) if isinstance(value, (int, float)) or pd.api.types.is_number(value) else str(value)
    purchase = {public: cell(raw, public in ("line_count", "invoice_count")) for public, raw in PURCHASE_COLUMNS.items()}
    purchase["purchase_date"] = pd.Timestamp(row["purchase_date"]).date().isoformat()
    prior = cell("prior_purchase_count", True)
    if prior is None or prior < 0: raise ValueError("Unknown prior count")
    if prior == 0:
        for field in HISTORY_FACTS:
            value = row[HISTORY_COLUMNS[field]]
            if not pd.isna(value) and value != 0: raise ValueError("Inconsistent first purchase")
        customer, history = {"kind": "new"}, {"source": "none"}
    else:
        reference = row["customer_id"]
        if pd.isna(reference) or float(reference) != int(reference): raise ValueError("Invalid customer ID")
        customer = {"kind": "returning", "customer_id": str(int(reference))}
        history = {public: cell(raw, public == "prior_count" or public.startswith("count_")) for public, raw in HISTORY_COLUMNS.items()}
        history.update(source="manual_snapshot", as_of=purchase["purchase_date"])
    request = PredictionRequest.model_validate({"available_at_purchase": True,
        "purchase": purchase, "customer": customer, "history": history})
    validate_purchase_context(request)
    return request


def prepare_study(classifier, output=DEFAULT_STUDY):
    """Read-only preflight: choose at most 300 records without labels or predictions.

    Returns manifest plus internal raw sample. No inference and no directory writes.
    Eligibility requires valid purchase/history facts and retained payment/transport
    categories, making all selected rows eligible for the negative control.
    """
    import pandas as pd
    from src.data_loader import load_development_data
    from src.preprocessing import prepare_rows
    destination = study_destination(output)
    if not classifier.available: raise ScenarioUnavailable("Classifier unavailable")
    pipeline = classifier.pipeline
    cfg = pipeline.config
    categories = retained_categories(pipeline)
    data = prepare_rows(load_development_data(cfg), cfg)
    if len(data) != 5634 or not data.purchase_date.lt("2024-01-01").all(): raise ValueError("Unexpected development cohort")
    if data.ID.isna().any() or not data.ID.is_unique: raise ValueError("Stable record identity is missing or ambiguous")
    reasons = Counter()
    eligible = []
    for index, row in data.iterrows():
        if any(pd.isna(row[field]) or str(row[field]) not in categories[field] for field in FIELDS):
            reasons["missing_or_nonretained_category"] += 1
            continue
        try: study_input(row)
        except (ValueError, TypeError, InputError):
            reasons["invalid_or_incomplete_purchase_history"] += 1
            continue
        eligible.append(index)
    ranked = sorted(eligible, key=lambda index: (sha256(f"42:{data.at[index, 'ID']}".encode()).hexdigest(), str(data.at[index, 'ID'])))
    sample = data.loc[ranked[:300]].copy()
    if sample.empty: raise ValueError("No eligible study purchases")
    pp = pipeline.features.numeric.preprocessor
    raw_columns = [*pp.feature_columns_, pp.customer_, pp.date_]
    selected = list(pipeline.model.feature_names_in_)
    selected_delivery = [field for field in categories["transport_method"]
                         if f"rare_categorical__transport_method_{field}" in selected]
    if selected_delivery != ["Maybe Tomorrow Delivery 11", "Maybe Tomorrow Delivery 68"]:
        raise ValueError("Unexpected selected transport representation")
    unselected = [field for field in categories["transport_method"] if field not in selected_delivery]
    if len(unselected) < 2: raise ValueError("Insufficient representation-equivalent choices")
    versions = {"python": platform.python_version(), **{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib", "scipy", "pydantic")}}
    candidate_fingerprint = sha256(data[["ID", *raw_columns]].to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    manifest = {"study_version": 1, "research_question": "How sensitive is the final classifier to controlled changes in transport categories, and how frequently do different raw categories produce an unchanged selected model representation?",
        "model_sha256": sha256(classifier.path.read_bytes()).hexdigest(), "model_id": classifier.model_id,
        "source": cfg["paths"]["train"], "source_sha256": sha256((PROJECT_ROOT / cfg["paths"]["train"]).read_bytes()).hexdigest(),
        "dataset_fingerprint": candidate_fingerprint,
        "sample_fingerprint": sha256(sample[["ID", *raw_columns]].to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
        "source_rows": len(data), "eligible_rows": len(eligible), "sample_rows": len(sample),
        "excluded": dict(sorted(reasons.items())), "eligible_not_sampled": max(0, len(eligible) - len(sample)),
        "sample_date_min": str(sample.purchase_date.min().date()), "sample_date_max": str(sample.purchase_date.max().date()),
        "sample_new": int(sample.prior_purchase_count.eq(0).sum()), "sample_returning": int(sample.prior_purchase_count.gt(0).sum()),
        "planned_pairs": {"identity": len(sample), "payment_control": len(sample),
            "transport_11": int(sample.transport_method.ne(selected_delivery[0]).sum()),
            "transport_68": int(sample.transport_method.ne(selected_delivery[1]).sum()),
            "transport_equivalent": int(sample.transport_method.isin(unselected).sum())},
        "selection": "seed=42; ascending SHA256 of '42:<original ID>', tie-break original ID; first 300 eligible rows; no targets, scores or effects",
        "arms": {"identity": "unchanged raw purchase", "payment_control": "next retained payment category in sorted cyclic order",
            "transport_11": selected_delivery[0], "transport_68": selected_delivery[1],
            "transport_equivalent": "if baseline is a nonselected retained transport category: next nonselected retained category in sorted cyclic order; otherwise exclude this arm"},
        "payment_categories": categories["payment_type"], "unselected_transport_categories": unselected,
        "threshold": classifier.threshold, "versions": versions,
        "output_dir": destination.relative_to(PROJECT_ROOT).as_posix(), "output_path_absent": True,
        "planned_files": ["manifest.json", "summary.json"],
        "limitations": ["In-sample descriptive sensitivity of the frozen final model, not independent generalization or causal evidence.",
            "Retrospective substitutions are hypothetical; commercial feasibility is not certified.",
            "Known retained-category/complete-fact sample excludes other purchases; repeated customers are not independent experimental units.",
            "Original dates/history remain unchanged; direct offline pipeline inference does not relax HTTP prediction-period validation."]}
    return manifest, sample[raw_columns].copy()


def summarize_arm(records, excluded, *, control=False):
    """Aggregate actual pairs only: percentage points, crossings and representations."""
    import numpy as np
    delta = np.asarray([row[0] for row in records], dtype=float)
    absolute = np.abs(delta)
    n = len(records)
    return {"pairs": n, "excluded": excluded,
        "signed_delta_pp_mean": float(delta.mean()) if n else None,
        "signed_delta_pp_quantiles": dict(zip(("p05", "p50", "p95"), np.quantile(delta, [.05, .5, .95]).tolist())) if n else None,
        "mean_absolute_delta_pp": float(absolute.mean()) if n else None,
        "median_absolute_delta_pp": float(np.median(absolute)) if n else None,
        "absolute_delta_pp_quantiles": dict(zip(("p25", "p75", "p95"), np.quantile(absolute, [.25, .75, .95]).tolist())) if n else None,
        "max_absolute_delta_pp": float(absolute.max()) if n else None,
        "threshold_crossings": {direction: sum(row[1] == direction for row in records) for direction in ("negative_to_positive", "positive_to_negative")},
        "threshold_crossing_rate": sum(row[1] != "none" for row in records) / n if n else None,
        "unchanged_representation_rate": sum(not row[2] for row in records) / n if n else None,
        "control_discrepancies": sum(abs(row[0]) > TOLERANCE or row[2] for row in records) if control else None}


def run_study(classifier, output=DEFAULT_STUDY):
    """Explicit approved offline study; never invoked by startup, preflight or HTTP.

    Rechecks destination and source selection. Predicts one original historical row
    at a time through the same frozen pipeline, with no customer mixing or refits.
    Only aggregate JSON is written, in an exclusively created new directory.
    """
    import joblib
    from .schemas import ClassificationPrediction
    manifest, sample = prepare_study(classifier, output)
    destination = study_destination(output)
    pipeline = classifier.pipeline
    digest = joblib.hash(pipeline)
    original_bytes = sha256(classifier.path.read_bytes()).hexdigest()
    categories = retained_categories(pipeline)
    records = {arm: [] for arm in manifest["arms"]}
    excluded = {arm: 0 for arm in records}
    def predict(raw):
        probabilities = pipeline.predict(raw)
        if getattr(probabilities, "shape", None) != (1,): raise ValueError("Invalid study prediction shape")
        probability = float(probabilities[0])
        return ClassificationPrediction(status="available", model_id=classifier.model_id,
            threshold=classifier.threshold, probability=probability, decision=probability >= classifier.threshold)
    for index in range(len(sample)):
        before = sample.iloc[[index]].copy()  # Preserves integer customer dtype.
        baseline = predict(before)
        before_x = pipeline.features.transform(before)
        for arm in records:
            after = before.copy(deep=True)
            if arm == "payment_control":
                choices = categories["payment_type"]
                after.loc[:, "payment_type"] = choices[(choices.index(before.iloc[0].payment_type) + 1) % len(choices)]
            elif arm in ("transport_11", "transport_68"):
                value = manifest["arms"][arm]
                if before.iloc[0].transport_method == value:
                    excluded[arm] += 1
                    continue
                after.loc[:, "transport_method"] = value
            elif arm == "transport_equivalent":
                choices = manifest["unselected_transport_categories"]
                if before.iloc[0].transport_method not in choices:
                    excluded[arm] += 1
                    continue
                after.loc[:, "transport_method"] = choices[(choices.index(before.iloc[0].transport_method) + 1) % len(choices)]
            field = "payment_type" if arm == "payment_control" else "transport_method"
            if (arm == "identity" and not after.equals(before)) or not after.drop(columns=[field]).equals(before.drop(columns=[field])):
                raise ValueError("Study changed locked source facts")
            alternative = predict(after)
            delta, crossing, changed = compare_outputs(baseline, alternative, before_x, pipeline.features.transform(after))
            if arm in ("identity", "payment_control", "transport_equivalent") and (changed or abs(delta) > TOLERANCE):
                raise ValueError("Negative/identity/equivalence control failed")
            records[arm].append((delta, crossing, bool(changed)))
    if joblib.hash(pipeline) != digest or sha256(classifier.path.read_bytes()).hexdigest() != original_bytes:
        raise ValueError("Frozen pipeline changed during study")
    summary = {"units": "probability percentage points", "interpretation": manifest["limitations"],
               "arms": {arm: summarize_arm(values, excluded[arm], control=arm in ("identity", "payment_control", "transport_equivalent")) for arm, values in records.items()}}
    destination.mkdir(parents=True, exist_ok=False)
    for name, payload in (("manifest.json", manifest), ("summary.json", summary)):
        with (destination / name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    return destination


def main():
    """Choose read-only preflight or separately approved study execution explicitly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "study"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_STUDY)
    args = parser.parse_args()
    classifier = ClassificationService()
    classifier.initialize()
    if args.command == "preflight":
        manifest, _ = prepare_study(classifier, args.output_dir)
        print(json.dumps(manifest, indent=2, allow_nan=False))
    else:
        print(f"Created approved study aggregates: {run_study(classifier, args.output_dir)}")


if __name__ == "__main__":
    main()
