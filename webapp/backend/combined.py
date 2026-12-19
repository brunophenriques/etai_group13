"""Shared classifier gate and conditional Regression inference."""
from .regression import EXPECTED_HASH


def spend_result(decision, spend=None):
    if not decision:
        status = "not_applicable"
    elif spend is None:
        status = "unavailable"
    else:
        status = "available"
    return {"status": status, "conditional_spend_90d": spend, "currency": "EUR",
            "model_id": "regression/lasso:sha256:" + EXPECTED_HASH if status == "available" else None}


def conditional_spend(classifier, regressor, purchase, classification):
    decision = classification.decision
    spend = None
    if decision and regressor.available:
        frame, _ = classifier.raw_frame(purchase)
        try:
            spend = float(regressor.predict(frame)[0])
        except Exception:
            pass
    return spend_result(decision, spend)


def combined_prediction(classifier, regressor, purchase):
    classification, diagnostics = classifier.predict(purchase)
    regression = conditional_spend(classifier, regressor, purchase, classification)
    return {"schema_version": "1.0", "classification": classification.model_dump(mode="json"),
            "regression": regression, "diagnostics": diagnostics}
