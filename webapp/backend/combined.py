"""Shared classifier gate and conditional Regression inference."""
from .regression import EXPECTED_HASH


def combined_prediction(classifier, regressor, purchase):
    classification, diagnostics = classifier.predict(purchase)
    if not classification.decision:
        regression = {"status": "not_applicable", "conditional_spend_90d": None,
                      "currency": "EUR", "model_id": None}
    elif not regressor.available:
        regression = {"status": "unavailable", "conditional_spend_90d": None,
                      "currency": "EUR", "model_id": None}
    else:
        frame, _ = classifier.raw_frame(purchase)
        try:
            spend = float(regressor.predict(frame)[0])
            regression = {"status": "available", "conditional_spend_90d": spend,
                          "currency": "EUR", "model_id": "regression/lasso:sha256:" + EXPECTED_HASH}
        except Exception:
            regression = {"status": "unavailable", "conditional_spend_90d": None,
                          "currency": "EUR", "model_id": None}
    return {"schema_version": "1.0", "classification": classification.model_dump(mode="json"),
            "regression": regression, "diagnostics": diagnostics}
