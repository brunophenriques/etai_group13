"""Trusted saved-classifier inference and API-to-raw mapping, never model training.

No CSV/history lookup is performed here. Missing values are passed to the saved
preprocessor; only explicitly declared first-purchase facts become zero.
"""

from datetime import date
from hashlib import sha256
from io import BytesIO
import logging
import math
import os
from pathlib import Path
import re
from threading import Lock
import warnings

from .schemas import ClassificationPrediction, PredictionRequest

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT = PROJECT_ROOT / "models/classification_finalists_logistic_regression.joblib"

# This is a name/type adapter, not feature engineering. Fitted schema is checked
# against these names before the model can become available.
PURCHASE_COLUMNS = {
    "amount_paid": "Total a Pagar", "gross_amount": "Total Bruto",
    "net_amount": "Total Liquido", "tax_amount": "Total Imp_",
    "shipping_amount": "Total Portes", "global_discount": "Total Desc_ Global",
    "line_discount": "Total Desc_ Linha", "cost": "Custo", "line_count": "N_ Detalhes",
    "invoice_count": "invoice_count_current_purchase",
    **{name: name for name in ("payment_type", "salesperson", "commercial_zone",
                               "transport_method", "warehouse", "document_series")},
}
HISTORY_COLUMNS = {
    "recency_days": "days_since_previous_purchase", "tenure_days": "customer_tenure_days",
    "prior_count": "prior_purchase_count", "prior_total": "prior_total_spend",
    "prior_mean": "prior_mean_purchase_value", "prior_std": "prior_std_purchase_value",
    "prior_min": "prior_min_purchase_value", "prior_max": "prior_max_purchase_value",
    "prior_mean_gap": "prior_mean_gap_days", "prior_std_gap": "prior_std_gap_days",
    **{f"count_{days}d": f"purchase_count_{days}d" for days in (30, 90, 180, 365)},
    **{f"spend_{days}d": f"spend_{days}d" for days in (30, 90, 180, 365)},
}
HISTORY_FACTS = ("prior_count", "prior_total", "tenure_days",
                 "count_30d", "spend_30d", "count_90d", "spend_90d",
                 "count_180d", "spend_180d", "count_365d", "spend_365d")


class InputError(ValueError):
    """Safe field-level errors that can be shown without exposing Python internals."""

    def __init__(self, fields, code="INCOMPLETE_MODEL_INPUT"):
        super().__init__("Review the purchase-time inputs.")
        self.fields, self.code = fields, code


class ModelUnavailable(RuntimeError):
    pass


class InferenceFailed(RuntimeError):
    pass


def validate_purchase_context(request: PredictionRequest):
    """Require known history facts and contemporaneous input, without imputing it."""
    errors = {}
    if not request.available_at_purchase:
        errors["available_at_purchase"] = "Confirm that all supplied values were available at the purchase."
    if request.customer.kind == "returning":
        if request.history.source != "manual_snapshot":
            errors["history.source"] = "A returning customer needs a dated snapshot; an ID alone is insufficient."
        else:
            if request.history.as_of != request.purchase.purchase_date:
                errors["history.as_of"] = "Use a snapshot prepared for this purchase date, excluding the current purchase."
            for name in HISTORY_FACTS:
                if getattr(request.history, name) is None:
                    errors[f"history.{name}"] = "This historical fact is required; it cannot be inferred from an ID."
            if request.history.prior_count == 0:
                errors["history.prior_count"] = "A returning customer must have at least one prior purchase."
        reference = request.customer.customer_id or ""
        if not re.fullmatch(r"[0-9]+", reference) or not 0 <= int(reference) <= 2**63 - 1:
            errors["customer.customer_id"] = "Use the numeric customer reference required by the saved pipeline."
    if errors:
        raise InputError(errors)


class ClassificationService:
    """One read-only fitted pipeline per app process; initialization is idempotent.

    The path is operator configuration, never request input. Only trusted joblib
    files may be provisioned: deserialization can execute code. A lock serializes
    calls on the shared sklearn object rather than allowing concurrent mutation.
    """

    def __init__(self, artifact_path=None):
        path = artifact_path if artifact_path is not None else os.environ.get("ETAI_CLASSIFIER_PATH", DEFAULT_ARTIFACT)
        self.path = (PROJECT_ROOT / Path(path)).resolve()
        self.pipeline = None
        self.model_id = None
        self.threshold = None
        self.prediction_start = None
        self.reason_code = "NOT_INITIALIZED"
        self.reason = "Classifier initialization has not completed."
        self._initialized = False
        self._lock = Lock()

    @property
    def available(self):
        return self.pipeline is not None

    def initialize(self):
        if self._initialized:
            return
        self._initialized = True
        if not self.path.is_file():
            self.reason_code = "ARTIFACT_MISSING"
            self.reason = "The approved Logistic Regression artifact is absent. Provisioning requires separate approval."
            return
        try:
            # Imports remain lazy so health/UI can start even when ML deps are missing.
            import joblib
            from sklearn.exceptions import InconsistentVersionWarning

            payload = self.path.read_bytes()
            if sha256(payload).hexdigest() != "e64c51f419d43854638f33b9ca1d09fc74ed6c17e0e79267afed59f896904ae1":
                raise ValueError("Classifier artifact hash mismatch")
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                pipeline = joblib.load(BytesIO(payload))
            self._check_pipeline(pipeline)
            self.model_id = f"finalists/logistic_regression:sha256:{sha256(payload).hexdigest()}"
            self.threshold = float(pipeline.config["modeling"]["evaluation"]["classification_threshold"])
            self.prediction_start = date.fromisoformat(pipeline.config["classification_delivery"]["prediction_start"])
            self.pipeline = pipeline
            self.reason_code = "READY"
            self.reason = "Verified saved finalists Logistic Regression pipeline is loaded."
        except ImportError:
            self.reason_code = "DEPENDENCIES_UNAVAILABLE"
            self.reason = "Required ML dependencies are unavailable; no model has been loaded."
            LOGGER.error("Classifier startup failed: required ML dependency unavailable")
        except Exception as error:
            self.reason_code = "ARTIFACT_INCOMPATIBLE"
            self.reason = "The saved classifier is corrupt or incompatible. No fallback model is used."
            # Do not log request data, full object reprs, or untrusted exception messages.
            LOGGER.error("Classifier startup rejected (%s)", type(error).__name__)

    @staticmethod
    def _check_pipeline(pipeline):
        """Fail closed on wrong estimator/profile, absent fitted state or schema drift."""
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.utils.validation import check_is_fitted
        from src.classification_delivery import delivery_config
        from src.data_loader import load_config
        from src.imputation import TaskPipeline, ImputationPreprocessor
        from src.pipeline_preprocessing import FittedTaskFeatures
        from src.fold_preprocessing import NumericFeaturePreprocessor

        expected = delivery_config(load_config(), "logistic_regression", profile="finalists")
        if not isinstance(pipeline, TaskPipeline) or pipeline.task != "classification" or pipeline.model_name != "logistic_regression":
            raise ValueError("Wrong task/pipeline")
        if type(pipeline.model) is not LogisticRegression:
            raise ValueError("Wrong estimator")
        check_is_fitted(pipeline.model)
        if list(pipeline.model.classes_) != [0, 1]:
            raise ValueError("Wrong classes")
        cfg = pipeline.config
        if cfg["modeling"]["task"] != "classification":
            raise ValueError("Wrong configured task")
        for key in ("classification_delivery", "preprocessing", "columns", "validation", "anomaly", "random_state"):
            if cfg[key] != expected[key]:
                raise ValueError("Frozen profile mismatch")
        expected_params = expected["modeling"]["models"]["logistic_regression"]["parameters"].copy()
        expected_params.update(expected["classification_delivery"]["parameters"])
        if any(pipeline.model.get_params()[name] != value for name, value in expected_params.items()):
            raise ValueError("Wrong fitted model parameters")
        if pipeline.model.random_state != expected["random_state"]:
            raise ValueError("Wrong model seed")
        threshold = cfg["modeling"]["evaluation"]["classification_threshold"]
        if type(threshold) not in (int, float) or threshold != expected["modeling"]["evaluation"]["classification_threshold"]:
            raise ValueError("Wrong threshold")
        features = pipeline.features
        if not isinstance(features, FittedTaskFeatures) or features.task != "classification" or features.config != cfg:
            raise ValueError("Missing or inconsistent feature lifecycle")
        if (not isinstance(features.numeric, NumericFeaturePreprocessor)
                or features.numeric.config != cfg or features.numeric.task != "classification"):
            raise ValueError("Missing numeric preparation")
        pp = features.numeric.preprocessor
        if not isinstance(pp, ImputationPreprocessor) or pp.config != cfg:
            raise ValueError("Missing fitted imputer")
        raw_columns = list(pp.feature_columns_)
        if len(raw_columns) != len(set(raw_columns)) or set(raw_columns) != set(PURCHASE_COLUMNS.values()) | set(HISTORY_COLUMNS.values()):
            raise ValueError("Unexpected raw schema")
        if set(pp.numeric_) | set(pp.categorical_) != set(raw_columns) or set(pp.numeric_) & set(pp.categorical_):
            raise ValueError("Invalid raw types")
        if pp.date_ != "purchase_date" or pp.customer_ != "customer_id":
            raise ValueError("Unexpected context columns")
        if pp.history_[pp.customer_].dtype != np.dtype("int64"):
            raise ValueError("Unsupported customer reference type")
        if pp.history_[pp.date_].isna().any():
            raise ValueError("Invalid saved history")
        start = np.datetime64(cfg["classification_delivery"]["prediction_start"])
        if (pp.history_[pp.date_].to_numpy() + np.timedelta64(90, "D") >= start).any():
            raise ValueError("Saved history crosses label-availability cutoff")
        if list(features.numeric.features_) != cfg["preprocessing"]["feature_engineering"]["features"]:
            raise ValueError("Wrong offered features")
        if not np.isfinite(features.numeric.medians_.to_numpy()).all() or not np.isfinite(pp.medians_.to_numpy()).all():
            raise ValueError("Invalid fitted medians")
        check_is_fitted(features.transformer)
        encoded = set(features.transformer.get_feature_names_out())
        selected = list(features.selected_features_)
        if not selected or len(selected) != len(set(selected)) or not set(selected) <= encoded:
            raise ValueError("Invalid selected schema")
        if selected != list(pipeline.selected_features_) or pipeline.model.n_features_in_ != len(selected):
            raise ValueError("Estimator/selection mismatch")
        if (pipeline.model.coef_.shape != (1, len(selected)) or pipeline.model.intercept_.shape != (1,)
                or not np.isfinite(pipeline.model.coef_).all() or not np.isfinite(pipeline.model.intercept_).all()):
            raise ValueError("Invalid learned coefficients")
        if list(pipeline.model.feature_names_in_) != selected or features.selection_ is None:
            raise ValueError("Missing fitted selection")
        if features.anomaly is not None:
            raise ValueError("Unexpected anomaly detector")
        if not set(features.columns) or len(features.columns) != len(set(features.columns)):
            raise ValueError("Invalid transformer input schema")

    def raw_frame(self, request: PredictionRequest):
        """Map known facts and null cells, in saved order; never derive learned features."""
        validate_purchase_context(request)
        if not self.available:
            raise ModelUnavailable(self.reason)
        import numpy as np
        import pandas as pd

        if request.purchase.purchase_date < self.prediction_start:
            raise InputError({"purchase.purchase_date": "Purchase predates the saved model's prediction period."})
        pp = self.pipeline.features.numeric.preprocessor
        row = {raw: getattr(request.purchase, public) for public, raw in PURCHASE_COLUMNS.items()}
        notes = []
        if request.customer.kind == "new":
            # Explicit first-purchase facts, matching the source data convention.
            facts = {name: 0 for name in HISTORY_FACTS}
            row.update({raw: facts.get(public) for public, raw in HISTORY_COLUMNS.items()})
            customer = np.nan  # No fabricated ID that could match a training customer.
            notes.append("Explicit first purchase: prior counts, totals and tenure are zero; structural statistics use the saved pipeline.")
        else:
            row.update({raw: getattr(request.history, public) for public, raw in HISTORY_COLUMNS.items()})
            customer = int(request.customer.customer_id)
            notes.append("Returning-customer snapshot supplied by the caller; no history was looked up from the ID.")
            missing_history = [public for public, raw in HISTORY_COLUMNS.items() if row[raw] is None]
            if missing_history:
                notes.append("Missing historical descriptors passed to saved preprocessing: " + ", ".join(missing_history) + ".")
        omitted = [public for public, raw in PURCHASE_COLUMNS.items() if row[raw] is None]
        if omitted:
            notes.append("Missing purchase fields passed to saved preprocessing: " + ", ".join(omitted) + ".")
        notes.append("Categories use frozen learned groups/frequencies; unseen values are not learned from requests.")
        frame = pd.DataFrame([row], columns=pp.feature_columns_)
        for column in pp.numeric_:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
        for column in pp.categorical_:
            frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
        frame[pp.date_] = pd.to_datetime([request.purchase.purchase_date])
        frame[pp.customer_] = pd.Series([customer], dtype="float64" if request.customer.kind == "new" else pp.history_[pp.customer_].dtype)
        return frame, notes

    def explanation_context(self, request: PredictionRequest):
        """Return a copied selected matrix using the same raw contract and lock.

        Parameters:
            request: Validated purchase-time facts, identical to prediction input.
        Returns:
            DataFrame: One row in the saved estimator's selected feature order.
        Notes:
            No learned state is fitted or changed. Explanation code must independently
            check its reconstructed probability against this service's prediction.
        """
        frame, _ = self.raw_frame(request)
        with self._lock:
            return self.pipeline.features.transform(frame).copy(deep=True)

    def predict_frame(self, frame):
        """Apply the saved classifier to already validated raw rows."""
        try:
            with self._lock:
                probabilities = self.pipeline.predict(frame)
            if getattr(probabilities, "shape", None) != (len(frame),):
                raise ValueError("Unexpected prediction dimensions")
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
                raise ValueError("Invalid probability")
            return [
                ClassificationPrediction(status="available", probability=float(probability),
                    decision=float(probability) >= self.threshold, threshold=self.threshold, model_id=self.model_id)
                for probability in probabilities
            ]
        except Exception as error:
            LOGGER.error("Classifier prediction failed (%s)", type(error).__name__)
            raise InferenceFailed("The saved classifier could not process this purchase. No prediction was returned.") from None

    def predict(self, request: PredictionRequest):
        try:
            frame, notes = self.raw_frame(request)
            result = self.predict_frame(frame)[0]
            notes.append("Probability is a model estimate, not a calibrated confidence interval.")
            notes.append("The decision uses the unrounded probability and saved threshold.")
            return result, notes
        except (InputError, ModelUnavailable, InferenceFailed):
            raise
        except Exception as error:
            LOGGER.error("Classifier prediction failed (%s)", type(error).__name__)
            raise InferenceFailed("The saved classifier could not process this purchase. No prediction was returned.") from None
