"""Versioned public envelopes, distinct from raw ML columns and fitted transforms."""

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Money = Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)]
Count = Annotated[int, Field(ge=0, strict=True)]
Days = Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Customer(Contract):
    kind: Literal["new", "returning"]
    customer_id: Text | None = None

    @model_validator(mode="after")
    def check_identity(self):
        if self.kind == "returning" and self.customer_id is None:
            raise ValueError("A returning customer needs a reference; it does not supply their history.")
        if self.kind == "new" and self.customer_id is not None:
            raise ValueError("A new-customer context must not reuse an existing customer reference.")
        return self


class Purchase(Contract):
    purchase_date: date
    amount_paid: Money
    line_count: Annotated[int, Field(ge=1, strict=True)]
    gross_amount: Money | None = None
    net_amount: Money | None = None
    tax_amount: Money | None = None
    shipping_amount: Money | None = None
    global_discount: Money | None = None
    line_discount: Money | None = None
    cost: Money | None = None
    invoice_count: Annotated[int, Field(ge=1, strict=True)] | None = None
    payment_type: Text | None = None
    salesperson: Text | None = None
    commercial_zone: Text | None = None
    transport_method: Text | None = None
    warehouse: Text | None = None
    document_series: Text | None = None


class History(Contract):
    source: Literal["none", "not_provided", "manual_snapshot"]
    as_of: date | None = None
    recency_days: Days | None = None
    tenure_days: Days | None = None
    prior_count: Count | None = None
    prior_total: Money | None = None
    prior_mean: Money | None = None
    prior_std: Money | None = None
    prior_min: Money | None = None
    prior_max: Money | None = None
    prior_mean_gap: Days | None = None
    prior_std_gap: Days | None = None
    count_30d: Count | None = None
    spend_30d: Money | None = None
    count_90d: Count | None = None
    spend_90d: Money | None = None
    count_180d: Count | None = None
    spend_180d: Money | None = None
    count_365d: Count | None = None
    spend_365d: Money | None = None

    @model_validator(mode="after")
    def check_snapshot(self):
        values = self.model_dump(exclude={"source", "as_of"})
        if self.source != "manual_snapshot" and (self.as_of or any(v is not None for v in values.values())):
            raise ValueError("Historical values require an explicitly dated manual snapshot.")
        if self.source == "manual_snapshot" and self.as_of is None:
            raise ValueError("A manual history snapshot needs an as-of date.")
        counts = [self.count_30d, self.count_90d, self.count_180d, self.count_365d, self.prior_count]
        known_counts = [v for v in counts if v is not None]
        if known_counts != sorted(known_counts):
            raise ValueError("Known purchase counts must not decrease across larger history windows.")
        return self


class PredictionRequest(Contract):
    schema_version: Literal["1.0"] = "1.0"
    available_at_purchase: Annotated[bool, Field(strict=True)] = False
    customer: Customer
    purchase: Purchase
    history: History

    @model_validator(mode="after")
    def check_context(self):
        expected = "none" if self.customer.kind == "new" else "not_provided"
        if self.customer.kind == "new" and self.history.source != expected:
            raise ValueError("New customers must explicitly declare no prior history.")
        if self.customer.kind == "returning" and self.history.source == "none":
            raise ValueError("Missing returning-customer history must not be declared as no history.")
        if self.history.as_of and self.history.as_of > self.purchase.purchase_date:
            raise ValueError("The historical snapshot cannot be dated after the purchase.")
        return self


class CapabilityState(StrEnum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    NOT_IMPLEMENTED = "not_implemented"


class Capability(Contract):
    status: CapabilityState
    reason: str


class CapabilitiesResponse(Contract):
    schema_version: Literal["1.0"] = "1.0"
    phase: Literal[2] = 2
    classification: Capability
    regression: Capability
    explainability: dict[Literal["classification_local", "classification_global", "regression_local", "regression_global"], Capability]
    scenario_lab: Capability


class HealthResponse(Contract):
    status: Literal["ok"] = "ok"
    service: Literal["etai-webapp"] = "etai-webapp"
    phase: Literal[2] = 2


class ClassificationPrediction(Contract):
    status: CapabilityState
    probability: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None
    decision: bool | None = None
    threshold: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None
    model_id: str | None = None

    @model_validator(mode="after")
    def check_output(self):
        outputs = (self.probability, self.decision, self.threshold, self.model_id)
        if self.status == CapabilityState.AVAILABLE:
            if any(value is None for value in outputs):
                raise ValueError("An available classifier requires actual outputs and artifact identity.")
            if self.decision != (self.probability >= self.threshold):
                raise ValueError("Decision must use the returned saved threshold.")
        elif any(value is not None for value in outputs):
            raise ValueError("An unavailable classifier cannot contain prediction values.")
        return self


class RegressionPrediction(Contract):
    status: CapabilityState
    conditional_spend_90d: Money | None = None
    model_id: str | None = None
    currency: Literal["EUR"] = "EUR"


class PredictionResponse(Contract):
    """Real Classification output; Regression and combination remain unimplemented."""
    schema_version: Literal["1.0"] = "1.0"
    classification: ClassificationPrediction
    regression: RegressionPrediction
    combined_interpretation: str | None = None
    diagnostics: list[str] = Field(default_factory=list)


class ApiError(Contract):
    code: str
    message: str
    fields: dict[str, str] = Field(default_factory=dict)


class ErrorResponse(Contract):
    schema_version: Literal["1.0"] = "1.0"
    error: ApiError


class UnavailableResponse(ErrorResponse):
    predictions: PredictionResponse
