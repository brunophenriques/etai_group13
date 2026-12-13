"""Truthful phase capabilities; file existence alone never establishes readiness."""

from .schemas import CapabilitiesResponse, Capability, CapabilityState


def get_capabilities(service, explanations=None, scenarios=None, customers=None) -> CapabilitiesResponse:
    """Use initialized service readiness, not file existence, to report availability."""
    planned = Capability(status=CapabilityState.NOT_IMPLEMENTED, reason="Scheduled for a later approved phase.")
    explanation = Capability(status=CapabilityState.AVAILABLE if explanations and explanations.available else CapabilityState.UNAVAILABLE,
                            reason=explanations.reason if explanations else "Classification SHAP reference is unavailable.")
    return CapabilitiesResponse(
        classification=Capability(
            status=CapabilityState.AVAILABLE if service.available else CapabilityState.UNAVAILABLE,
            reason=service.reason,
        ),
        regression=Capability(status=CapabilityState.NOT_IMPLEMENTED, reason="Final regression delivery is pending team integration."),
        explainability={"classification_local": explanation, "classification_global": explanation,
                        "regression_local": planned, "regression_global": planned},
        scenario_lab=Capability(status=CapabilityState.AVAILABLE if scenarios and scenarios.available else CapabilityState.UNAVAILABLE,
                               reason=scenarios.reason if scenarios else "Scenario Lab is unavailable."),
        customer_explorer=Capability(status=CapabilityState.AVAILABLE if customers and customers.available else CapabilityState.UNAVAILABLE,
                                     reason=customers.reason if customers else "Customer catalogue is unavailable."),
    )
