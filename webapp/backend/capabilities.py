"""Truthful phase capabilities; file existence alone never establishes readiness."""

from .schemas import CapabilitiesResponse, Capability, CapabilityState


def get_capabilities(service, explanations=None, scenarios=None, customers=None,
                     regression=None, regression_explanations=None) -> CapabilitiesResponse:
    """Use initialized service readiness, not file existence, to report availability."""
    explanation = Capability(status=CapabilityState.AVAILABLE if explanations and explanations.available else CapabilityState.UNAVAILABLE,
                            reason=explanations.reason if explanations else "Classification SHAP reference is unavailable.")
    combined_ready = bool(service.available and regression and regression.available)
    regression_explanation_ready = bool(combined_ready and regression_explanations and regression_explanations.available)
    combined = Capability(status=CapabilityState.AVAILABLE if combined_ready else CapabilityState.UNAVAILABLE,
                          reason="Combined prediction available." if combined_ready else "Combined prediction requires an available classifier and Regression candidate.")
    regression_explanation = Capability(
        status=CapabilityState.AVAILABLE if regression_explanation_ready else CapabilityState.UNAVAILABLE,
        reason="Regression explanations available." if regression_explanation_ready else "Regression explanations require combined prediction and a compatible reference.")
    return CapabilitiesResponse(
        classification=Capability(
            status=CapabilityState.AVAILABLE if service.available else CapabilityState.UNAVAILABLE,
            reason=service.reason,
        ),
        regression=combined,
        explainability={"classification_local": explanation, "classification_global": explanation,
                        "regression_local": regression_explanation, "regression_global": regression_explanation},
        scenario_lab=Capability(status=CapabilityState.AVAILABLE if scenarios and scenarios.available else CapabilityState.UNAVAILABLE,
                               reason=scenarios.reason if scenarios else "Scenario Lab is unavailable."),
        customer_explorer=Capability(status=CapabilityState.AVAILABLE if customers and customers.available else CapabilityState.UNAVAILABLE,
                                     reason=customers.reason if customers else "Customer catalogue is unavailable."),
    )
