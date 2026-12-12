"""Truthful phase capabilities; file existence alone never establishes readiness."""

from .schemas import CapabilitiesResponse, Capability, CapabilityState


def get_capabilities(service) -> CapabilitiesResponse:
    """Use initialized service readiness, not file existence, to report availability."""
    planned = Capability(status=CapabilityState.NOT_IMPLEMENTED, reason="Scheduled for a later approved phase.")
    return CapabilitiesResponse(
        classification=Capability(
            status=CapabilityState.AVAILABLE if service.available else CapabilityState.UNAVAILABLE,
            reason=service.reason,
        ),
        regression=Capability(status=CapabilityState.NOT_IMPLEMENTED, reason="Final regression delivery is pending team integration."),
        explainability={name: planned for name in (
            "classification_local", "classification_global", "regression_local", "regression_global"
        )},
        scenario_lab=planned,
    )
