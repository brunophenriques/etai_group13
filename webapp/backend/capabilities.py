"""Truthful phase capabilities; file existence alone never establishes readiness."""

from .schemas import CapabilitiesResponse, Capability, CapabilityState


def get_capabilities() -> CapabilitiesResponse:
    """Report implementation status without importing ML code or inspecting artifacts."""
    planned = Capability(status=CapabilityState.NOT_IMPLEMENTED, reason="Scheduled for a later approved phase.")
    return CapabilitiesResponse(
        classification=Capability(
            status=CapabilityState.UNAVAILABLE,
            reason="Saved-pipeline inference is not connected in Phase 1; no model is loaded.",
        ),
        regression=Capability(status=CapabilityState.NOT_IMPLEMENTED, reason="Final regression delivery is pending team integration."),
        explainability={name: planned for name in (
            "classification_local", "classification_global", "regression_local", "regression_global"
        )},
        scenario_lab=planned,
    )
