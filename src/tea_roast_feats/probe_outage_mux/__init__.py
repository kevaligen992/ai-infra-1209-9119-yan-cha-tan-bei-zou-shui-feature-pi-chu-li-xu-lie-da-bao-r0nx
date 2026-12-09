"""3-tier online thermocouple outage fallback mux cached by config_hash."""

from .contracts import (
    FallbackTier,
    ProbeBoundsConfig,
    ProbeResolutionResult,
)
from .service import ProbeOutageMuxService

__all__ = [
    "FallbackTier",
    "ProbeBoundsConfig",
    "ProbeOutageMuxService",
    "ProbeResolutionResult",
]
