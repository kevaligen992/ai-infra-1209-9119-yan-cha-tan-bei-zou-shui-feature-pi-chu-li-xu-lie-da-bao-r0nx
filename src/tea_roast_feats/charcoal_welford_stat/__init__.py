"""Welford single-pass online mean/variance standardization for charcoal roast streams."""

from .contracts import (
    RunningWelfordMoments,
    StandardizedRoastVector,
    WelfordConfig,
)
from .service import CharcoalWelfordStatService

__all__ = [
    "CharcoalWelfordStatService",
    "RunningWelfordMoments",
    "StandardizedRoastVector",
    "WelfordConfig",
]
