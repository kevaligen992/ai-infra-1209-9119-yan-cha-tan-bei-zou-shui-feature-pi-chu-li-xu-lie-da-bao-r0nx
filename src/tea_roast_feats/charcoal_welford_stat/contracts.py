"""Contracts for Welford online standardization of charcoal-bed telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


MONITORED_STAT_FIELDS: tuple[str, ...] = (
    "charcoal_bed_temp_c",
    "leaf_moisture_pct",
    "flue_humidity_pct",
    "moisture_loss_rate_pct_per_hr",
    "ash_blanket_cm",
    "roast_duration_min",
)


@dataclass(frozen=True)
class WelfordConfig:
    """Numerical guardrails for online Welford variance and z-score clipping."""

    eps: float = 1e-8
    clip_z: float = 8.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WelfordConfig":
        eps = float(data.get("eps", 1e-8))
        clip_z = float(data.get("clip_z", 8.0))
        if eps <= 0.0:
            raise ValueError("Welford eps must be strictly positive")
        if clip_z <= 0.0:
            raise ValueError("Welford clip_z must be strictly positive")
        return cls(eps=eps, clip_z=clip_z)


@dataclass
class RunningWelfordMoments:
    """Single-pass Welford accumulator state for one numeric feature."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def variance(self) -> float:
        if self.count <= 0:
            return 0.0
        return max(0.0, self.m2 / float(self.count))

    def std(self, eps: float) -> float:
        import math

        return math.sqrt(self.variance() + eps)

    def to_dict(self, eps: float = 1e-8) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": round(self.mean, 10),
            "m2": round(self.m2, 10),
            "variance": round(self.variance(), 10),
            "std": round(self.std(eps), 10),
        }


@dataclass(frozen=True)
class StandardizedRoastVector:
    """Standardized feature values and numerical diagnostics for one roast frame."""

    basket_id: str
    z_features: dict[str, float]
    raw_features: dict[str, float]
    zero_variance_fields: tuple[str, ...] = field(default_factory=tuple)
    is_padding: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "basket_id": self.basket_id,
            "z_features": dict(self.z_features),
            "raw_features": dict(self.raw_features),
            "zero_variance_fields": list(self.zero_variance_fields),
            "is_padding": self.is_padding,
        }
