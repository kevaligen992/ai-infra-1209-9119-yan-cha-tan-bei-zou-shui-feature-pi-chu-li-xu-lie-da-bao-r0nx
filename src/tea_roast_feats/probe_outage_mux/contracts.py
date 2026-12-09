"""Contracts for 3-tier thermocouple probe outage fallback multiplexing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

FallbackTier = Literal["LIVE_PROBE", "KILN_ROLLING_MEDIAN", "CULTIVAR_BASELINE", "PADDING_SKIPPED"]


@dataclass(frozen=True)
class ProbeBoundsConfig:
    """Physical sanity bounds and rolling quorum parameters for kiln thermocouples."""

    temp_min_c: float = 20.0
    temp_max_c: float = 450.0
    probe_stale_sec: int = 300
    rolling_window_size: int = 5
    rolling_min_samples: int = 2

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProbeBoundsConfig":
        return cls(
            temp_min_c=float(data.get("temp_min_c", 20.0)),
            temp_max_c=float(data.get("temp_max_c", 450.0)),
            probe_stale_sec=int(data.get("probe_stale_sec", 300)),
            rolling_window_size=max(1, int(data.get("rolling_window_size", 5))),
            rolling_min_samples=max(1, int(data.get("rolling_min_samples", 2))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "temp_min_c": self.temp_min_c,
            "temp_max_c": self.temp_max_c,
            "probe_stale_sec": self.probe_stale_sec,
            "rolling_window_size": self.rolling_window_size,
            "rolling_min_samples": self.rolling_min_samples,
        }


@dataclass(frozen=True)
class ProbeResolutionResult:
    """Output record documenting the selected temperature and fallback tier."""

    basket_id: str
    kiln_pit_id: str
    cultivar: str
    roast_stage: str
    resolved_temp_c: float
    raw_temp_c: float | None
    tier: FallbackTier
    outage_reason: str
    config_hash: str
    history_samples_used: int = 0
    is_padding: bool = False
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "basket_id": self.basket_id,
            "kiln_pit_id": self.kiln_pit_id,
            "cultivar": self.cultivar,
            "roast_stage": self.roast_stage,
            "resolved_temp_c": self.resolved_temp_c,
            "raw_temp_c": self.raw_temp_c,
            "tier": self.tier,
            "outage_reason": self.outage_reason,
            "config_hash": self.config_hash,
            "history_samples_used": self.history_samples_used,
            "is_padding": self.is_padding,
            "reason_codes": list(self.reason_codes),
        }
