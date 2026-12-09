"""Contracts for point-in-time roast stream alignment and cup-tasting label isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


class TastingLeakageError(ValueError):
    """Raised when strict leakage enforcement rejects future cup-tasting records."""


def parse_utc_timestamp(ts_text: str) -> datetime:
    """Parse an ISO-8601 timestamp string and normalize it to UTC."""
    text = str(ts_text or "").strip()
    if not text:
        raise ValueError("Timestamp string cannot be empty")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class RoastTelemetryEvent:
    """Raw basket telemetry payload paired with its sampling timestamp."""

    basket_id: str
    kiln_pit_id: str
    roast_ts_utc: str
    raw_payload: dict[str, Any]
    is_padding: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RoastTelemetryEvent":
        basket_id = str(data.get("basket_id", "")).strip()
        if not basket_id:
            raise ValueError("basket_id is required on telemetry event")
        kiln_pit_id = str(data.get("kiln_pit_id", "")).strip() or "pit-unknown"
        roast_ts_utc = str(data.get("roast_ts_utc", "")).strip()
        parse_utc_timestamp(roast_ts_utc)
        return cls(
            basket_id=basket_id,
            kiln_pit_id=kiln_pit_id,
            roast_ts_utc=roast_ts_utc,
            raw_payload=dict(data),
            is_padding=bool(data.get("is_padding", False)),
        )


@dataclass(frozen=True)
class CupTastingLabel:
    """Post-roast sensory evaluation label assessing scorched notes and aroma grade."""

    basket_id: str
    tasting_ts_utc: str
    scorched_note_score: float
    aroma_grade: str
    reviewer: str = "panel_default"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CupTastingLabel":
        basket_id = str(data.get("basket_id", "")).strip()
        tasting_ts_utc = str(data.get("tasting_ts_utc", "")).strip()
        parse_utc_timestamp(tasting_ts_utc)
        return cls(
            basket_id=basket_id,
            tasting_ts_utc=tasting_ts_utc,
            scorched_note_score=float(data.get("scorched_note_score", 0.0)),
            aroma_grade=str(data.get("aroma_grade", "ungraded")),
            reviewer=str(data.get("reviewer", "panel_default")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "basket_id": self.basket_id,
            "tasting_ts_utc": self.tasting_ts_utc,
            "scorched_note_score": self.scorched_note_score,
            "aroma_grade": self.aroma_grade,
            "reviewer": self.reviewer,
        }


@dataclass(frozen=True)
class GuardedBasketEvent:
    """Point-in-time aligned roast telemetry with strictly causal tasting history."""

    basket_id: str
    kiln_pit_id: str
    roast_ts_utc: str
    effective_cutoff_utc: str
    raw_payload: dict[str, Any]
    historical_scorched_score: float
    historical_tasting_count: int
    blocked_future_tasting_count: int
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
    is_padding: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "basket_id": self.basket_id,
            "kiln_pit_id": self.kiln_pit_id,
            "roast_ts_utc": self.roast_ts_utc,
            "effective_cutoff_utc": self.effective_cutoff_utc,
            "historical_scorched_score": self.historical_scorched_score,
            "historical_tasting_count": self.historical_tasting_count,
            "blocked_future_tasting_count": self.blocked_future_tasting_count,
            "reason_codes": list(self.reason_codes),
            "is_padding": self.is_padding,
        }


@dataclass(frozen=True)
class PointInTimeGuardReport:
    """Result summary produced by RoastStreamGuardService."""

    cutoff_ts_utc: str
    events: tuple[GuardedBasketEvent, ...]
    blocked_future_events: int
    blocked_future_tastings: int
    blocked_tasting_details: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cutoff_ts_utc": self.cutoff_ts_utc,
            "event_count": len(self.events),
            "blocked_future_events": self.blocked_future_events,
            "blocked_future_tastings": self.blocked_future_tastings,
            "blocked_tasting_details": list(self.blocked_tasting_details),
            "events": [e.to_dict() for e in self.events],
        }
