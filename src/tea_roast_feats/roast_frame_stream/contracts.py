"""Contracts for the streaming water-loss frame assembler.

A *frame stream* accepts the same sampling payload as the legacy batch endpoint,
but the baskets may arrive out of order across multiple chunks and chunks may
carry padding (empty) slots. On sealing, the stream reassembles every active
basket in the exact canonical order used by :class:`RoastFeaturePipeline`, so
each basket's standardized vector, probabilities and fire-adjustment advice are
bit-identical to a whole-batch assembly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


FRAME_STATUS_ACTIVE: Literal["ACTIVE"] = "ACTIVE"
FRAME_STATUS_VOID: Literal["VOID"] = "VOID"

FrameStatus = Literal["ACTIVE", "VOID"]


class FrameStreamError(ValueError):
    """Raised on invalid stream operations (unknown stream, duplicate basket, seal after void)."""


class FrameStreamSealedError(FrameStreamError):
    """Raised when ingestion or withdrawal targets an already sealed stream."""


@dataclass(frozen=True)
class FrameAdviceRecord:
    """Per-basket fire-adjustment advice with its evidence and lifecycle status.

    `probe_reading_id` identifies the concrete thermocouple evidence backing the
    advice: a live reading id when the live probe tier was used, or the fallback
    evidence key when a median/baseline tier was used. Withdrawing that evidence
    flips the record to ``VOID`` without touching any unrelated basket.
    """

    basket_id: str
    slot_index: int
    kiln_pit_id: str
    roast_ts_utc: str
    recommended_action: str
    calibrated_probs: dict[str, float]
    raw_logits: tuple[float, ...]
    feature_vector: tuple[float, ...]
    helmholtz_energy: float
    feature_norm_sq: float
    is_ood: bool
    probe_tier: str
    probe_reading_id: str
    reason_codes: tuple[str, ...]
    status: FrameStatus = FRAME_STATUS_ACTIVE
    void_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "basket_id": self.basket_id,
            "slot_index": self.slot_index,
            "kiln_pit_id": self.kiln_pit_id,
            "roast_ts_utc": self.roast_ts_utc,
            "recommended_action": self.recommended_action,
            "calibrated_probs": dict(self.calibrated_probs),
            "raw_logits": list(self.raw_logits),
            "feature_vector": list(self.feature_vector),
            "helmholtz_energy": self.helmholtz_energy,
            "feature_norm_sq": self.feature_norm_sq,
            "is_ood": self.is_ood,
            "probe_tier": self.probe_tier,
            "probe_reading_id": self.probe_reading_id,
            "reason_codes": list(self.reason_codes),
            "status": self.status,
            "void_reason": self.void_reason,
        }


@dataclass(frozen=True)
class StreamIngestResult:
    """Acknowledgement for one chunk ingestion attempt."""

    stream_id: str
    accepted_baskets: int
    accepted_padding: int
    duplicate_baskets: int
    total_baskets: int
    total_padding: int
    sealed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "accepted_baskets": self.accepted_baskets,
            "accepted_padding": self.accepted_padding,
            "duplicate_baskets": self.duplicate_baskets,
            "total_baskets": self.total_baskets,
            "total_padding": self.total_padding,
            "sealed": self.sealed,
        }


@dataclass(frozen=True)
class FrameSealResult:
    """Canonical framed output: the single quality-control-recognized result of a stream."""

    stream_id: str
    request_id: str
    frame_id: str
    batch_id: str
    config_hash: str
    cutoff_ts_utc: str
    active_count: int
    padding_count: int
    ood_rejected_count: int
    probe_tier_counts: dict[str, int]
    guard_summary: dict[str, Any]
    welford_moments: dict[str, Any]
    packed_batch: dict[str, Any]
    advice: tuple[FrameAdviceRecord, ...]
    audit_entry: dict[str, Any]
    attempt: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "request_id": self.request_id,
            "frame_id": self.frame_id,
            "batch_id": self.batch_id,
            "config_hash": self.config_hash,
            "cutoff_ts_utc": self.cutoff_ts_utc,
            "active_count": self.active_count,
            "padding_count": self.padding_count,
            "ood_rejected_count": self.ood_rejected_count,
            "probe_tier_counts": dict(self.probe_tier_counts),
            "guard_summary": dict(self.guard_summary),
            "welford_moments": {k: dict(v) for k, v in self.welford_moments.items()},
            "packed_batch": dict(self.packed_batch),
            "advice": [rec.to_dict() for rec in self.advice],
            "audit_entry": dict(self.audit_entry),
            "attempt": self.attempt,
        }


@dataclass(frozen=True)
class StreamWithdrawalResult:
    """Outcome of withdrawing a probe reading: only evidence-dependent advice is voided."""

    stream_id: str
    withdrawn_reading_id: str
    voided_basket_ids: tuple[str, ...]
    untouched_active_basket_ids: tuple[str, ...]
    active_advice_count: int
    void_advice_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "withdrawn_reading_id": self.withdrawn_reading_id,
            "voided_basket_ids": list(self.voided_basket_ids),
            "untouched_active_basket_ids": list(self.untouched_active_basket_ids),
            "active_advice_count": self.active_advice_count,
            "void_advice_count": self.void_advice_count,
        }


@dataclass(frozen=True)
class StreamStatus:
    """Serializable snapshot of a stream's lifecycle for the furnace-side operator."""

    stream_id: str
    request_id: str
    sealed: bool
    frame_id: str | None
    total_baskets: int
    total_padding: int
    active_advice_count: int
    void_advice_count: int
    withdrawn_reading_ids: tuple[str, ...]
    config_hash: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "request_id": self.request_id,
            "sealed": self.sealed,
            "frame_id": self.frame_id,
            "total_baskets": self.total_baskets,
            "total_padding": self.total_padding,
            "active_advice_count": self.active_advice_count,
            "void_advice_count": self.void_advice_count,
            "withdrawn_reading_ids": list(self.withdrawn_reading_ids),
            "config_hash": self.config_hash,
        }
