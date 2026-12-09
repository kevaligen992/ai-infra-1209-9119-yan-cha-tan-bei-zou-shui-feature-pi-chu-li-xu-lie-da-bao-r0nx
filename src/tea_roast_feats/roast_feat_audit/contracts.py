"""Contracts for SHA-256 hash-chained feature provenance auditing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


GENESIS_HASH = "0" * 64


class AuditTamperError(RuntimeError):
    """Raised when hash-chain verification detects payload corruption or broken linkage."""

    def __init__(self, message: str, broken_seq_no: int | None = None) -> None:
        self.broken_seq_no = broken_seq_no
        super().__init__(message)


@dataclass(frozen=True)
class AuditChainEntry:
    """Single immutable SHA-256 chained audit record for an assembled feature batch."""

    seq_no: int
    batch_id: str
    config_hash: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_no": self.seq_no,
            "batch_id": self.batch_id,
            "config_hash": self.config_hash,
            "payload": dict(self.payload),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "created_at_utc": self.created_at_utc,
        }


@dataclass(frozen=True)
class AuditVerificationReport:
    """Integrity audit report over the full provenance hash chain."""

    valid: bool
    total_entries: int
    latest_hash: str
    broken_seq_no: int | None = None
    reason_code: str = "OK"
    details: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "total_entries": self.total_entries,
            "latest_hash": self.latest_hash,
            "broken_seq_no": self.broken_seq_no,
            "reason_code": self.reason_code,
            "details": list(self.details),
        }
