"""SHA-256 hash-chained feature provenance audit ledger and atomic JSON exporter."""

from .contracts import (
    AuditChainEntry,
    AuditTamperError,
    AuditVerificationReport,
)
from .service import RoastFeatAuditService

__all__ = [
    "AuditChainEntry",
    "AuditTamperError",
    "AuditVerificationReport",
    "RoastFeatAuditService",
]
