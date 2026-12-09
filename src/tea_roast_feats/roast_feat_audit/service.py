"""SHA-256 hash-chained audit ledger with tamper detection and atomic JSON snapshot export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from tea_roast_feats.teahouse_wal_store import TeahouseWalStore, utc_now_iso

from .contracts import (
    GENESIS_HASH,
    AuditChainEntry,
    AuditTamperError,
    AuditVerificationReport,
)


class RoastFeatAuditService:
    """Maintains an append-only SHA-256 provenance chain and atomic JSON exporter.

    Tracks the active vault `config_hash` in a local snapshot cache and responds
    to cache invalidation broadcasts whenever contract policies are published or
    rolled back.
    """

    def __init__(self, store: TeahouseWalStore, config_hash: str = "seed-v3") -> None:
        self.store = store
        self.active_config_hash = config_hash
        self._summary_cache: dict[str, dict[str, Any]] = {}
        self.invalidation_count = 0

    def invalidate_cache(self, new_config_hash: str) -> None:
        """Invalidate cached audit snapshots upon vault contract change."""
        self._summary_cache.clear()
        self.active_config_hash = new_config_hash
        self.invalidation_count += 1

    @staticmethod
    def compute_entry_hash(
        batch_id: str,
        config_hash: str,
        payload_json: str,
        prev_hash: str,
        created_at_utc: str,
    ) -> str:
        envelope = {
            "batch_id": batch_id,
            "config_hash": config_hash,
            "payload_json": payload_json,
            "prev_hash": prev_hash,
            "created_at_utc": created_at_utc,
        }
        canonical = json.dumps(envelope, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def record_batch_provenance(
        self,
        batch_id: str,
        config_hash: str,
        payload: dict[str, Any],
        created_at_utc: str | None = None,
    ) -> AuditChainEntry:
        if config_hash != self.active_config_hash:
            self.invalidate_cache(config_hash)

        existing = self.store.fetch_audit_entries()
        prev_hash = existing[-1]["entry_hash"] if existing else GENESIS_HASH
        ts = created_at_utc or utc_now_iso()
        canonical_payload = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        entry_hash = self.compute_entry_hash(
            batch_id=batch_id,
            config_hash=config_hash,
            payload_json=canonical_payload,
            prev_hash=prev_hash,
            created_at_utc=ts,
        )
        seq_no = self.store.append_audit_entry(
            batch_id=batch_id,
            config_hash=config_hash,
            payload_json=canonical_payload,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            created_at_utc=ts,
        )
        self._summary_cache.pop(self.active_config_hash, None)
        return AuditChainEntry(
            seq_no=seq_no,
            batch_id=batch_id,
            config_hash=config_hash,
            payload=json.loads(canonical_payload),
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            created_at_utc=ts,
        )

    def list_entries(self) -> list[AuditChainEntry]:
        rows = self.store.fetch_audit_entries()
        entries: list[AuditChainEntry] = []
        for row in rows:
            entries.append(
                AuditChainEntry(
                    seq_no=int(row["seq_no"]),
                    batch_id=str(row["batch_id"]),
                    config_hash=str(row["config_hash"]),
                    payload=json.loads(row["payload_json"]),
                    prev_hash=str(row["prev_hash"]),
                    entry_hash=str(row["entry_hash"]),
                    created_at_utc=str(row["created_at_utc"]),
                )
            )
        return entries

    def verify_chain(self) -> AuditVerificationReport:
        """Verify every link and payload digest from genesis to the latest entry."""
        rows = self.store.fetch_audit_entries()
        if not rows:
            return AuditVerificationReport(
                valid=True,
                total_entries=0,
                latest_hash=GENESIS_HASH,
                broken_seq_no=None,
                reason_code="OK_EMPTY",
                details=("No audit records written yet",),
            )

        expected_prev = GENESIS_HASH
        details: list[str] = []
        for row in rows:
            seq_no = int(row["seq_no"])
            if row["prev_hash"] != expected_prev:
                details.append(
                    f"seq {seq_no} prev_hash mismatch: expected {expected_prev[:12]}, got {row['prev_hash'][:12]}"
                )
                return AuditVerificationReport(
                    valid=False,
                    total_entries=len(rows),
                    latest_hash=expected_prev,
                    broken_seq_no=seq_no,
                    reason_code="AUDIT_TAMPER_DETECTED",
                    details=tuple(details),
                )
            recomputed = self.compute_entry_hash(
                batch_id=str(row["batch_id"]),
                config_hash=str(row["config_hash"]),
                payload_json=str(row["payload_json"]),
                prev_hash=str(row["prev_hash"]),
                created_at_utc=str(row["created_at_utc"]),
            )
            if recomputed != row["entry_hash"]:
                details.append(
                    f"seq {seq_no} entry_hash mismatch: stored {row['entry_hash'][:12]}, recomputed {recomputed[:12]}"
                )
                return AuditVerificationReport(
                    valid=False,
                    total_entries=len(rows),
                    latest_hash=expected_prev,
                    broken_seq_no=seq_no,
                    reason_code="AUDIT_TAMPER_DETECTED",
                    details=tuple(details),
                )
            expected_prev = str(row["entry_hash"])

        return AuditVerificationReport(
            valid=True,
            total_entries=len(rows),
            latest_hash=expected_prev,
            broken_seq_no=None,
            reason_code="OK",
            details=(f"Verified {len(rows)} SHA-256 chained audit records",),
        )

    def summarize_provenance(self) -> dict[str, Any]:
        """Return cached summary statistics keyed by active_config_hash."""
        cached = self._summary_cache.get(self.active_config_hash)
        if cached is not None:
            return dict(cached)

        entries = self.list_entries()
        by_tier: dict[str, int] = {}
        total_baskets = 0
        total_ood = 0
        for entry in entries:
            payload = entry.payload
            total_baskets += int(payload.get("active_count", 0))
            total_ood += int(payload.get("ood_rejected_count", 0))
            for tier_name, cnt in (payload.get("probe_tier_counts") or {}).items():
                by_tier[tier_name] = by_tier.get(tier_name, 0) + int(cnt)

        summary = {
            "active_config_hash": self.active_config_hash,
            "chain_length": len(entries),
            "total_baskets": total_baskets,
            "total_ood_rejected": total_ood,
            "probe_tier_counts": by_tier,
        }
        self._summary_cache[self.active_config_hash] = summary
        return dict(summary)

    def export_snapshot_atomic(self, output_path: str | Path) -> dict[str, Any]:
        """Verify integrity and atomically write JSON snapshot to disk via temp+fsync+replace."""
        verification = self.verify_chain()
        if not verification.valid:
            raise AuditTamperError(
                f"AUDIT_TAMPER_DETECTED at seq_no={verification.broken_seq_no}: "
                + "; ".join(verification.details),
                broken_seq_no=verification.broken_seq_no,
            )

        entries = self.list_entries()
        snapshot = {
            "exported_at_utc": utc_now_iso(),
            "active_config_hash": self.active_config_hash,
            "verification": verification.to_dict(),
            "summary": self.summarize_provenance(),
            "entries": [entry.to_dict() for entry in entries],
        }
        serialized = json.dumps(snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".roast_audit_", suffix=".tmp", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, str(dest))
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        return {
            "output_path": str(dest),
            "entry_count": len(entries),
            "latest_hash": verification.latest_hash,
            "active_config_hash": self.active_config_hash,
        }
