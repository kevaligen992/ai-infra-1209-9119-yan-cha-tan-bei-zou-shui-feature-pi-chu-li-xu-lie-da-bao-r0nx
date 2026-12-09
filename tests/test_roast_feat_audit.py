"""Unit tests for roast_feat_audit SHA-256 hash chain and atomic export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tea_roast_feats.roast_feat_audit import AuditTamperError, RoastFeatAuditService
from tea_roast_feats.roast_feat_audit.contracts import GENESIS_HASH
from tea_roast_feats.teahouse_wal_store import TeahouseWalStore


class TestRoastFeatAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "audit.sqlite"
        self.store = TeahouseWalStore(self.db_path)
        self.audit = RoastFeatAuditService(store=self.store, config_hash="cfg-hash-1")

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_hash_chain_links_from_genesis(self) -> None:
        e1 = self.audit.record_batch_provenance(
            batch_id="BATCH-001",
            config_hash="cfg-hash-1",
            payload={"active_count": 3, "ood_rejected_count": 0},
        )
        e2 = self.audit.record_batch_provenance(
            batch_id="BATCH-002",
            config_hash="cfg-hash-1",
            payload={"active_count": 2, "ood_rejected_count": 1},
        )
        self.assertEqual(e1.prev_hash, GENESIS_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        report = self.audit.verify_chain()
        self.assertTrue(report.valid)
        self.assertEqual(report.total_entries, 2)
        self.assertEqual(report.latest_hash, e2.entry_hash)

    def test_tamper_detection_catches_modified_payload(self) -> None:
        e1 = self.audit.record_batch_provenance(
            batch_id="BATCH-001",
            config_hash="cfg-hash-1",
            payload={"active_count": 4, "ood_rejected_count": 0},
        )
        self.audit.record_batch_provenance(
            batch_id="BATCH-002",
            config_hash="cfg-hash-1",
            payload={"active_count": 5, "ood_rejected_count": 1},
        )
        self.store.update_audit_payload_for_test(
            e1.seq_no,
            json.dumps({"active_count": 999, "ood_rejected_count": 0}, sort_keys=True),
        )
        report = self.audit.verify_chain()
        self.assertFalse(report.valid)
        self.assertEqual(report.broken_seq_no, e1.seq_no)
        self.assertEqual(report.reason_code, "AUDIT_TAMPER_DETECTED")

    def test_atomic_export_succeeds_on_valid_chain(self) -> None:
        self.audit.record_batch_provenance(
            batch_id="BATCH-EXP-1",
            config_hash="cfg-hash-1",
            payload={"active_count": 2, "ood_rejected_count": 0, "probe_tier_counts": {"LIVE_PROBE": 2}},
        )
        out_file = Path(self.tmpdir.name) / "exports" / "snapshot.json"
        receipt = self.audit.export_snapshot_atomic(out_file)
        self.assertTrue(out_file.is_file())
        self.assertEqual(receipt["entry_count"], 1)
        data = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertTrue(data["verification"]["valid"])
        self.assertEqual(data["summary"]["total_baskets"], 2)

    def test_atomic_export_blocked_when_chain_tampered(self) -> None:
        e1 = self.audit.record_batch_provenance(
            batch_id="BATCH-TAMPER",
            config_hash="cfg-hash-1",
            payload={"active_count": 1, "ood_rejected_count": 0},
        )
        self.store.update_audit_payload_for_test(e1.seq_no, '{"active_count": 777}')
        out_file = Path(self.tmpdir.name) / "blocked.json"
        with self.assertRaises(AuditTamperError):
            self.audit.export_snapshot_atomic(out_file)
        self.assertFalse(out_file.exists())

    def test_empty_chain_verifies_cleanly(self) -> None:
        report = self.audit.verify_chain()
        self.assertTrue(report.valid)
        self.assertEqual(report.reason_code, "OK_EMPTY")
        self.assertEqual(report.latest_hash, GENESIS_HASH)

    def test_cache_invalidation_clears_summary_cache(self) -> None:
        self.audit.record_batch_provenance(
            batch_id="BATCH-CACHE-1",
            config_hash="cfg-hash-1",
            payload={"active_count": 2, "ood_rejected_count": 0},
        )
        s1 = self.audit.summarize_provenance()
        self.assertEqual(s1["active_config_hash"], "cfg-hash-1")
        self.audit.invalidate_cache("cfg-hash-2")
        self.assertEqual(self.audit.invalidation_count, 1)
        s2 = self.audit.summarize_provenance()
        self.assertEqual(s2["active_config_hash"], "cfg-hash-2")


if __name__ == "__main__":
    unittest.main()
