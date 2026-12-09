"""Unit tests for teahouse_feat_vault SQLite WAL optimistic locking and invalidation broadcast."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tea_roast_feats.oolong_schema_bridge import OolongSchemaBridgeService
from tea_roast_feats.probe_outage_mux import ProbeOutageMuxService
from tea_roast_feats.roast_feat_audit import RoastFeatAuditService
from tea_roast_feats.teahouse_feat_vault import TeahouseFeatVaultService
from tea_roast_feats.teahouse_wal_store import (
    OptimisticVersionConflictError,
    TargetContractNotFoundError,
    TeahouseWalStore,
)


class TestTeahouseFeatVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "vault.sqlite"
        self.store = TeahouseWalStore(self.db_path)
        self.bridge = OolongSchemaBridgeService()
        self.mux = ProbeOutageMuxService()
        self.audit = RoastFeatAuditService(store=self.store)
        self.vault = TeahouseFeatVaultService(
            store=self.store,
            schema_bridge=self.bridge,
            probe_mux=self.mux,
            audit_service=self.audit,
        )

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_initial_seed_policy_active_and_synced(self) -> None:
        active = self.vault.get_active_snapshot()
        self.assertEqual(active.version, 1)
        self.assertEqual(self.bridge.active_config_hash, active.config_hash)
        self.assertEqual(self.mux.active_config_hash, active.config_hash)
        self.assertEqual(self.audit.active_config_hash, active.config_hash)

    def test_optimistic_lock_and_hash_invalidation(self) -> None:
        v1 = self.vault.get_active_snapshot()
        receipt = self.vault.publish_contract(
            policy_updates={"probe_bounds": {"temp_max_c": 410.0, "rolling_min_samples": 3}},
            expected_version=1,
            author="master_lin",
            reason="tighten kiln thermal ceiling",
        )
        self.assertEqual(receipt.active_snapshot.version, 2)
        self.assertNotEqual(receipt.old_hash, receipt.new_hash)
        self.assertEqual(
            set(receipt.invalidated_modules),
            {"oolong_schema_bridge", "probe_outage_mux", "roast_feat_audit"},
        )
        self.assertEqual(self.bridge.active_config_hash, receipt.new_hash)
        self.assertEqual(self.mux.active_config_hash, receipt.new_hash)
        self.assertEqual(self.audit.active_config_hash, receipt.new_hash)
        self.assertAlmostEqual(self.mux.bounds.temp_max_c, 410.0)

        # Stale expected_version=1 must fail with OptimisticVersionConflictError
        with self.assertRaises(OptimisticVersionConflictError) as ctx:
            self.vault.publish_contract(
                policy_updates={"probe_bounds": {"temp_max_c": 430.0}},
                expected_version=v1.version,
                author="stale_client",
                reason="stale overwrite attempt",
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.current_version, 2)

    def test_rollback_restores_prior_hash_and_broadcasts_invalidation(self) -> None:
        v1_hash = self.vault.get_active_snapshot().config_hash
        self.vault.publish_contract(
            policy_updates={"probe_bounds": {"temp_max_c": 395.0}},
            expected_version=1,
            author="master_chen",
            reason="upgrade to v2",
        )
        rb_receipt = self.vault.rollback_contract(
            target_version=1,
            expected_version=2,
            author="master_chen",
            reason="revert to baseline v1",
        )
        self.assertEqual(rb_receipt.active_snapshot.version, 1)
        self.assertEqual(rb_receipt.new_hash, v1_hash)
        self.assertEqual(self.bridge.active_config_hash, v1_hash)
        self.assertEqual(self.mux.active_config_hash, v1_hash)
        self.assertEqual(self.audit.active_config_hash, v1_hash)

    def test_rollback_with_stale_expected_version_rejected(self) -> None:
        self.vault.publish_contract(
            policy_updates={"welford_config": {"clip_z": 6.0}},
            expected_version=1,
            author="master_lin",
            reason="tighten clip",
        )
        with self.assertRaises(OptimisticVersionConflictError):
            self.vault.rollback_contract(target_version=1, expected_version=1)

    def test_rollback_unknown_target_version_raises(self) -> None:
        with self.assertRaises(TargetContractNotFoundError):
            self.vault.rollback_contract(target_version=99, expected_version=1)

    def test_invalidation_events_persisted_in_sqlite_wal(self) -> None:
        self.vault.publish_contract(
            policy_updates={"pack_ood_config": {"energy_threshold": -0.25}},
            expected_version=1,
            author="qa_lead",
            reason="adjust ood gate",
        )
        events = self.vault.list_invalidation_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["version"], 2)
        self.assertEqual(
            events[0]["targets"],
            ["oolong_schema_bridge", "probe_outage_mux", "roast_feat_audit"],
        )


if __name__ == "__main__":
    unittest.main()
