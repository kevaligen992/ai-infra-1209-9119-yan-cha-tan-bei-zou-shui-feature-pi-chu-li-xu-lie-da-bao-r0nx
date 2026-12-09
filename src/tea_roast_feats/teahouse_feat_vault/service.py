"""SQLite WAL optimistic-lock contract vault and downstream cache invalidation broadcaster."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tea_roast_feats.oolong_schema_bridge.service import OolongSchemaBridgeService
from tea_roast_feats.probe_outage_mux.contracts import ProbeBoundsConfig
from tea_roast_feats.probe_outage_mux.service import ProbeOutageMuxService
from tea_roast_feats.roast_feat_audit.service import RoastFeatAuditService
from tea_roast_feats.teahouse_wal_store import (
    OptimisticVersionConflictError,
    TargetContractNotFoundError,
    TeahouseWalStore,
)

from .contracts import ContractPublishReceipt, OolongPolicySnapshot, RoastPolicyContract


DEFAULT_SEED_POLICY: dict[str, Any] = {
    "version": 1,
    "schema_generation": "v3",
    "description": "Default Wuyi rock oolong charcoal roast feature contract",
    "probe_bounds": {
        "temp_min_c": 20.0,
        "temp_max_c": 450.0,
        "probe_stale_sec": 300,
        "rolling_window_size": 5,
        "rolling_min_samples": 2,
    },
    "welford_config": {"eps": 1e-8, "clip_z": 8.0},
    "pack_ood_config": {
        "temperature": 1.25,
        "energy_threshold": -0.35,
        "norm_sq_threshold": 28.0,
        "norm_penalty_weight": 0.12,
    },
    "drift_eval_config": {
        "psi_warn_threshold": 0.1,
        "psi_alert_threshold": 0.25,
        "missing_rate_alert": 0.3,
        "bucket_eps": 0.0001,
    },
}


class TeahouseFeatVaultService:
    """Manages versioned roast feature contracts with BEGIN IMMEDIATE optimistic locking.

    Every publish or rollback broadcasts `config_hash` invalidation to
    `oolong_schema_bridge`, `probe_outage_mux`, and `roast_feat_audit`.
    """

    INVALIDATION_TARGETS: tuple[str, ...] = (
        "oolong_schema_bridge",
        "probe_outage_mux",
        "roast_feat_audit",
    )

    def __init__(
        self,
        store: TeahouseWalStore,
        schema_bridge: OolongSchemaBridgeService | None = None,
        probe_mux: ProbeOutageMuxService | None = None,
        audit_service: RoastFeatAuditService | None = None,
        seed_policy_path: str | Path | None = None,
    ) -> None:
        self.store = store
        self.schema_bridge = schema_bridge
        self.probe_mux = probe_mux
        self.audit_service = audit_service

        seed_data = dict(DEFAULT_SEED_POLICY)
        if seed_policy_path is not None and Path(seed_policy_path).is_file():
            seed_data = json.loads(Path(seed_policy_path).read_text(encoding="utf-8"))
        self.store.ensure_seed_policy(seed_data)
        active = self.get_active_snapshot()
        self._broadcast_invalidation(active.config_hash, active.policy)

    def bind_subscribers(
        self,
        schema_bridge: OolongSchemaBridgeService | None = None,
        probe_mux: ProbeOutageMuxService | None = None,
        audit_service: RoastFeatAuditService | None = None,
    ) -> None:
        """Attach downstream service facades for config_hash invalidation propagation."""
        if schema_bridge is not None:
            self.schema_bridge = schema_bridge
        if probe_mux is not None:
            self.probe_mux = probe_mux
        if audit_service is not None:
            self.audit_service = audit_service
        active = self.get_active_snapshot()
        self._broadcast_invalidation(active.config_hash, active.policy)

    def get_active_snapshot(self) -> OolongPolicySnapshot:
        rec = self.store.get_active_policy()
        return OolongPolicySnapshot(
            version=rec["version"],
            schema_generation=rec["schema_generation"],
            config_hash=rec["config_hash"],
            policy=rec["policy"],
            author=rec["author"],
            reason=rec["reason"],
            created_at_utc=rec["created_at_utc"],
        )

    def list_versions(self) -> list[dict[str, Any]]:
        return self.store.list_policy_versions()

    def list_invalidation_events(self) -> list[dict[str, Any]]:
        return self.store.list_invalidation_events()

    def publish_contract(
        self,
        policy_updates: dict[str, Any],
        expected_version: int,
        author: str = "roast_master",
        reason: str = "contract upgrade",
    ) -> ContractPublishReceipt:
        """Merge updates against active policy and commit under BEGIN IMMEDIATE optimistic lock."""
        current = self.get_active_snapshot()
        merged = self._deep_merge_policy(current.policy, policy_updates)
        validated = RoastPolicyContract.from_dict(merged)
        result = self.store.publish_policy(
            new_policy=validated.to_dict(),
            expected_version=expected_version,
            author=author,
            reason=reason,
            invalidation_targets=list(self.INVALIDATION_TARGETS),
        )
        active_rec = result["active_record"]
        snapshot = OolongPolicySnapshot(
            version=active_rec["version"],
            schema_generation=active_rec["schema_generation"],
            config_hash=active_rec["config_hash"],
            policy=active_rec["policy"],
            author=active_rec["author"],
            reason=active_rec["reason"],
            created_at_utc=active_rec["created_at_utc"],
        )
        invalidated = self._broadcast_invalidation(snapshot.config_hash, snapshot.policy)
        return ContractPublishReceipt(
            active_snapshot=snapshot,
            old_hash=result["old_hash"],
            new_hash=result["new_hash"],
            invalidated_modules=tuple(invalidated),
        )

    def rollback_contract(
        self,
        target_version: int,
        expected_version: int,
        author: str = "roast_master",
        reason: str = "contract rollback",
    ) -> ContractPublishReceipt:
        """Roll back active contract version under optimistic lock and invalidate caches."""
        result = self.store.rollback_policy(
            target_version=target_version,
            expected_version=expected_version,
            author=author,
            reason=reason,
            invalidation_targets=list(self.INVALIDATION_TARGETS),
        )
        active_rec = result["active_record"]
        snapshot = OolongPolicySnapshot(
            version=active_rec["version"],
            schema_generation=active_rec["schema_generation"],
            config_hash=active_rec["config_hash"],
            policy=active_rec["policy"],
            author=active_rec["author"],
            reason=active_rec["reason"],
            created_at_utc=active_rec["created_at_utc"],
        )
        invalidated = self._broadcast_invalidation(snapshot.config_hash, snapshot.policy)
        return ContractPublishReceipt(
            active_snapshot=snapshot,
            old_hash=result["old_hash"],
            new_hash=result["new_hash"],
            invalidated_modules=tuple(invalidated),
        )

    def _broadcast_invalidation(self, new_config_hash: str, policy: dict[str, Any]) -> list[str]:
        notified: list[str] = []
        if self.schema_bridge is not None:
            self.schema_bridge.invalidate_cache(new_config_hash)
            notified.append("oolong_schema_bridge")
        if self.probe_mux is not None:
            bounds = ProbeBoundsConfig.from_dict(policy.get("probe_bounds") or {})
            self.probe_mux.invalidate_cache(new_config_hash, new_bounds=bounds)
            notified.append("probe_outage_mux")
        if self.audit_service is not None:
            self.audit_service.invalidate_cache(new_config_hash)
            notified.append("roast_feat_audit")
        return notified

    @staticmethod
    def _deep_merge_policy(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
        merged = dict(base)
        for key, value in updates.items():
            if key == "version":
                continue
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                sub = dict(merged[key])
                sub.update(value)
                merged[key] = sub
            else:
                merged[key] = value
        return merged

    @staticmethod
    def error_code_for_exception(exc: Exception) -> str:
        if isinstance(exc, OptimisticVersionConflictError):
            return "VERSION_CONFLICT"
        if isinstance(exc, TargetContractNotFoundError):
            return "TARGET_VERSION_NOT_FOUND"
        return "VAULT_ERROR"
