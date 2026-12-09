"""Contracts for SQLite WAL roast feature policy versioning and invalidation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RoastPolicyContract:
    """Validated policy configuration governing schema bridge, probe bounds, and OOD gates."""

    schema_generation: str
    probe_bounds: dict[str, Any]
    welford_config: dict[str, Any]
    pack_ood_config: dict[str, Any]
    drift_eval_config: dict[str, Any]
    description: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RoastPolicyContract":
        gen = str(data.get("schema_generation", "v3")).strip().lower()
        if gen not in {"v1", "v2", "v3"}:
            raise ValueError(f"Unsupported schema_generation in policy: {gen}")
        probe_bounds = dict(data.get("probe_bounds") or {})
        temp_min = float(probe_bounds.get("temp_min_c", 20.0))
        temp_max = float(probe_bounds.get("temp_max_c", 450.0))
        if temp_min >= temp_max:
            raise ValueError("probe_bounds temp_min_c must be less than temp_max_c")
        return cls(
            schema_generation=gen,
            probe_bounds=probe_bounds,
            welford_config=dict(data.get("welford_config") or {}),
            pack_ood_config=dict(data.get("pack_ood_config") or {}),
            drift_eval_config=dict(data.get("drift_eval_config") or {}),
            description=str(data.get("description", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_generation": self.schema_generation,
            "description": self.description,
            "probe_bounds": dict(self.probe_bounds),
            "welford_config": dict(self.welford_config),
            "pack_ood_config": dict(self.pack_ood_config),
            "drift_eval_config": dict(self.drift_eval_config),
        }


@dataclass(frozen=True)
class OolongPolicySnapshot:
    """Stored policy version snapshot retrieved from SQLite WAL store."""

    version: int
    schema_generation: str
    config_hash: str
    policy: dict[str, Any]
    author: str
    reason: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "schema_generation": self.schema_generation,
            "config_hash": self.config_hash,
            "policy": dict(self.policy),
            "author": self.author,
            "reason": self.reason,
            "created_at_utc": self.created_at_utc,
        }


@dataclass(frozen=True)
class ContractPublishReceipt:
    """Receipt returned on successful optimistic-lock publish or rollback."""

    active_snapshot: OolongPolicySnapshot
    old_hash: str
    new_hash: str
    invalidated_modules: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_snapshot": self.active_snapshot.to_dict(),
            "old_hash": self.old_hash,
            "new_hash": self.new_hash,
            "invalidated_modules": list(self.invalidated_modules),
        }
