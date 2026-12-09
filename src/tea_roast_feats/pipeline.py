"""End-to-end orchestration pipeline connecting all eight charcoal-roast feature modules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from tea_roast_feats.basket_batch_pack import BasketBatchPackService, PackOodConfig
from tea_roast_feats.charcoal_drift_eval import CharcoalDriftEvalService, DriftEvalConfig
from tea_roast_feats.charcoal_welford_stat import CharcoalWelfordStatService, WelfordConfig
from tea_roast_feats.oolong_schema_bridge import OolongSchemaBridgeService
from tea_roast_feats.probe_outage_mux import ProbeBoundsConfig, ProbeOutageMuxService
from tea_roast_feats.roast_feat_audit import RoastFeatAuditService
from tea_roast_feats.roast_frame_stream import RoastFrameStreamService
from tea_roast_feats.roast_stream_guard import RoastStreamGuardService
from tea_roast_feats.teahouse_feat_vault import TeahouseFeatVaultService
from tea_roast_feats.teahouse_wal_store import TeahouseWalStore, utc_now_iso


class RoastFeaturePipeline:
    """Coordinates temporal guard, schema bridge, probe mux, Welford stat, packing, vault, audit, and eval."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        self.store = TeahouseWalStore(db_path=db_path)
        seed_cfg = self._load_seed_config(seed_path)

        self.stream_guard = RoastStreamGuardService()
        self.schema_bridge = OolongSchemaBridgeService()
        self.welford_stat = CharcoalWelfordStatService()
        self.probe_mux = ProbeOutageMuxService(
            cultivar_baselines=seed_cfg.get("cultivar_baselines"),
            default_baseline=seed_cfg.get("default_baseline"),
            kiln_history_seed=seed_cfg.get("kiln_history_seed"),
        )
        self.batch_pack = BasketBatchPackService()
        self.audit_service = RoastFeatAuditService(store=self.store)
        self.drift_eval = CharcoalDriftEvalService()
        self.frame_stream = RoastFrameStreamService(pipeline=self)
        self.vault = TeahouseFeatVaultService(
            store=self.store,
            schema_bridge=self.schema_bridge,
            probe_mux=self.probe_mux,
            audit_service=self.audit_service,
            seed_policy_path=policy_path,
        )
        self._sync_runtime_configs()

    @staticmethod
    def _load_seed_config(seed_path: str | Path | None) -> dict[str, Any]:
        if seed_path is not None and Path(seed_path).is_file():
            return json.loads(Path(seed_path).read_text(encoding="utf-8"))
        default_path = Path(__file__).resolve().parents[2] / "configs" / "charcoal_kiln_seed.json"
        if default_path.is_file():
            return json.loads(default_path.read_text(encoding="utf-8"))
        return {}

    def _sync_runtime_configs(self) -> str:
        snapshot = self.vault.get_active_snapshot()
        policy = snapshot.policy
        cfg_hash = snapshot.config_hash

        welford_cfg = WelfordConfig.from_dict(policy.get("welford_config") or {})
        if welford_cfg != self.welford_stat.config:
            self.welford_stat.reset(welford_cfg)

        ood_cfg = PackOodConfig.from_dict(policy.get("pack_ood_config") or {})
        self.batch_pack.update_config(ood_cfg, cfg_hash)

        bounds_cfg = ProbeBoundsConfig.from_dict(policy.get("probe_bounds") or {})
        if self.probe_mux.active_config_hash != cfg_hash:
            self.probe_mux.invalidate_cache(cfg_hash, new_bounds=bounds_cfg)

        drift_cfg = DriftEvalConfig.from_dict(policy.get("drift_eval_config") or {})
        self.drift_eval.update_config(drift_cfg)
        return cfg_hash

    def status_summary(self) -> dict[str, Any]:
        active = self.vault.get_active_snapshot()
        return {
            "status": "ok",
            "service": "tea-roast-feats",
            "active_version": active.version,
            "schema_generation": active.schema_generation,
            "config_hash": active.config_hash,
            "degraded_to_memory": self.store.degraded_to_memory,
            "fallback_reason": self.store.fallback_reason,
        }

    def assemble_batch(
        self,
        payload: dict[str, Any],
        cutoff_ts_utc: str | None = None,
        pad_to_size: int | None = None,
        fit_welford: bool = True,
    ) -> dict[str, Any]:
        cfg_hash = self._sync_runtime_configs()
        effective_cutoff = cutoff_ts_utc or str(payload.get("cutoff_ts_utc") or utc_now_iso())
        baskets = list(payload.get("baskets") or [])
        tastings = list(payload.get("cup_tastings") or [])

        guard_report = self.stream_guard.assemble_point_in_time(
            raw_baskets=baskets,
            raw_tastings=tastings,
            cutoff_ts_utc=effective_cutoff,
        )

        bridged_frames = self.schema_bridge.bridge_batch(
            [ev.raw_payload for ev in guard_report.events],
            config_hash=cfg_hash,
        )

        probe_results = self.probe_mux.resolve_batch(
            [frame.to_dict() for frame in bridged_frames],
            config_hash=cfg_hash,
            record_live_to_history=True,
        )

        resolved_dicts: list[dict[str, Any]] = []
        tier_counts: dict[str, int] = {}
        for frame, probe in zip(bridged_frames, probe_results):
            item = frame.to_dict()
            item["charcoal_bed_temp_c"] = probe.resolved_temp_c
            item["probe_tier"] = probe.tier
            item["outage_reason"] = probe.outage_reason
            resolved_dicts.append(item)
            tier_counts[probe.tier] = tier_counts.get(probe.tier, 0) + 1

        standardized = self.welford_stat.fit_and_transform_batch(
            resolved_dicts,
            fit_on_batch=fit_welford,
        )

        pack_inputs: list[dict[str, Any]] = []
        for item, std_vec in zip(resolved_dicts, standardized):
            combined = dict(item)
            combined["z_features"] = std_vec.z_features
            pack_inputs.append(combined)

        packed = self.batch_pack.pack_and_score_batch(
            pack_inputs,
            pad_to_size=pad_to_size,
            config_hash=cfg_hash,
        )

        batch_digest = hashlib.sha256(
            json.dumps(packed.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        batch_id = f"ROAST-{batch_digest}"

        audit_payload = {
            "batch_id": batch_id,
            "cutoff_ts_utc": effective_cutoff,
            "active_count": packed.active_count,
            "padding_count": packed.padding_count,
            "ood_rejected_count": packed.ood_rejected_count,
            "blocked_future_tastings": guard_report.blocked_future_tastings,
            "blocked_future_events": guard_report.blocked_future_events,
            "probe_tier_counts": tier_counts,
        }
        audit_entry = self.audit_service.record_batch_provenance(
            batch_id=batch_id,
            config_hash=cfg_hash,
            payload=audit_payload,
        )

        return {
            "batch_id": batch_id,
            "config_hash": cfg_hash,
            "degraded_to_memory": self.store.degraded_to_memory,
            "guard_summary": {
                "cutoff_ts_utc": guard_report.cutoff_ts_utc,
                "blocked_future_events": guard_report.blocked_future_events,
                "blocked_future_tastings": guard_report.blocked_future_tastings,
                "blocked_tasting_details": list(guard_report.blocked_tasting_details),
            },
            "probe_resolutions": [p.to_dict() for p in probe_results],
            "welford_moments": self.welford_stat.snapshot_moments(),
            "packed_batch": packed.to_dict(),
            "audit_entry": {
                "seq_no": audit_entry.seq_no,
                "entry_hash": audit_entry.entry_hash,
                "prev_hash": audit_entry.prev_hash,
            },
        }

    def open_frame_stream(
        self,
        stream_id: str,
        request_id: str,
        cutoff_ts_utc: str | None = None,
        pad_to_size: int | None = None,
        fit_welford: bool = True,
        cup_tastings: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return self.frame_stream.open_stream(
            stream_id=stream_id,
            request_id=request_id,
            cutoff_ts_utc=cutoff_ts_utc,
            pad_to_size=pad_to_size,
            fit_welford=fit_welford,
            cup_tastings=cup_tastings,
        ).to_dict()

    def ingest_frame_chunk(self, stream_id: str, chunk: dict[str, Any]) -> dict[str, Any]:
        return self.frame_stream.ingest_chunk(stream_id, chunk).to_dict()

    def seal_frame_stream(self, stream_id: str, request_id: str) -> dict[str, Any]:
        return self.frame_stream.seal_stream(stream_id, request_id).to_dict()

    def withdraw_frame_probe(
        self,
        stream_id: str,
        reading_id: str,
        reason: str = "PROBE_READING_WITHDRAWN",
    ) -> dict[str, Any]:
        return self.frame_stream.withdraw_probe_reading(stream_id, reading_id, reason).to_dict()

    def get_frame_status(self, stream_id: str) -> dict[str, Any]:
        return self.frame_stream.get_status(stream_id).to_dict()

    def get_frame_advice(self, stream_id: str) -> list[dict[str, Any]]:
        return [rec.to_dict() for rec in self.frame_stream.get_advice(stream_id)]

    def publish_policy(
        self,
        policy_updates: dict[str, Any],
        expected_version: int,
        author: str = "roast_master",
        reason: str = "contract upgrade",
    ) -> dict[str, Any]:
        receipt = self.vault.publish_contract(
            policy_updates=policy_updates,
            expected_version=expected_version,
            author=author,
            reason=reason,
        )
        self._sync_runtime_configs()
        return receipt.to_dict()

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        author: str = "roast_master",
        reason: str = "contract rollback",
    ) -> dict[str, Any]:
        receipt = self.vault.rollback_contract(
            target_version=target_version,
            expected_version=expected_version,
            author=author,
            reason=reason,
        )
        self._sync_runtime_configs()
        return receipt.to_dict()

    def verify_audit(self) -> dict[str, Any]:
        return self.audit_service.verify_chain().to_dict()

    def export_audit(self, output_path: str | Path) -> dict[str, Any]:
        self._sync_runtime_configs()
        return self.audit_service.export_snapshot_atomic(output_path)

    def evaluate_drift(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._sync_runtime_configs()
        return self.drift_eval.evaluate_drift(payload).to_dict()

    def close(self) -> None:
        self.store.close()
