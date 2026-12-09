"""Streaming water-loss frame assembler with out-of-order reassembly and idempotent sealing.

The service owns a registry of named frame streams. Each stream accepts the same
telemetry shape as the legacy batch endpoint but split across arbitrary chunks:
baskets may arrive out of order and chunks may contain padding slots. On sealing,
the full basket set is reassembled in the exact canonical order used by
:class:`tea_roast_feats.pipeline.RoastFeaturePipeline`, so every per-basket
numeric and recommendation output is identical to a whole-batch assembly while
the hot path uses dict-only lean stages that avoid the legacy endpoint's
defensive copies, dataclass wrappers and full-payload JSON hashing.

Two lifecycle guarantees are enforced here:

* **Evidence voidance**: each framed advice record stores the concrete probe
  evidence id it relied on. Withdrawing that evidence voids only the dependent
  advice; every other basket stays ``ACTIVE`` so the furnace keeps serving the
  next fire-adjustment frame without a house-wide stop.
* **Idempotent sealing**: concurrent retries carrying the same request id are
  deduplicated under a per-stream lock. Only the first attempt runs the frame
  computation and writes one audit entry; all retries receive that single
  quality-control-recognized result.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tea_roast_feats.basket_batch_pack import PackedBasketBatch
from tea_roast_feats.charcoal_welford_stat import CharcoalWelfordStatService
from tea_roast_feats.roast_stream_guard import parse_utc_timestamp
from tea_roast_feats.teahouse_wal_store import utc_now_iso

from .contracts import (
    FRAME_STATUS_ACTIVE,
    FRAME_STATUS_VOID,
    FrameAdviceRecord,
    FrameSealResult,
    FrameStreamError,
    FrameStreamSealedError,
    StreamIngestResult,
    StreamStatus,
    StreamWithdrawalResult,
)
from .lean_bridge import lean_bridge_batch
from .lean_guard import lean_guard_assemble
from .lean_probe import lean_resolve_probe_batch

if TYPE_CHECKING:
    from tea_roast_feats.pipeline import RoastFeaturePipeline


@dataclass
class _StreamState:
    """Mutable registry entry guarded by its own re-entrant lock."""

    stream_id: str
    request_id: str
    cutoff_ts_utc: str | None
    pad_to_size: int | None
    fit_welford: bool
    lock: threading.RLock = field(default_factory=threading.RLock)
    # Canonical raw baskets keyed by basket_id; ingestion order never matters.
    baskets: dict[str, dict[str, Any]] = field(default_factory=dict)
    basket_order: list[str] = field(default_factory=list)
    cup_tastings: list[dict[str, Any]] = field(default_factory=list)
    padding_slots: list[dict[str, Any]] = field(default_factory=list)
    sealed: bool = False
    frame_id: str | None = None
    seal_result: FrameSealResult | None = None
    seal_attempts: int = 0
    advice_by_basket: dict[str, FrameAdviceRecord] = field(default_factory=dict)
    evidence_index: dict[str, list[str]] = field(default_factory=dict)
    withdrawn_reading_ids: set[str] = field(default_factory=set)
    config_hash_at_seal: str | None = None


class RoastFrameStreamService:
    """Thread-safe registry and execution engine for streaming frame assembly."""

    def __init__(self, pipeline: "RoastFeaturePipeline") -> None:
        self.pipeline = pipeline
        self._registry: dict[str, _StreamState] = {}
        self._registry_lock = threading.Lock()

    # ------------------------------------------------------------------ registry

    def open_stream(
        self,
        stream_id: str,
        request_id: str,
        cutoff_ts_utc: str | None = None,
        pad_to_size: int | None = None,
        fit_welford: bool = True,
        cup_tastings: list[dict[str, Any]] | None = None,
    ) -> StreamStatus:
        """Create (or, for a retried open, return) a stream bound to a request id."""
        with self._registry_lock:
            existing = self._registry.get(stream_id)
            if existing is not None:
                if existing.request_id != request_id:
                    raise FrameStreamError(
                        f"stream {stream_id} already bound to request {existing.request_id}"
                    )
                return self._status(existing)
            state = _StreamState(
                stream_id=stream_id,
                request_id=request_id,
                cutoff_ts_utc=cutoff_ts_utc,
                pad_to_size=pad_to_size,
                fit_welford=fit_welford,
                cup_tastings=list(cup_tastings or []),
            )
            self._registry[stream_id] = state
            return self._status(state)

    def _get_stream(self, stream_id: str) -> _StreamState:
        state = self._registry.get(stream_id)
        if state is None:
            raise FrameStreamError(f"unknown frame stream: {stream_id}")
        return state

    def ingest_chunk(self, stream_id: str, chunk: dict[str, Any]) -> StreamIngestResult:
        """Merge one out-of-order chunk; duplicate basket ids are ignored.

        Padding slots are accepted but never keyed, so any number of empty slots
        can be interleaved without affecting canonical basket reassembly.
        """
        state = self._get_stream(stream_id)
        with state.lock:
            if state.sealed:
                raise FrameStreamSealedError(f"stream {stream_id} is already sealed")
            accepted_baskets = 0
            accepted_padding = 0
            duplicate_baskets = 0
            for raw in chunk.get("baskets") or []:
                item = self._normalize_chunk_row(dict(raw))
                if item.get("is_padding"):
                    state.padding_slots.append(item)
                    accepted_padding += 1
                    continue
                basket_id = str(item.get("basket_id", "")).strip()
                if not basket_id:
                    raise FrameStreamError("non-padding chunk row requires basket_id")
                if basket_id in state.baskets:
                    duplicate_baskets += 1
                    continue
                state.baskets[basket_id] = item
                state.basket_order.append(basket_id)
                accepted_baskets += 1
            for tasting in chunk.get("cup_tastings") or []:
                state.cup_tastings.append(dict(tasting))
            return StreamIngestResult(
                stream_id=stream_id,
                accepted_baskets=accepted_baskets,
                accepted_padding=accepted_padding,
                duplicate_baskets=duplicate_baskets,
                total_baskets=len(state.baskets),
                total_padding=len(state.padding_slots),
                sealed=False,
            )

    # ------------------------------------------------------------------ sealing

    def seal_stream(self, stream_id: str, request_id: str) -> FrameSealResult:
        """Assemble the single canonical frame; concurrent retries return the cached frame.

        The first caller for ``request_id`` executes the lean streaming pipeline
        and appends exactly one audit entry. Every concurrent or later retry with
        the same request id returns that identical result without recomputation
        or a second audit write.
        """
        state = self._get_stream(stream_id)
        with state.lock:
            if state.request_id != request_id:
                raise FrameStreamError(
                    f"request {request_id} does not own stream {stream_id}"
                )
            state.seal_attempts += 1
            if state.sealed:
                assert state.seal_result is not None
                return state.seal_result
            result = self._assemble_lean(state)
            state.sealed = True
            state.frame_id = result.frame_id
            state.seal_result = result
            state.config_hash_at_seal = result.config_hash
            self._index_evidence(state, result)
            return result

    def _assemble_lean(self, state: _StreamState) -> FrameSealResult:
        """Lean streaming execution path producing whole-batch-identical outputs."""
        pipeline = self.pipeline
        cfg_hash = pipeline._sync_runtime_configs()
        effective_cutoff = state.cutoff_ts_utc or utc_now_iso()

        # Stage 1 — reassemble raw rows; the lean guard applies the same canonical
        # deterministic sort (padding last, roast time, basket id, original index).
        raw_baskets = [state.baskets[basket_id] for basket_id in state.basket_order]
        raw_baskets.extend(state.padding_slots)
        guard = lean_guard_assemble(
            raw_baskets=raw_baskets,
            raw_tastings=state.cup_tastings,
            cutoff_ts_utc=effective_cutoff,
        )

        # Stage 2 — dict-only multi-generation schema bridge.
        bridged = lean_bridge_batch(guard["events"])

        # Stage 3 — dict-only 3-tier probe resolution with frame-local histories.
        # The probe result aligns slot-for-slot with the bridged frame, which is
        # mutated in place so no second per-row dict list is retained.
        probe_results = lean_resolve_probe_batch(bridged, pipeline.probe_mux)
        tier_counts: dict[str, int] = {}
        for frame, probe in zip(bridged, probe_results):
            frame["charcoal_bed_temp_c"] = probe["resolved_temp_c"]
            frame["probe_tier"] = probe["tier"]
            frame["outage_reason"] = probe["outage_reason"]
            tier_counts[probe["tier"]] = tier_counts.get(probe["tier"], 0) + 1
        resolved_dicts = bridged

        # Stage 4 — fresh Welford accumulator (same zero-history fit as a whole
        # batch) with a dict-only transform; no per-row vector dataclasses and no
        # checkpoint deep-copy. The pipeline's shared online stats stay untouched.
        frame_welford = CharcoalWelfordStatService(
            config=pipeline.welford_stat.config,
            feature_fields=pipeline.welford_stat.feature_fields,
        )
        z_maps = frame_welford.fit_and_emit_z_maps(
            resolved_dicts,
            fit_on_batch=state.fit_welford,
        )
        for item, z_map in zip(resolved_dicts, z_maps):
            item["z_features"] = z_map

        pad_to_size = state.pad_to_size
        if pad_to_size is not None and len(resolved_dicts) < pad_to_size:
            for pad_idx in range(len(resolved_dicts), pad_to_size):
                resolved_dicts.append(
                    {"basket_id": f"AUTO-PAD-{pad_idx}", "is_padding": True}
                )

        # Stage 5 — single-pass batch-invariant scoring with the fused softmax/
        # energy kernel (identical numbers to the legacy scorer, half the exps).
        scored_items, active_count, padding_count, ood_count = (
            pipeline.batch_pack.score_items_lean(
                resolved_dicts, config_hash=cfg_hash, fused=True
            )
        )
        packed = PackedBasketBatch(
            batch_size=len(scored_items),
            active_count=active_count,
            padding_count=padding_count,
            ood_rejected_count=ood_count,
            config_hash=cfg_hash,
            items=scored_items,
        )
        packed_dict = packed.to_dict()

        # Compact separators keep the canonical digest deterministic while
        # avoiding the default whitespace expansion over a large payload.
        batch_digest = hashlib.sha256(
            json.dumps(
                packed_dict,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:16]
        batch_id = f"ROAST-{batch_digest}"
        frame_id = "FRAME-" + hashlib.sha256(
            (state.stream_id + "|" + batch_id).encode("utf-8")
        ).hexdigest()[:16]

        audit_payload = {
            "batch_id": batch_id,
            "cutoff_ts_utc": effective_cutoff,
            "active_count": packed.active_count,
            "padding_count": packed.padding_count,
            "ood_rejected_count": packed.ood_rejected_count,
            "blocked_future_tastings": guard["blocked_future_tastings"],
            "blocked_future_events": guard["blocked_future_events"],
            "probe_tier_counts": tier_counts,
            "stream_id": state.stream_id,
            "request_id": state.request_id,
            "frame_id": frame_id,
        }
        audit_entry = pipeline.audit_service.record_batch_provenance(
            batch_id=batch_id,
            config_hash=cfg_hash,
            payload=audit_payload,
        )

        advice = self._build_advice(state, packed, probe_results, resolved_dicts)

        return FrameSealResult(
            stream_id=state.stream_id,
            request_id=state.request_id,
            frame_id=frame_id,
            batch_id=batch_id,
            config_hash=cfg_hash,
            cutoff_ts_utc=effective_cutoff,
            active_count=packed.active_count,
            padding_count=packed.padding_count,
            ood_rejected_count=packed.ood_rejected_count,
            probe_tier_counts=tier_counts,
            guard_summary={
                "cutoff_ts_utc": guard["cutoff_ts_utc"],
                "blocked_future_events": guard["blocked_future_events"],
                "blocked_future_tastings": guard["blocked_future_tastings"],
                "blocked_tasting_details": list(guard["blocked_tasting_details"]),
            },
            welford_moments=frame_welford.snapshot_moments(),
            packed_batch=packed_dict,
            advice=advice,
            audit_entry={
                "seq_no": audit_entry.seq_no,
                "entry_hash": audit_entry.entry_hash,
                "prev_hash": audit_entry.prev_hash,
            },
            attempt=state.seal_attempts,
        )

    def _build_advice(
        self,
        state: _StreamState,
        packed: PackedBasketBatch,
        probe_results: list[dict[str, Any]],
        resolved_dicts: list[dict[str, Any]],
    ) -> tuple[FrameAdviceRecord, ...]:
        """Pair each active packed score with its probe evidence identity.

        Probe results, resolved frames and packed slots are produced in the same
        canonical order (padding included), so they align by slot index and no
        intermediate lookup dictionaries are needed. Readings withdrawn before
        the seal are honored here so the seal never resurrects voided advice.
        """
        records: list[FrameAdviceRecord] = []
        for score, probe, resolved in zip(packed.items, probe_results, resolved_dicts):
            if score.is_padding:
                continue
            reading_id = self._evidence_id(score.basket_id, probe, resolved)
            is_void = reading_id in state.withdrawn_reading_ids
            records.append(
                FrameAdviceRecord(
                    basket_id=score.basket_id,
                    slot_index=score.slot_index,
                    kiln_pit_id=str(resolved.get("kiln_pit_id", "pit-default")),
                    roast_ts_utc=str(resolved.get("roast_ts_utc", "")),
                    recommended_action=score.recommended_action,
                    calibrated_probs=dict(score.calibrated_probs),
                    raw_logits=score.raw_logits,
                    feature_vector=score.feature_vector,
                    helmholtz_energy=score.helmholtz_energy,
                    feature_norm_sq=score.feature_norm_sq,
                    is_ood=score.is_ood,
                    probe_tier=probe["tier"] if probe is not None else "UNKNOWN",
                    probe_reading_id=reading_id,
                    reason_codes=score.reason_codes,
                    status=FRAME_STATUS_VOID if is_void else FRAME_STATUS_ACTIVE,
                    void_reason="PROBE_READING_WITHDRAWN" if is_void else None,
                )
            )
        return tuple(records)

    @staticmethod
    def _evidence_id(basket_id: str, probe: dict[str, Any] | None, resolved: dict[str, Any]) -> str:
        """Stable evidence identifier backing one advice record.

        Live-probe advice is bound to the concrete raw reading
        (``live:<pit>:<value>``); fallback advice is bound to the fallback tier
        evidence so withdrawing the original (already faulty) reading cannot
        retroactively void advice that never used it.
        """
        if probe is None:
            return f"unknown:{basket_id}"
        tier = probe["tier"]
        if tier == "LIVE_PROBE":
            return f"live:{probe['kiln_pit_id']}:{probe['raw_temp_c']}"
        if tier == "KILN_ROLLING_MEDIAN":
            return f"median:{probe['kiln_pit_id']}:{probe['resolved_temp_c']}"
        if tier == "CULTIVAR_BASELINE":
            return f"baseline:{probe['cultivar']}:{probe['roast_stage']}"
        return f"{str(tier).lower()}:{basket_id}"

    def _index_evidence(self, state: _StreamState, result: FrameSealResult) -> None:
        index: dict[str, list[str]] = {}
        for rec in result.advice:
            index.setdefault(rec.probe_reading_id, []).append(rec.basket_id)
        state.evidence_index = index
        state.advice_by_basket = {rec.basket_id: rec for rec in result.advice}

    # ------------------------------------------------------------------ withdrawal

    def withdraw_probe_reading(
        self,
        stream_id: str,
        reading_id: str,
        reason: str = "PROBE_READING_WITHDRAWN",
    ) -> StreamWithdrawalResult:
        """Void every advice backed by the withdrawn probe evidence.

        Only advice whose ``probe_reading_id`` matches is flipped to ``VOID``;
        unrelated baskets remain ``ACTIVE`` and the furnace can keep acting on
        them. Withdrawal on an unsealed stream is recorded so a later seal never
        resurrects the withdrawn evidence as active advice.
        """
        state = self._get_stream(stream_id)
        with state.lock:
            state.withdrawn_reading_ids.add(reading_id)
            affected = list(state.evidence_index.get(reading_id, ()))
            voided: list[str] = []
            for basket_id in affected:
                rec = state.advice_by_basket.get(basket_id)
                if rec is not None and rec.status == FRAME_STATUS_ACTIVE:
                    state.advice_by_basket[basket_id] = FrameAdviceRecord(
                        basket_id=rec.basket_id,
                        slot_index=rec.slot_index,
                        kiln_pit_id=rec.kiln_pit_id,
                        roast_ts_utc=rec.roast_ts_utc,
                        recommended_action=rec.recommended_action,
                        calibrated_probs=rec.calibrated_probs,
                        raw_logits=rec.raw_logits,
                        feature_vector=rec.feature_vector,
                        helmholtz_energy=rec.helmholtz_energy,
                        feature_norm_sq=rec.feature_norm_sq,
                        is_ood=rec.is_ood,
                        probe_tier=rec.probe_tier,
                        probe_reading_id=rec.probe_reading_id,
                        reason_codes=rec.reason_codes,
                        status=FRAME_STATUS_VOID,
                        void_reason=reason,
                    )
                    voided.append(basket_id)
            if state.seal_result is not None:
                state.seal_result = self._rebuild_seal_with_status(state)
            active_ids = [
                basket_id
                for basket_id, rec in state.advice_by_basket.items()
                if rec.status == FRAME_STATUS_ACTIVE
            ]
            return StreamWithdrawalResult(
                stream_id=stream_id,
                withdrawn_reading_id=reading_id,
                voided_basket_ids=tuple(voided),
                untouched_active_basket_ids=tuple(active_ids),
                active_advice_count=len(active_ids),
                void_advice_count=len(state.advice_by_basket) - len(active_ids),
            )

    def _rebuild_seal_with_status(self, state: _StreamState) -> FrameSealResult:
        """Return a new immutable seal result reflecting current advice status."""
        previous = state.seal_result
        assert previous is not None
        return FrameSealResult(
            stream_id=previous.stream_id,
            request_id=previous.request_id,
            frame_id=previous.frame_id,
            batch_id=previous.batch_id,
            config_hash=previous.config_hash,
            cutoff_ts_utc=previous.cutoff_ts_utc,
            active_count=previous.active_count,
            padding_count=previous.padding_count,
            ood_rejected_count=previous.ood_rejected_count,
            probe_tier_counts=previous.probe_tier_counts,
            guard_summary=previous.guard_summary,
            welford_moments=previous.welford_moments,
            packed_batch=previous.packed_batch,
            advice=tuple(state.advice_by_basket.values()),
            audit_entry=previous.audit_entry,
            attempt=previous.attempt,
        )

    # ------------------------------------------------------------------ queries

    def get_frame(self, stream_id: str, request_id: str | None = None) -> FrameSealResult:
        """Return the single recognized frame, optionally enforcing request ownership."""
        state = self._get_stream(stream_id)
        with state.lock:
            if request_id is not None and state.request_id != request_id:
                raise FrameStreamError(
                    f"request {request_id} does not own stream {stream_id}"
                )
            if not state.sealed or state.seal_result is None:
                raise FrameStreamError(f"stream {stream_id} has not been sealed yet")
            return state.seal_result

    def get_advice(self, stream_id: str) -> tuple[FrameAdviceRecord, ...]:
        """Return current advice records with ACTIVE/VOID lifecycle status."""
        state = self._get_stream(stream_id)
        with state.lock:
            return tuple(state.advice_by_basket.values())

    def get_status(self, stream_id: str) -> StreamStatus:
        state = self._get_stream(stream_id)
        with state.lock:
            return self._status(state)

    def list_streams(self) -> list[StreamStatus]:
        with self._registry_lock:
            return [self._status(state) for state in self._registry.values()]

    def _status(self, state: _StreamState) -> StreamStatus:
        active = sum(
            1 for rec in state.advice_by_basket.values() if rec.status == FRAME_STATUS_ACTIVE
        )
        void = sum(
            1 for rec in state.advice_by_basket.values() if rec.status == FRAME_STATUS_VOID
        )
        return StreamStatus(
            stream_id=state.stream_id,
            request_id=state.request_id,
            sealed=state.sealed,
            frame_id=state.frame_id,
            total_baskets=len(state.baskets),
            total_padding=len(state.padding_slots),
            active_advice_count=active,
            void_advice_count=void,
            withdrawn_reading_ids=tuple(sorted(state.withdrawn_reading_ids)),
            config_hash=state.config_hash_at_seal,
        )

    def drop_stream(self, stream_id: str) -> None:
        with self._registry_lock:
            self._registry.pop(stream_id, None)

    @staticmethod
    def _normalize_chunk_row(item: dict[str, Any]) -> dict[str, Any]:
        """Fill a bare padding slot with safe neutral telemetry.

        Active baskets pass through untouched. Padding slots travel through the
        same guard/bridge stages as in the legacy pipeline, so they need the full
        v3 field set; the packer masks them with ``attention_mask=0`` and never
        lets these neutral values influence any active basket.
        """
        if not item.get("is_padding"):
            return item
        item.setdefault("schema_version", "v3")
        item.setdefault("kiln_pit_id", "pit-padding")
        item.setdefault("cultivar", "rougui")
        item.setdefault("roast_stage", "wenhuo")
        item.setdefault("roast_ts_utc", "1970-01-01T00:00:00Z")
        item.setdefault("charcoal_bed_temp_c", 100.0)
        item.setdefault("leaf_moisture_pct", 8.0)
        item.setdefault("moisture_loss_rate_pct_per_hr", 1.0)
        item.setdefault("flue_humidity_pct", 40.0)
        item.setdefault("ash_blanket_cm", 4.0)
        item.setdefault("roast_duration_min", 30.0)
        return item

    # Re-exported for callers that need canonical timestamp semantics in tests.
    @staticmethod
    def canonical_sort_key(raw_basket: dict[str, Any]) -> tuple[Any, ...]:
        return (
            bool(raw_basket.get("is_padding", False)),
            parse_utc_timestamp(raw_basket.get("roast_ts_utc", "")),
            str(raw_basket.get("basket_id", "")),
        )
