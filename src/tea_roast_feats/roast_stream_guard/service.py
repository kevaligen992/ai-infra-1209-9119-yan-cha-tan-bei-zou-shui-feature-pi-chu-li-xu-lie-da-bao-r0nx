"""Point-in-time feature assembly service blocking future cup-tasting scorched labels."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from .contracts import (
    CupTastingLabel,
    GuardedBasketEvent,
    PointInTimeGuardReport,
    RoastTelemetryEvent,
    TastingLeakageError,
    parse_utc_timestamp,
)


class RoastStreamGuardService:
    """Enforces strict temporal causality between roast telemetry and cup-tasting labels.

    For each basket telemetry frame observed at `roast_ts_utc`, only cup-tasting
    labels whose `tasting_ts_utc` is strictly earlier than or equal to the frame's
    causal horizon `min(roast_ts_utc, cutoff_ts_utc)` are visible. Any tasting label
    assigned after the roast sample or after `cutoff_ts_utc` is isolated and never
    allowed to alter historical feature vectors.
    """

    def __init__(self, strict_reject_future: bool = False) -> None:
        self.strict_reject_future = strict_reject_future

    def assemble_point_in_time(
        self,
        raw_baskets: list[dict[str, Any]] | list[RoastTelemetryEvent],
        raw_tastings: list[dict[str, Any]] | list[CupTastingLabel],
        cutoff_ts_utc: str,
    ) -> PointInTimeGuardReport:
        cutoff_dt = parse_utc_timestamp(cutoff_ts_utc)
        events = [
            item if isinstance(item, RoastTelemetryEvent) else RoastTelemetryEvent.from_dict(item)
            for item in raw_baskets
        ]
        tastings = [
            item if isinstance(item, CupTastingLabel) else CupTastingLabel.from_dict(item)
            for item in raw_tastings
        ]

        tastings_by_basket: dict[str, list[tuple[datetime, CupTastingLabel]]] = {}
        for label in tastings:
            ts_dt = parse_utc_timestamp(label.tasting_ts_utc)
            tastings_by_basket.setdefault(label.basket_id, []).append((ts_dt, label))
        for basket_items in tastings_by_basket.values():
            basket_items.sort(key=lambda pair: (pair[0], pair[1].reviewer, pair[1].aroma_grade))

        # Sort telemetry deterministically while preserving padding order
        indexed_events = list(enumerate(events))
        indexed_events.sort(
            key=lambda pair: (
                pair[1].is_padding,
                parse_utc_timestamp(pair[1].roast_ts_utc),
                pair[1].basket_id,
                pair[0],
            )
        )

        guarded_events: list[GuardedBasketEvent] = []
        blocked_future_events = 0
        blocked_future_tastings = 0
        blocked_details: list[dict[str, Any]] = []

        for _, ev in indexed_events:
            roast_dt = parse_utc_timestamp(ev.roast_ts_utc)
            if roast_dt > cutoff_dt and not ev.is_padding:
                blocked_future_events += 1
                if self.strict_reject_future:
                    raise TastingLeakageError(
                        f"Telemetry for {ev.basket_id} at {ev.roast_ts_utc} exceeds cutoff {cutoff_ts_utc}"
                    )
                blocked_details.append(
                    {
                        "kind": "TELEMETRY_AFTER_CUTOFF",
                        "basket_id": ev.basket_id,
                        "ts_utc": ev.roast_ts_utc,
                        "cutoff_ts_utc": cutoff_ts_utc,
                    }
                )
                continue

            causal_horizon = min(roast_dt, cutoff_dt)
            causal_horizon_iso = causal_horizon.strftime("%Y-%m-%dT%H:%M:%SZ")
            candidate_tastings = tastings_by_basket.get(ev.basket_id, [])

            allowed_scores: list[float] = []
            blocked_for_basket = 0
            for taste_dt, label in candidate_tastings:
                # Strictly block any cup-tasting label created at or after the roast observation
                # (only prior-round cuppings before the current roast instant are causal history).
                if taste_dt < causal_horizon:
                    allowed_scores.append(self._clamp_scorched_score(label.scorched_note_score))
                else:
                    blocked_for_basket += 1
                    blocked_future_tastings += 1
                    blocked_details.append(
                        {
                            "kind": "FUTURE_TASTING_BLOCKED",
                            "basket_id": ev.basket_id,
                            "tasting_ts_utc": label.tasting_ts_utc,
                            "causal_horizon_utc": causal_horizon_iso,
                            "reviewer": label.reviewer,
                        }
                    )
                    if self.strict_reject_future:
                        raise TastingLeakageError(
                            f"Cup tasting for {ev.basket_id} at {label.tasting_ts_utc} "
                            f"is not strictly before causal horizon {causal_horizon_iso}"
                        )

            reason_codes: list[str] = []
            if blocked_for_basket > 0:
                reason_codes.append("FUTURE_TASTING_BLOCKED")
            if ev.is_padding:
                reason_codes.append("PADDING_SLOT")

            hist_score = self._aggregate_causal_scores(allowed_scores)
            sanitized_payload = self._strip_untrusted_label_fields(ev.raw_payload)
            sanitized_payload["historical_scorched_score"] = hist_score
            sanitized_payload["historical_tasting_count"] = len(allowed_scores)

            guarded_events.append(
                GuardedBasketEvent(
                    basket_id=ev.basket_id,
                    kiln_pit_id=ev.kiln_pit_id,
                    roast_ts_utc=ev.roast_ts_utc,
                    effective_cutoff_utc=causal_horizon_iso,
                    raw_payload=sanitized_payload,
                    historical_scorched_score=hist_score,
                    historical_tasting_count=len(allowed_scores),
                    blocked_future_tasting_count=blocked_for_basket,
                    reason_codes=tuple(reason_codes),
                    is_padding=ev.is_padding,
                )
            )

        return PointInTimeGuardReport(
            cutoff_ts_utc=cutoff_ts_utc,
            events=tuple(guarded_events),
            blocked_future_events=blocked_future_events,
            blocked_future_tastings=blocked_future_tastings,
            blocked_tasting_details=tuple(blocked_details),
        )

    def verify_temporal_invariance(
        self,
        raw_baskets: list[dict[str, Any]],
        baseline_tastings: list[dict[str, Any]],
        perturbed_future_tastings: list[dict[str, Any]],
        cutoff_ts_utc: str,
    ) -> dict[str, Any]:
        """Verify that changing future tasting labels produces identical causal summaries."""
        base_report = self.assemble_point_in_time(raw_baskets, baseline_tastings, cutoff_ts_utc)
        pert_report = self.assemble_point_in_time(raw_baskets, perturbed_future_tastings, cutoff_ts_utc)

        if len(base_report.events) != len(pert_report.events):
            return {"invariant": False, "reason": "event count diverged"}

        diffs: list[str] = []
        for left, right in zip(base_report.events, pert_report.events):
            if left.basket_id != right.basket_id:
                diffs.append(f"basket mismatch {left.basket_id}!={right.basket_id}")
            elif abs(left.historical_scorched_score - right.historical_scorched_score) > 1e-12:
                diffs.append(
                    f"{left.basket_id} score drifted: "
                    f"{left.historical_scorched_score} vs {right.historical_scorched_score}"
                )
            elif left.historical_tasting_count != right.historical_tasting_count:
                diffs.append(
                    f"{left.basket_id} count drifted: "
                    f"{left.historical_tasting_count} vs {right.historical_tasting_count}"
                )

        return {
            "invariant": len(diffs) == 0,
            "checked_events": len(base_report.events),
            "diffs": diffs,
        }

    @staticmethod
    def _clamp_scorched_score(score: float) -> float:
        if score != score:
            return 0.0
        return max(0.0, min(1.0, float(score)))

    @staticmethod
    def _aggregate_causal_scores(scores: list[float]) -> float:
        if not scores:
            return 0.0
        # Recency-weighted causal average where earlier rounds contribute smaller weights
        weighted_sum = 0.0
        weight_total = 0.0
        for idx, value in enumerate(scores, start=1):
            weight = float(idx)
            weighted_sum += weight * value
            weight_total += weight
        return round(weighted_sum / weight_total, 8)

    @staticmethod
    def _strip_untrusted_label_fields(payload: dict[str, Any]) -> dict[str, Any]:
        """Remove any raw inline future target keys before schema bridging."""
        forbidden = {
            "future_scorched_label",
            "post_roast_tasting_score",
            "scorched_note_label",
            "final_cup_grade",
        }
        return {k: v for k, v in payload.items() if k not in forbidden}
