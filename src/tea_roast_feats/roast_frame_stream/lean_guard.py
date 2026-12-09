"""Lean dict-based point-in-time guard used by the streaming frame hot path.

This mirrors :meth:`RoastStreamGuardService.assemble_point_in_time` exactly but
operates on plain dictionaries and parses each timestamp once. It exists to keep
the legacy dataclass path byte-for-byte unchanged while giving the streaming
seal path a low-allocation implementation with identical canonical ordering and
future-label isolation semantics.
"""

from __future__ import annotations

from typing import Any

from tea_roast_feats.roast_stream_guard.contracts import parse_utc_timestamp

_FORBIDDEN_LABEL_FIELDS = frozenset(
    {
        "future_scorched_label",
        "post_roast_tasting_score",
        "scorched_note_label",
        "final_cup_grade",
    }
)


def _clamp_scorched_score(score: float) -> float:
    if score != score:
        return 0.0
    return max(0.0, min(1.0, float(score)))


def _aggregate_causal_scores(scores: list[float]) -> float:
    if not scores:
        return 0.0
    weighted_sum = 0.0
    weight_total = 0.0
    for idx, value in enumerate(scores, start=1):
        weight = float(idx)
        weighted_sum += weight * value
        weight_total += weight
    return round(weighted_sum / weight_total, 8)


def lean_guard_assemble(
    raw_baskets: list[dict[str, Any]],
    raw_tastings: list[dict[str, Any]],
    cutoff_ts_utc: str,
) -> dict[str, Any]:
    """Return ``{"events": [...], "blocked_future_events", "blocked_future_tastings", "blocked_tasting_details"}``.

    Output ordering and per-basket payloads are identical to the legacy
    dataclass-based guard; only the intermediate object allocations are removed.
    """
    cutoff_dt = parse_utc_timestamp(cutoff_ts_utc)

    # Tastings grouped per basket, sorted deterministically.
    tastings_by_basket: dict[str, list[tuple[Any, dict[str, Any]]]] = {}
    for label in raw_tastings:
        ts_dt = parse_utc_timestamp(str(label.get("tasting_ts_utc", "")))
        tastings_by_basket.setdefault(str(label.get("basket_id", "")), []).append((ts_dt, label))
    for entries in tastings_by_basket.values():
        entries.sort(key=lambda pair: (pair[0], pair[1].get("reviewer", ""), pair[1].get("aroma_grade", "")))

    # Parse each telemetry timestamp once, then apply the legacy canonical sort:
    # padding last, then roast time, basket id, original index.
    indexed: list[tuple[Any, int, dict[str, Any]]] = []
    for original_idx, raw in enumerate(raw_baskets):
        roast_dt = parse_utc_timestamp(str(raw.get("roast_ts_utc", "")))
        indexed.append((roast_dt, original_idx, raw))
    indexed.sort(
        key=lambda triple: (
            bool(triple[2].get("is_padding", False)),
            triple[0],
            str(triple[2].get("basket_id", "")),
            triple[1],
        )
    )

    events: list[dict[str, Any]] = []
    blocked_future_events = 0
    blocked_future_tastings = 0
    blocked_details: list[dict[str, Any]] = []

    for roast_dt, _, ev in indexed:
        basket_id = str(ev.get("basket_id", ""))
        is_padding = bool(ev.get("is_padding", False))
        if roast_dt > cutoff_dt and not is_padding:
            blocked_future_events += 1
            blocked_details.append(
                {
                    "kind": "TELEMETRY_AFTER_CUTOFF",
                    "basket_id": basket_id,
                    "ts_utc": str(ev.get("roast_ts_utc", "")),
                    "cutoff_ts_utc": cutoff_ts_utc,
                }
            )
            continue

        causal_horizon = min(roast_dt, cutoff_dt)
        causal_horizon_iso = causal_horizon.strftime("%Y-%m-%dT%H:%M:%SZ")
        allowed_scores: list[float] = []
        blocked_for_basket = 0
        for taste_dt, label in tastings_by_basket.get(basket_id, []):
            if taste_dt < causal_horizon:
                allowed_scores.append(_clamp_scorched_score(float(label.get("scorched_note_score", 0.0))))
            else:
                blocked_for_basket += 1
                blocked_future_tastings += 1
                blocked_details.append(
                    {
                        "kind": "FUTURE_TASTING_BLOCKED",
                        "basket_id": basket_id,
                        "tasting_ts_utc": str(label.get("tasting_ts_utc", "")),
                        "causal_horizon_utc": causal_horizon_iso,
                        "reviewer": str(label.get("reviewer", "panel_default")),
                    }
                )

        # In-place sanitization: the streaming seal owns these rows for the
        # duration of the frame, so mutating them avoids a full payload copy.
        for forbidden in _FORBIDDEN_LABEL_FIELDS:
            ev.pop(forbidden, None)
        hist_score = _aggregate_causal_scores(allowed_scores)
        ev["historical_scorched_score"] = hist_score
        ev["historical_tasting_count"] = len(allowed_scores)
        events.append(ev)

    return {
        "cutoff_ts_utc": cutoff_ts_utc,
        "events": events,
        "blocked_future_events": blocked_future_events,
        "blocked_future_tastings": blocked_future_tastings,
        "blocked_tasting_details": blocked_details,
    }
