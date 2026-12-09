"""Lean dict-only 3-tier probe resolver for the streaming frame hot path.

Reuses the exact fault diagnosis, rolling-median and cultivar-baseline rules of
:class:`ProbeOutageMuxService` (including its current bounds config and seeded
kiln histories) but returns slim dictionaries and keeps frame-local rolling
histories so concurrent streams and retries never leak live readings into each
other. Only the keys consumed by the frame assembler (tier, resolved/raw
temperature, outage reason and identity fields) are materialized.
"""

from __future__ import annotations

from collections import deque
from statistics import median
from typing import Any


def lean_resolve_probe_batch(
    frames: list[dict[str, Any]],
    probe_mux: Any,
) -> list[dict[str, Any]]:
    """Resolve charcoal-bed temperature for canonical v3 frame dicts."""
    bounds = probe_mux.bounds
    # Frame-local copy of the seeded/accumulated kiln histories: this frame's
    # live readings never mutate the pipeline-level mux state.
    histories: dict[str, deque] = {
        pit_id: deque(window, maxlen=window.maxlen)
        for pit_id, window in probe_mux._kiln_histories.items()
    }
    window_size = bounds.rolling_window_size
    min_samples = bounds.rolling_min_samples
    diagnose = probe_mux._diagnose_probe_fault
    coerce_raw = probe_mux._coerce_raw
    lookup_baseline = probe_mux._lookup_cultivar_baseline
    results: list[dict[str, Any]] = []

    for frame in frames:
        basket_id = frame["basket_id"]
        kiln_pit_id = frame["kiln_pit_id"]
        cultivar = frame["cultivar"]
        roast_stage = frame["roast_stage"]

        if frame.get("is_padding", False):
            results.append(
                {
                    "basket_id": basket_id,
                    "kiln_pit_id": kiln_pit_id,
                    "cultivar": cultivar,
                    "roast_stage": roast_stage,
                    "resolved_temp_c": 0.0,
                    "raw_temp_c": None,
                    "tier": "PADDING_SKIPPED",
                    "outage_reason": "PADDING_SLOT",
                }
            )
            continue

        raw_temp = frame.get("charcoal_bed_temp_c")
        age = frame.get("probe_age_sec")
        age_int = int(age) if age is not None else None
        fault = diagnose(raw_temp, bounds, age_int)

        if fault == "OK":
            live_val = float(raw_temp)
            histories.setdefault(kiln_pit_id, deque(maxlen=window_size)).append(live_val)
            results.append(
                {
                    "basket_id": basket_id,
                    "kiln_pit_id": kiln_pit_id,
                    "cultivar": cultivar,
                    "roast_stage": roast_stage,
                    "resolved_temp_c": round(live_val, 4),
                    "raw_temp_c": live_val,
                    "tier": "LIVE_PROBE",
                    "outage_reason": "NONE",
                }
            )
            continue

        pit_hist = list(histories.get(kiln_pit_id, ()))
        if len(pit_hist) >= min_samples:
            results.append(
                {
                    "basket_id": basket_id,
                    "kiln_pit_id": kiln_pit_id,
                    "cultivar": cultivar,
                    "roast_stage": roast_stage,
                    "resolved_temp_c": round(float(median(pit_hist)), 4),
                    "raw_temp_c": coerce_raw(raw_temp),
                    "tier": "KILN_ROLLING_MEDIAN",
                    "outage_reason": fault,
                }
            )
            continue

        base_val, _ = lookup_baseline(cultivar, roast_stage)
        results.append(
            {
                "basket_id": basket_id,
                "kiln_pit_id": kiln_pit_id,
                "cultivar": cultivar,
                "roast_stage": roast_stage,
                "resolved_temp_c": round(base_val, 4),
                "raw_temp_c": coerce_raw(raw_temp),
                "tier": "CULTIVAR_BASELINE",
                "outage_reason": fault,
            }
        )

    return results
