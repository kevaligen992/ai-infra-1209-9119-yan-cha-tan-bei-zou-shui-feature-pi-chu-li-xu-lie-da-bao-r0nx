"""Lean dict-only v1/v2/v3 -> canonical v3 bridge for the streaming hot path.

Mirrors :class:`OolongSchemaBridgeService` translation formulas and derived
feature DAG without allocating :class:`BridgedRoastFrame` dataclasses or
re-serializing each frame through ``to_dict``. Output dicts carry exactly the
keys the downstream probe/Welford/pack stages consume.
"""

from __future__ import annotations

import math
from typing import Any


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _infer_generation(raw: dict[str, Any]) -> str:
    if "bed_temp_c" in raw or "moisture_ratio" in raw or "ash_depth_mm" in raw:
        return "v1"
    if "kiln_temp_c" in raw or "leaf_water_pct" in raw or "ash_cover_cm" in raw:
        return "v2"
    return "v3"


def _v1_to_v2(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    if "kiln_temp_c" not in out:
        out["kiln_temp_c"] = _safe_float(raw.get("bed_temp_c"))
    if "leaf_water_pct" not in out:
        ratio = _safe_float(raw.get("moisture_ratio"))
        if ratio is not None:
            out["leaf_water_pct"] = round(ratio * 100.0, 6)
        else:
            out["leaf_water_pct"] = _safe_float(raw.get("leaf_moisture_pct")) or 6.0
    if "ash_cover_cm" not in out:
        ash_mm = _safe_float(raw.get("ash_depth_mm"))
        out["ash_cover_cm"] = round((ash_mm if ash_mm is not None else 35.0) / 10.0, 6)
    if "elapsed_min" not in out:
        secs = _safe_float(raw.get("roast_seconds"))
        out["elapsed_min"] = round((secs if secs is not None else 3600.0) / 60.0, 6)
    return out


def _v2_to_v3(raw: dict[str, Any]) -> dict[str, Any]:
    temp = _safe_float(raw.get("charcoal_bed_temp_c"))
    if temp is None:
        temp = _safe_float(raw.get("kiln_temp_c"))
    moisture = _safe_float(raw.get("leaf_moisture_pct"))
    if moisture is None:
        moisture = _safe_float(raw.get("leaf_water_pct"))
    ash = _safe_float(raw.get("ash_blanket_cm"))
    if ash is None:
        ash = _safe_float(raw.get("ash_cover_cm"))
    dur = _safe_float(raw.get("roast_duration_min"))
    if dur is None:
        dur = _safe_float(raw.get("elapsed_min"))
    humidity = _safe_float(raw.get("flue_humidity_pct"))
    initial = _safe_float(raw.get("initial_moisture_pct"))
    return {
        "basket_id": str(raw.get("basket_id", "")),
        "kiln_pit_id": str(raw.get("kiln_pit_id", "pit-default")),
        "cultivar": str(raw.get("cultivar", "rougui")),
        "roast_stage": str(raw.get("roast_stage", "zhonghuo")),
        "roast_ts_utc": str(raw.get("roast_ts_utc", "")),
        "charcoal_bed_temp_c": temp,
        "leaf_moisture_pct": moisture if moisture is not None else 6.0,
        "flue_humidity_pct": humidity if humidity is not None else 35.0,
        "moisture_loss_rate_pct_per_hr": _safe_float(raw.get("moisture_loss_rate_pct_per_hr")),
        "ash_blanket_cm": ash if ash is not None else 3.5,
        "roast_duration_min": dur if dur is not None else 60.0,
        "initial_moisture_pct": initial,
        "historical_scorched_score": float(raw.get("historical_scorched_score", 0.0)),
        "is_padding": bool(raw.get("is_padding", False)),
    }


def _apply_derived(canonical: dict[str, Any]) -> dict[str, Any]:
    """Apply the same derived-feature DAG as the legacy bridge in topo order."""
    if canonical.get("moisture_loss_rate_pct_per_hr") is None:
        initial = canonical.get("initial_moisture_pct")
        init_m = float(
            initial if initial is not None else canonical["leaf_moisture_pct"] + 2.5
        )
        cur_m = float(canonical["leaf_moisture_pct"])
        hours = max(float(canonical["roast_duration_min"]) / 60.0, 0.25)
        canonical["moisture_loss_rate_pct_per_hr"] = round(max(0.0, (init_m - cur_m) / hours), 6)
    loss_rate = float(canonical["moisture_loss_rate_pct_per_hr"])
    ash_cm = float(canonical["ash_blanket_cm"])
    canonical["ash_thermal_insulation_index"] = round((ash_cm * 1.4) / (1.0 + max(loss_rate, 0.0)), 6)
    return canonical


def lean_bridge_one(raw: dict[str, Any]) -> dict[str, Any]:
    """Translate one guarded payload into the canonical v3 dict (same formulas as legacy).

    v3 records are normalized in place: the packer and probe stages only read the
    canonical keys, so retaining the original extra keys is harmless and saves a
    full per-row dict allocation. v1/v2 records still require field translation.
    """
    generation = str(raw.get("schema_version") or _infer_generation(raw)).strip().lower()
    if generation == "v1":
        canonical = _v2_to_v3(_v1_to_v2(raw))
    elif generation == "v2":
        canonical = _v2_to_v3(raw)
    else:
        # Mirror legacy v3 normalization of optional/defaulted numeric and
        # string fields without discarding the source dict.
        temp = _safe_float(raw.get("charcoal_bed_temp_c"))
        if temp is not None:
            raw["charcoal_bed_temp_c"] = temp
        raw["basket_id"] = str(raw.get("basket_id", ""))
        raw["kiln_pit_id"] = str(raw.get("kiln_pit_id", "pit-default"))
        raw["cultivar"] = str(raw.get("cultivar", "rougui"))
        raw["roast_stage"] = str(raw.get("roast_stage", "zhonghuo"))
        raw["roast_ts_utc"] = str(raw.get("roast_ts_utc", ""))
        raw["leaf_moisture_pct"] = _safe_float(raw.get("leaf_moisture_pct")) or 6.0
        humidity = _safe_float(raw.get("flue_humidity_pct"))
        raw["flue_humidity_pct"] = humidity if humidity is not None else 35.0
        raw["moisture_loss_rate_pct_per_hr"] = _safe_float(raw.get("moisture_loss_rate_pct_per_hr"))
        ash = _safe_float(raw.get("ash_blanket_cm"))
        raw["ash_blanket_cm"] = ash if ash is not None else 3.5
        dur = _safe_float(raw.get("roast_duration_min"))
        raw["roast_duration_min"] = dur if dur is not None else 60.0
        raw["initial_moisture_pct"] = _safe_float(raw.get("initial_moisture_pct"))
        raw["historical_scorched_score"] = float(raw.get("historical_scorched_score", 0.0))
        raw["is_padding"] = bool(raw.get("is_padding", False))
        canonical = raw
    return _apply_derived(canonical)


def lean_bridge_batch(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [lean_bridge_one(rec) for rec in records]
