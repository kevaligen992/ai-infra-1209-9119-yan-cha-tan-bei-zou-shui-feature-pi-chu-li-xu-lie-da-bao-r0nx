"""3-tier thermocouple fallback mux: live probe -> kiln rolling median -> cultivar baseline."""

from __future__ import annotations

import math
from collections import deque
from statistics import median
from typing import Any

from .contracts import ProbeBoundsConfig, ProbeResolutionResult


class ProbeOutageMuxService:
    """Resolves missing or corrupted charcoal-bed thermocouple readings across 3 tiers.

    Caches active bounds and baseline lookup tables by `config_hash` and invalidates
    on contract updates broadcast from `teahouse_feat_vault`.
    """

    def __init__(
        self,
        cultivar_baselines: dict[str, dict[str, dict[str, float]]] | None = None,
        default_baseline: dict[str, float] | None = None,
        kiln_history_seed: dict[str, list[float]] | None = None,
        bounds: ProbeBoundsConfig | None = None,
        config_hash: str = "seed-v3",
    ) -> None:
        self.cultivar_baselines = cultivar_baselines or {
            "rougui": {
                "wenhuo": {"charcoal_bed_temp_c": 108.0},
                "zhonghuo": {"charcoal_bed_temp_c": 124.0},
                "zuhuo": {"charcoal_bed_temp_c": 138.0},
                "dunhuo": {"charcoal_bed_temp_c": 96.0},
            },
            "shuixian": {
                "wenhuo": {"charcoal_bed_temp_c": 104.0},
                "zhonghuo": {"charcoal_bed_temp_c": 119.0},
                "zuhuo": {"charcoal_bed_temp_c": 132.0},
                "dunhuo": {"charcoal_bed_temp_c": 92.0},
            },
        }
        self.default_baseline = default_baseline or {"charcoal_bed_temp_c": 115.0}
        self.bounds = bounds or ProbeBoundsConfig()
        self.active_config_hash = config_hash
        self._config_cache: dict[str, ProbeBoundsConfig] = {config_hash: self.bounds}
        self._kiln_histories: dict[str, deque[float]] = {}
        self.invalidation_count = 0
        self.cache_hits = 0
        self.cache_misses = 0
        if kiln_history_seed:
            self.seed_kiln_histories(kiln_history_seed)

    def seed_kiln_histories(self, kiln_history_seed: dict[str, list[float]]) -> None:
        for pit_id, readings in kiln_history_seed.items():
            window = deque(maxlen=self.bounds.rolling_window_size)
            for value in readings:
                if self._is_valid_reading(value, self.bounds):
                    window.append(float(value))
            self._kiln_histories[pit_id] = window

    def invalidate_cache(
        self,
        new_config_hash: str,
        new_bounds: ProbeBoundsConfig | None = None,
    ) -> None:
        """Clear cached fallback bounds on vault version publish/rollback."""
        self._config_cache.clear()
        self.active_config_hash = new_config_hash
        if new_bounds is not None:
            self.bounds = new_bounds
            self._resize_kiln_windows(new_bounds.rolling_window_size)
        self._config_cache[new_config_hash] = self.bounds
        self.invalidation_count += 1

    def _resize_kiln_windows(self, new_size: int) -> None:
        for pit_id, existing in list(self._kiln_histories.items()):
            self._kiln_histories[pit_id] = deque(existing, maxlen=new_size)

    def _get_bounds(self, config_hash: str | None) -> ProbeBoundsConfig:
        effective = config_hash or self.active_config_hash
        if effective in self._config_cache:
            self.cache_hits += 1
            return self._config_cache[effective]
        self.cache_misses += 1
        self._config_cache[effective] = self.bounds
        return self.bounds

    @staticmethod
    def _is_valid_reading(value: Any, bounds: ProbeBoundsConfig) -> bool:
        if value is None or isinstance(value, bool):
            return False
        try:
            num = float(value)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(num):
            return False
        return bounds.temp_min_c <= num <= bounds.temp_max_c

    def _diagnose_probe_fault(self, raw_temp: Any, bounds: ProbeBoundsConfig, probe_age_sec: int | None) -> str:
        if raw_temp is None or raw_temp == "":
            return "PROBE_DISCONNECTED_NULL"
        try:
            num = float(raw_temp)
        except (TypeError, ValueError):
            return "PROBE_NON_NUMERIC"
        if not math.isfinite(num):
            return "PROBE_NAN_OR_INF"
        if num < bounds.temp_min_c or num > bounds.temp_max_c:
            return f"PROBE_OUT_OF_RANGE({num})"
        if probe_age_sec is not None and probe_age_sec > bounds.probe_stale_sec:
            return f"PROBE_STALE({probe_age_sec}s>{bounds.probe_stale_sec}s)"
        return "OK"

    def _lookup_cultivar_baseline(self, cultivar: str, roast_stage: str) -> tuple[float, list[str]]:
        c_key = cultivar.strip().lower()
        s_key = roast_stage.strip().lower()
        stages = self.cultivar_baselines.get(c_key)
        if stages and s_key in stages and "charcoal_bed_temp_c" in stages[s_key]:
            return float(stages[s_key]["charcoal_bed_temp_c"]), ["PROBE_OUTAGE_BASELINE_FALLBACK"]
        if stages:
            # Average available stages for known cultivar
            vals = [float(v["charcoal_bed_temp_c"]) for v in stages.values() if "charcoal_bed_temp_c" in v]
            if vals:
                return round(sum(vals) / len(vals), 4), [
                    "PROBE_OUTAGE_BASELINE_FALLBACK",
                    "BASELINE_STAGE_AVERAGED",
                ]
        return float(self.default_baseline.get("charcoal_bed_temp_c", 115.0)), [
            "PROBE_OUTAGE_BASELINE_FALLBACK",
            "BASELINE_GLOBAL_FALLBACK",
        ]

    def resolve_frame(
        self,
        frame: dict[str, Any],
        config_hash: str | None = None,
        record_live_to_history: bool = True,
    ) -> ProbeResolutionResult:
        effective_hash = config_hash or self.active_config_hash
        bounds = self._get_bounds(effective_hash)
        basket_id = str(frame.get("basket_id", ""))
        kiln_pit_id = str(frame.get("kiln_pit_id", "pit-default"))
        cultivar = str(frame.get("cultivar", "rougui")).lower()
        roast_stage = str(frame.get("roast_stage", "zhonghuo")).lower()
        is_padding = bool(frame.get("is_padding", False))

        if is_padding:
            return ProbeResolutionResult(
                basket_id=basket_id,
                kiln_pit_id=kiln_pit_id,
                cultivar=cultivar,
                roast_stage=roast_stage,
                resolved_temp_c=0.0,
                raw_temp_c=None,
                tier="PADDING_SKIPPED",
                outage_reason="PADDING_SLOT",
                config_hash=effective_hash,
                history_samples_used=0,
                is_padding=True,
                reason_codes=("PADDING_SLOT",),
            )

        raw_temp = frame.get("charcoal_bed_temp_c")
        probe_age_sec = frame.get("probe_age_sec")
        age_int = int(probe_age_sec) if probe_age_sec is not None else None
        fault = self._diagnose_probe_fault(raw_temp, bounds, age_int)

        if fault == "OK":
            live_val = float(raw_temp)
            if record_live_to_history:
                history = self._kiln_histories.setdefault(
                    kiln_pit_id, deque(maxlen=bounds.rolling_window_size)
                )
                history.append(live_val)
            return ProbeResolutionResult(
                basket_id=basket_id,
                kiln_pit_id=kiln_pit_id,
                cultivar=cultivar,
                roast_stage=roast_stage,
                resolved_temp_c=round(live_val, 4),
                raw_temp_c=live_val,
                tier="LIVE_PROBE",
                outage_reason="NONE",
                config_hash=effective_hash,
                history_samples_used=0,
                is_padding=False,
                reason_codes=tuple(),
            )

        # Tier 2: Kiln rolling median if quorum satisfied
        pit_hist = list(self._kiln_histories.get(kiln_pit_id, ()))
        if len(pit_hist) >= bounds.rolling_min_samples:
            med_val = float(median(pit_hist))
            return ProbeResolutionResult(
                basket_id=basket_id,
                kiln_pit_id=kiln_pit_id,
                cultivar=cultivar,
                roast_stage=roast_stage,
                resolved_temp_c=round(med_val, 4),
                raw_temp_c=self._coerce_raw(raw_temp),
                tier="KILN_ROLLING_MEDIAN",
                outage_reason=fault,
                config_hash=effective_hash,
                history_samples_used=len(pit_hist),
                is_padding=False,
                reason_codes=("PROBE_OUTAGE_MEDIAN_FALLBACK",),
            )

        # Tier 3: Cultivar + roast stage historical baseline
        base_val, base_codes = self._lookup_cultivar_baseline(cultivar, roast_stage)
        return ProbeResolutionResult(
            basket_id=basket_id,
            kiln_pit_id=kiln_pit_id,
            cultivar=cultivar,
            roast_stage=roast_stage,
            resolved_temp_c=round(base_val, 4),
            raw_temp_c=self._coerce_raw(raw_temp),
            tier="CULTIVAR_BASELINE",
            outage_reason=fault,
            config_hash=effective_hash,
            history_samples_used=len(pit_hist),
            is_padding=False,
            reason_codes=tuple(base_codes),
        )

    def resolve_batch(
        self,
        frames: list[dict[str, Any]],
        config_hash: str | None = None,
        record_live_to_history: bool = True,
    ) -> list[ProbeResolutionResult]:
        return [
            self.resolve_frame(frame, config_hash=config_hash, record_live_to_history=record_live_to_history)
            for frame in frames
        ]

    @staticmethod
    def _coerce_raw(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            num = float(val)
            return num if math.isfinite(num) else None
        except (TypeError, ValueError):
            return None
