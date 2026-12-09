"""Multi-generation v1->v2->v3 schema bridge with DAG cycle validation and config_hash cache."""

from __future__ import annotations

import math
from typing import Any

from .contracts import (
    SUPPORTED_GENERATIONS,
    BridgedRoastFrame,
    DerivedFeatureRule,
    SchemaCycleError,
    UnsupportedSchemaError,
)


class OolongSchemaBridgeService:
    """Bridges v1/v2/v3 oolong roast records into canonical v3 feature frames.

    Compiles derived feature dependencies into a topological evaluation plan cached
    by `config_hash`, rejecting cyclic derivation graphs deterministically.
    """

    DEFAULT_RULES: tuple[DerivedFeatureRule, ...] = (
        DerivedFeatureRule(
            target_field="moisture_loss_rate_pct_per_hr",
            dependencies=("initial_moisture_pct", "leaf_moisture_pct", "roast_duration_min"),
            formula_kind="water_loss_rate",
            scale=1.0,
        ),
        DerivedFeatureRule(
            target_field="ash_thermal_insulation_index",
            dependencies=("ash_blanket_cm", "moisture_loss_rate_pct_per_hr"),
            formula_kind="ash_insulation_ratio",
            scale=1.0,
        ),
    )

    def __init__(self, config_hash: str = "seed-v3") -> None:
        self.active_config_hash = config_hash
        self._plan_cache: dict[str, list[DerivedFeatureRule]] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.invalidation_count = 0

    def invalidate_cache(self, new_config_hash: str) -> None:
        """Drop stale compiled plans when teahouse_feat_vault updates config_hash."""
        self._plan_cache.clear()
        self.active_config_hash = new_config_hash
        self.invalidation_count += 1

    def validate_and_compile_dag(
        self,
        rules: list[DerivedFeatureRule] | tuple[DerivedFeatureRule, ...] | None = None,
        config_hash: str | None = None,
    ) -> list[DerivedFeatureRule]:
        """Validate acyclicity via 3-color DFS and return topological evaluation order."""
        effective_hash = config_hash or self.active_config_hash
        rule_list = list(rules) if rules is not None else list(self.DEFAULT_RULES)
        if rules is None and effective_hash in self._plan_cache:
            self.cache_hits += 1
            return list(self._plan_cache[effective_hash])

        self.cache_misses += 1
        by_target: dict[str, DerivedFeatureRule] = {}
        for rule in rule_list:
            if rule.target_field in by_target:
                raise ValueError(f"Duplicate derived feature definition: {rule.target_field}")
            by_target[rule.target_field] = rule

        # Build adjacency: target -> dependent targets (or self-reference)
        adjacency: dict[str, list[str]] = {name: [] for name in by_target}
        for target, rule in by_target.items():
            for dep in rule.dependencies:
                if dep == target:
                    raise SchemaCycleError([target, target])
                if dep in by_target:
                    adjacency[target].append(dep)

        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
        stack: list[str] = []
        topo_order: list[DerivedFeatureRule] = []

        def dfs(node: str) -> None:
            state[node] = 1
            stack.append(node)
            for dep in sorted(adjacency.get(node, ())):
                dep_state = state.get(dep, 0)
                if dep_state == 1:
                    idx = stack.index(dep)
                    cycle = stack[idx:] + [dep]
                    raise SchemaCycleError(cycle)
                if dep_state == 0:
                    dfs(dep)
            stack.pop()
            state[node] = 2
            topo_order.append(by_target[node])

        for target_name in sorted(by_target):
            if state.get(target_name, 0) == 0:
                dfs(target_name)

        if rules is None:
            self._plan_cache[effective_hash] = list(topo_order)
        return topo_order

    def bridge_record(
        self,
        raw: dict[str, Any],
        config_hash: str | None = None,
        custom_rules: list[DerivedFeatureRule] | None = None,
    ) -> BridgedRoastFrame:
        effective_hash = config_hash or self.active_config_hash
        if effective_hash != self.active_config_hash and custom_rules is None:
            self.invalidate_cache(effective_hash)

        plan = self.validate_and_compile_dag(rules=custom_rules, config_hash=effective_hash)
        generation = str(raw.get("schema_version") or self._infer_generation(raw)).strip().lower()
        if generation not in SUPPORTED_GENERATIONS:
            raise UnsupportedSchemaError(f"Unsupported roast schema generation: {generation}")

        notes: list[str] = []
        if generation == "v1":
            canonical = self._translate_v1_to_v2(raw, notes)
            canonical = self._translate_v2_to_v3(canonical, notes)
        elif generation == "v2":
            canonical = self._translate_v2_to_v3(raw, notes)
        else:
            canonical = self._normalize_v3(raw, notes)

        for rule in plan:
            if rule.formula_kind == "water_loss_rate":
                if canonical.get("moisture_loss_rate_pct_per_hr") is None:
                    init_m = float(canonical.get("initial_moisture_pct", canonical["leaf_moisture_pct"] + 2.5))
                    cur_m = float(canonical["leaf_moisture_pct"])
                    hours = max(float(canonical["roast_duration_min"]) / 60.0, 0.25)
                    computed = max(0.0, (init_m - cur_m) / hours) * rule.scale
                    canonical["moisture_loss_rate_pct_per_hr"] = round(computed, 6)
                    notes.append("derived:moisture_loss_rate_pct_per_hr")
            elif rule.formula_kind == "ash_insulation_ratio":
                ash_cm = float(canonical["ash_blanket_cm"])
                loss_rate = float(canonical["moisture_loss_rate_pct_per_hr"])
                index_val = (ash_cm * 1.4) / (1.0 + max(loss_rate, 0.0)) * rule.scale
                canonical["ash_thermal_insulation_index"] = round(index_val, 6)

        return BridgedRoastFrame(
            basket_id=str(canonical["basket_id"]),
            kiln_pit_id=str(canonical["kiln_pit_id"]),
            cultivar=str(canonical["cultivar"]).lower(),
            roast_stage=str(canonical["roast_stage"]).lower(),
            roast_ts_utc=str(canonical["roast_ts_utc"]),
            source_generation=generation,
            charcoal_bed_temp_c=canonical["charcoal_bed_temp_c"],
            leaf_moisture_pct=float(canonical["leaf_moisture_pct"]),
            flue_humidity_pct=float(canonical["flue_humidity_pct"]),
            moisture_loss_rate_pct_per_hr=float(canonical["moisture_loss_rate_pct_per_hr"]),
            ash_blanket_cm=float(canonical["ash_blanket_cm"]),
            roast_duration_min=float(canonical["roast_duration_min"]),
            historical_scorched_score=float(canonical.get("historical_scorched_score", 0.0)),
            ash_thermal_insulation_index=float(canonical.get("ash_thermal_insulation_index", 0.0)),
            config_hash=effective_hash,
            is_padding=bool(canonical.get("is_padding", False)),
            migration_notes=tuple(notes),
        )

    def bridge_batch(
        self,
        records: list[dict[str, Any]],
        config_hash: str | None = None,
        custom_rules: list[DerivedFeatureRule] | None = None,
    ) -> list[BridgedRoastFrame]:
        return [
            self.bridge_record(rec, config_hash=config_hash, custom_rules=custom_rules)
            for rec in records
        ]

    @staticmethod
    def _infer_generation(raw: dict[str, Any]) -> str:
        if "bed_temp_c" in raw or "moisture_ratio" in raw or "ash_depth_mm" in raw:
            return "v1"
        if "kiln_temp_c" in raw or "leaf_water_pct" in raw or "ash_cover_cm" in raw:
            return "v2"
        return "v3"

    @staticmethod
    def _safe_opt_float(val: Any) -> float | None:
        if val is None or val == "":
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(num):
            return None
        return num

    def _translate_v1_to_v2(self, raw: dict[str, Any], notes: list[str]) -> dict[str, Any]:
        notes.append("bridge:v1->v2")
        out = dict(raw)
        if "kiln_temp_c" not in out:
            out["kiln_temp_c"] = self._safe_opt_float(raw.get("bed_temp_c"))
        if "leaf_water_pct" not in out:
            ratio = self._safe_opt_float(raw.get("moisture_ratio"))
            if ratio is not None:
                out["leaf_water_pct"] = round(ratio * 100.0, 6)
            else:
                out["leaf_water_pct"] = self._safe_opt_float(raw.get("leaf_moisture_pct")) or 6.0
        if "ash_cover_cm" not in out:
            ash_mm = self._safe_opt_float(raw.get("ash_depth_mm"))
            out["ash_cover_cm"] = round((ash_mm if ash_mm is not None else 35.0) / 10.0, 6)
        if "elapsed_min" not in out:
            secs = self._safe_opt_float(raw.get("roast_seconds"))
            out["elapsed_min"] = round((secs if secs is not None else 3600.0) / 60.0, 6)
        return out

    def _translate_v2_to_v3(self, raw: dict[str, Any], notes: list[str]) -> dict[str, Any]:
        notes.append("bridge:v2->v3")
        out = dict(raw)
        temp = self._safe_opt_float(raw.get("charcoal_bed_temp_c"))
        if temp is None:
            temp = self._safe_opt_float(raw.get("kiln_temp_c"))
        moisture = self._safe_opt_float(raw.get("leaf_moisture_pct"))
        if moisture is None:
            moisture = self._safe_opt_float(raw.get("leaf_water_pct"))
        ash = self._safe_opt_float(raw.get("ash_blanket_cm"))
        if ash is None:
            ash = self._safe_opt_float(raw.get("ash_cover_cm"))
        dur = self._safe_opt_float(raw.get("roast_duration_min"))
        if dur is None:
            dur = self._safe_opt_float(raw.get("elapsed_min"))
        humidity = self._safe_opt_float(raw.get("flue_humidity_pct"))

        return {
            "basket_id": str(raw.get("basket_id", "")),
            "kiln_pit_id": str(raw.get("kiln_pit_id", "pit-default")),
            "cultivar": str(raw.get("cultivar", "rougui")),
            "roast_stage": str(raw.get("roast_stage", "zhonghuo")),
            "roast_ts_utc": str(raw.get("roast_ts_utc", "")),
            "charcoal_bed_temp_c": temp,
            "leaf_moisture_pct": moisture if moisture is not None else 6.0,
            "flue_humidity_pct": humidity if humidity is not None else 35.0,
            "moisture_loss_rate_pct_per_hr": self._safe_opt_float(raw.get("moisture_loss_rate_pct_per_hr")),
            "ash_blanket_cm": ash if ash is not None else 3.5,
            "roast_duration_min": dur if dur is not None else 60.0,
            "initial_moisture_pct": self._safe_opt_float(raw.get("initial_moisture_pct")),
            "historical_scorched_score": float(raw.get("historical_scorched_score", 0.0)),
            "is_padding": bool(raw.get("is_padding", False)),
        }

    def _normalize_v3(self, raw: dict[str, Any], notes: list[str]) -> dict[str, Any]:
        notes.append("bridge:v3-direct")
        return self._translate_v2_to_v3(raw, notes=[])
