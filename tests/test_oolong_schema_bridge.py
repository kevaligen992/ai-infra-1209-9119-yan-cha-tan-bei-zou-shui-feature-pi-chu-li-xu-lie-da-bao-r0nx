"""Unit tests for oolong_schema_bridge v1->v2->v3 conversion and DAG validation."""

from __future__ import annotations

import unittest

from tea_roast_feats.oolong_schema_bridge import (
    DerivedFeatureRule,
    OolongSchemaBridgeService,
    SchemaCycleError,
    UnsupportedSchemaError,
)


class TestOolongSchemaBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.bridge = OolongSchemaBridgeService(config_hash="hash-alpha")

    def test_v1_legacy_units_converted_to_v3(self) -> None:
        v1_record = {
            "schema_version": "v1",
            "basket_id": "BSK-V1-01",
            "kiln_pit_id": "pit-east-01",
            "cultivar": "rougui",
            "roast_stage": "zhonghuo",
            "roast_ts_utc": "2026-10-18T10:00:00Z",
            "bed_temp_c": 124.5,
            "moisture_ratio": 0.055,
            "initial_moisture_pct": 9.5,
            "flue_humidity_pct": 33.0,
            "ash_depth_mm": 42.0,
            "roast_seconds": 7200,
        }
        frame = self.bridge.bridge_record(v1_record)
        self.assertEqual(frame.source_generation, "v1")
        self.assertAlmostEqual(frame.charcoal_bed_temp_c, 124.5)
        self.assertAlmostEqual(frame.leaf_moisture_pct, 5.5)
        self.assertAlmostEqual(frame.ash_blanket_cm, 4.2)
        self.assertAlmostEqual(frame.roast_duration_min, 120.0)
        self.assertAlmostEqual(frame.moisture_loss_rate_pct_per_hr, 2.0)
        self.assertIn("bridge:v1->v2", frame.migration_notes)
        self.assertIn("bridge:v2->v3", frame.migration_notes)

    def test_v2_record_converted_to_v3(self) -> None:
        v2_record = {
            "schema_version": "v2",
            "basket_id": "BSK-V2-02",
            "kiln_pit_id": "pit-west-02",
            "cultivar": "shuixian",
            "roast_stage": "wenhuo",
            "roast_ts_utc": "2026-10-18T10:05:00Z",
            "kiln_temp_c": 106.0,
            "leaf_water_pct": 8.2,
            "initial_moisture_pct": 10.2,
            "flue_humidity_pct": 44.0,
            "ash_cover_cm": 3.8,
            "elapsed_min": 60.0,
        }
        frame = self.bridge.bridge_record(v2_record)
        self.assertEqual(frame.source_generation, "v2")
        self.assertAlmostEqual(frame.charcoal_bed_temp_c, 106.0)
        self.assertAlmostEqual(frame.leaf_moisture_pct, 8.2)
        self.assertAlmostEqual(frame.ash_blanket_cm, 3.8)
        self.assertAlmostEqual(frame.moisture_loss_rate_pct_per_hr, 2.0)

    def test_dag_cycle_detection_returns_cycle_path(self) -> None:
        cyclic_rules = [
            DerivedFeatureRule(
                target_field="moisture_loss_rate_pct_per_hr",
                dependencies=("ash_thermal_insulation_index",),
                formula_kind="water_loss_rate",
            ),
            DerivedFeatureRule(
                target_field="ash_thermal_insulation_index",
                dependencies=("moisture_loss_rate_pct_per_hr",),
                formula_kind="ash_insulation_ratio",
            ),
        ]
        with self.assertRaises(SchemaCycleError) as ctx:
            self.bridge.validate_and_compile_dag(rules=cyclic_rules)
        self.assertGreaterEqual(len(ctx.exception.cycle_path), 3)
        self.assertEqual(ctx.exception.cycle_path[0], ctx.exception.cycle_path[-1])

    def test_self_reference_cycle_rejected(self) -> None:
        self_cycle = [
            DerivedFeatureRule(
                target_field="moisture_loss_rate_pct_per_hr",
                dependencies=("moisture_loss_rate_pct_per_hr",),
                formula_kind="water_loss_rate",
            )
        ]
        with self.assertRaises(SchemaCycleError) as ctx:
            self.bridge.validate_and_compile_dag(rules=self_cycle)
        self.assertEqual(ctx.exception.cycle_path, ["moisture_loss_rate_pct_per_hr", "moisture_loss_rate_pct_per_hr"])

    def test_config_hash_plan_cache_hit_and_invalidation(self) -> None:
        self.bridge.validate_and_compile_dag(config_hash="hash-alpha")
        self.bridge.validate_and_compile_dag(config_hash="hash-alpha")
        self.assertEqual(self.bridge.cache_misses, 1)
        self.assertEqual(self.bridge.cache_hits, 1)

        self.bridge.invalidate_cache("hash-beta")
        self.assertEqual(self.bridge.invalidation_count, 1)
        self.bridge.validate_and_compile_dag(config_hash="hash-beta")
        self.assertEqual(self.bridge.cache_misses, 2)

    def test_unsupported_schema_generation_raises(self) -> None:
        with self.assertRaises(UnsupportedSchemaError):
            self.bridge.bridge_record({"schema_version": "v9", "basket_id": "BSK-BAD"})


if __name__ == "__main__":
    unittest.main()
