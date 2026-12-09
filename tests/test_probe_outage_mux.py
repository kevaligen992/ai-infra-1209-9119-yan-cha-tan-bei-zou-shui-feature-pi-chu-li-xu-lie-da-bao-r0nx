"""Unit tests for probe_outage_mux 3-tier thermocouple fallback."""

from __future__ import annotations

import unittest

from tea_roast_feats.probe_outage_mux import ProbeBoundsConfig, ProbeOutageMuxService


class TestProbeOutageMux(unittest.TestCase):
    def setUp(self) -> None:
        self.mux = ProbeOutageMuxService(
            cultivar_baselines={
                "rougui": {
                    "wenhuo": {"charcoal_bed_temp_c": 108.0},
                    "zhonghuo": {"charcoal_bed_temp_c": 124.0},
                },
                "laocong": {
                    "dunhuo": {"charcoal_bed_temp_c": 90.0},
                },
            },
            default_baseline={"charcoal_bed_temp_c": 115.0},
            kiln_history_seed={
                "pit-east-01": [121.0, 123.0, 125.0],
                "pit-short-02": [110.0],
            },
            bounds=ProbeBoundsConfig(temp_min_c=20.0, temp_max_c=450.0, rolling_window_size=5, rolling_min_samples=2),
            config_hash="cfg-v1",
        )

    def test_tier1_live_probe_passes_and_records_history(self) -> None:
        res = self.mux.resolve_frame(
            {
                "basket_id": "BSK-LIVE",
                "kiln_pit_id": "pit-short-02",
                "cultivar": "rougui",
                "roast_stage": "wenhuo",
                "charcoal_bed_temp_c": 112.0,
            }
        )
        self.assertEqual(res.tier, "LIVE_PROBE")
        self.assertAlmostEqual(res.resolved_temp_c, 112.0)
        # Now pit-short-02 has 2 samples [110.0, 112.0] -> rolling median 111.0
        res2 = self.mux.resolve_frame(
            {
                "basket_id": "BSK-OUT",
                "kiln_pit_id": "pit-short-02",
                "cultivar": "rougui",
                "roast_stage": "wenhuo",
                "charcoal_bed_temp_c": None,
            }
        )
        self.assertEqual(res2.tier, "KILN_ROLLING_MEDIAN")
        self.assertAlmostEqual(res2.resolved_temp_c, 111.0)

    def test_tier2_kiln_rolling_median_on_sentinel_outage(self) -> None:
        res = self.mux.resolve_frame(
            {
                "basket_id": "BSK-SENTINEL",
                "kiln_pit_id": "pit-east-01",
                "cultivar": "rougui",
                "roast_stage": "zhonghuo",
                "charcoal_bed_temp_c": -999.0,
            }
        )
        self.assertEqual(res.tier, "KILN_ROLLING_MEDIAN")
        self.assertAlmostEqual(res.resolved_temp_c, 123.0)
        self.assertIn("PROBE_OUTAGE_MEDIAN_FALLBACK", res.reason_codes)

    def test_tier3_cultivar_baseline_when_history_insufficient(self) -> None:
        res = self.mux.resolve_frame(
            {
                "basket_id": "BSK-COLD-PIT",
                "kiln_pit_id": "pit-brand-new",
                "cultivar": "laocong",
                "roast_stage": "dunhuo",
                "charcoal_bed_temp_c": float("nan"),
            }
        )
        self.assertEqual(res.tier, "CULTIVAR_BASELINE")
        self.assertAlmostEqual(res.resolved_temp_c, 90.0)
        self.assertIn("PROBE_OUTAGE_BASELINE_FALLBACK", res.reason_codes)

    def test_unknown_cultivar_uses_global_default_baseline(self) -> None:
        res = self.mux.resolve_frame(
            {
                "basket_id": "BSK-UNK",
                "kiln_pit_id": "pit-brand-new",
                "cultivar": "tieguanyin_hybrid",
                "roast_stage": "wenhuo",
                "charcoal_bed_temp_c": None,
            }
        )
        self.assertEqual(res.tier, "CULTIVAR_BASELINE")
        self.assertAlmostEqual(res.resolved_temp_c, 115.0)
        self.assertIn("BASELINE_GLOBAL_FALLBACK", res.reason_codes)

    def test_stale_probe_triggers_fallback(self) -> None:
        res = self.mux.resolve_frame(
            {
                "basket_id": "BSK-STALE",
                "kiln_pit_id": "pit-east-01",
                "cultivar": "rougui",
                "roast_stage": "zhonghuo",
                "charcoal_bed_temp_c": 128.0,
                "probe_age_sec": 600,
            }
        )
        self.assertEqual(res.tier, "KILN_ROLLING_MEDIAN")
        self.assertIn("PROBE_STALE", res.outage_reason)

    def test_config_hash_invalidation_updates_bounds(self) -> None:
        new_bounds = ProbeBoundsConfig(temp_min_c=50.0, temp_max_c=200.0, rolling_min_samples=2)
        self.mux.invalidate_cache("cfg-v2", new_bounds=new_bounds)
        self.assertEqual(self.mux.active_config_hash, "cfg-v2")
        self.assertEqual(self.mux.invalidation_count, 1)
        res = self.mux.resolve_frame(
            {
                "basket_id": "BSK-HIGH",
                "kiln_pit_id": "pit-east-01",
                "cultivar": "rougui",
                "roast_stage": "zhonghuo",
                "charcoal_bed_temp_c": 220.0,
            },
            config_hash="cfg-v2",
        )
        self.assertEqual(res.tier, "KILN_ROLLING_MEDIAN")


if __name__ == "__main__":
    unittest.main()
