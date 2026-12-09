"""Unit tests for charcoal_welford_stat numerical stability."""

from __future__ import annotations

import math
import unittest

from tea_roast_feats.charcoal_welford_stat import CharcoalWelfordStatService, WelfordConfig


class TestCharcoalWelfordStat(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CharcoalWelfordStatService(WelfordConfig(eps=1e-8, clip_z=8.0))

    def test_high_offset_and_zero_variance_stability(self) -> None:
        records = [
            {
                "basket_id": f"BSK-{i}",
                "charcoal_bed_temp_c": 100000.0 + i * 0.01,
                "leaf_moisture_pct": 5.5,
                "flue_humidity_pct": 33.0,
                "moisture_loss_rate_pct_per_hr": 1.8,
                "ash_blanket_cm": 4.0,
                "roast_duration_min": 60.0 + i * 5.0,
            }
            for i in range(6)
        ]
        vectors = self.svc.fit_and_transform_batch(records, fit_on_batch=True)
        for vec in vectors:
            self.assertIn("leaf_moisture_pct", vec.zero_variance_fields)
            self.assertEqual(vec.z_features["leaf_moisture_pct"], 0.0)
            for val in vec.z_features.values():
                self.assertTrue(math.isfinite(val))

        oracle = self.svc.verify_against_decimal_oracle(
            "charcoal_bed_temp_c", [100000.0 + i * 0.01 for i in range(6)]
        )
        self.assertEqual(oracle["passed"], 1.0)
        self.assertLess(oracle["std_err"], 1e-6)

    def test_finite_sensitivity_under_constant_stream(self) -> None:
        for _ in range(5):
            self.svc.update_feature("leaf_moisture_pct", 6.25)
        sens = self.svc.sensitivity_check("leaf_moisture_pct", 6.25, delta=1e-4)
        self.assertEqual(sens["is_finite"], 1.0)
        self.assertAlmostEqual(sens["finite_grad"], 10000.0, delta=1.0)

    def test_padding_records_do_not_pollute_moments(self) -> None:
        real_rec = {
            "basket_id": "BSK-REAL",
            "charcoal_bed_temp_c": 120.0,
            "leaf_moisture_pct": 6.0,
            "flue_humidity_pct": 35.0,
            "moisture_loss_rate_pct_per_hr": 2.0,
            "ash_blanket_cm": 4.0,
            "roast_duration_min": 90.0,
            "is_padding": False,
        }
        pad_rec = {
            "basket_id": "PAD-01",
            "charcoal_bed_temp_c": 9999.0,
            "leaf_moisture_pct": 99.0,
            "flue_humidity_pct": 99.0,
            "moisture_loss_rate_pct_per_hr": 99.0,
            "ash_blanket_cm": 99.0,
            "roast_duration_min": 9999.0,
            "is_padding": True,
        }
        vectors = self.svc.fit_and_transform_batch([real_rec, pad_rec], fit_on_batch=True)
        self.assertEqual(self.svc.snapshot_moments()["charcoal_bed_temp_c"]["count"], 1)
        self.assertAlmostEqual(self.svc.snapshot_moments()["charcoal_bed_temp_c"]["mean"], 120.0)
        self.assertTrue(vectors[1].is_padding)
        self.assertEqual(vectors[1].z_features["charcoal_bed_temp_c"], 0.0)

    def test_parallel_merge_moments_matches_sequential(self) -> None:
        vals_a = [105.0, 112.0, 118.0]
        vals_b = [125.0, 131.0, 139.0, 142.0]
        seq = CharcoalWelfordStatService()
        for v in vals_a + vals_b:
            seq.update_feature("charcoal_bed_temp_c", v)

        part_a = CharcoalWelfordStatService()
        part_b = CharcoalWelfordStatService()
        for v in vals_a:
            part_a.update_feature("charcoal_bed_temp_c", v)
        for v in vals_b:
            part_b.update_feature("charcoal_bed_temp_c", v)
        part_a.merge_moments(part_b._moments)

        snap_seq = seq.snapshot_moments()["charcoal_bed_temp_c"]
        snap_merged = part_a.snapshot_moments()["charcoal_bed_temp_c"]
        self.assertEqual(snap_seq["count"], snap_merged["count"])
        self.assertAlmostEqual(snap_seq["mean"], snap_merged["mean"], places=9)
        self.assertAlmostEqual(snap_seq["std"], snap_merged["std"], places=9)

    def test_state_export_restore_roundtrip(self) -> None:
        for v in [108.0, 115.0, 122.0, 130.0]:
            self.svc.update_feature("charcoal_bed_temp_c", v)
        state = self.svc.export_state()
        restored = CharcoalWelfordStatService()
        restored.restore_state(state)
        self.assertEqual(restored.snapshot_moments(), self.svc.snapshot_moments())

    def test_non_finite_input_rejected_on_update_and_z_clipped(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.update_feature("charcoal_bed_temp_c", float("nan"))
        for v in [100.0, 101.0, 102.0]:
            self.svc.update_feature("charcoal_bed_temp_c", v)
        z_extreme, _ = self.svc.standardize_value("charcoal_bed_temp_c", 500.0)
        self.assertEqual(z_extreme, self.svc.config.clip_z)


if __name__ == "__main__":
    unittest.main()
