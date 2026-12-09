"""Unit tests for basket_batch_pack batch invariance and Helmholtz OOD detection."""

from __future__ import annotations

import unittest

from tea_roast_feats.basket_batch_pack import BasketBatchPackService, PackOodConfig


class TestBasketBatchPack(unittest.TestCase):
    def setUp(self) -> None:
        self.packer = BasketBatchPackService(
            ood_config=PackOodConfig(
                temperature=1.25,
                energy_threshold=-0.35,
                norm_sq_threshold=28.0,
                norm_penalty_weight=0.12,
            ),
            config_hash="pack-v1",
        )
        self.normal_item = {
            "basket_id": "BSK-NORM-01",
            "cultivar": "rougui",
            "roast_stage": "zhonghuo",
            "charcoal_bed_temp_c": 124.0,
            "leaf_moisture_pct": 5.6,
            "historical_scorched_score": 0.05,
            "z_features": {
                "charcoal_bed_temp_c": 0.1,
                "leaf_moisture_pct": -0.2,
                "flue_humidity_pct": -0.1,
                "moisture_loss_rate_pct_per_hr": 0.6,
                "ash_blanket_cm": 0.3,
                "roast_duration_min": 0.2,
            },
        }

    def test_batch_invariance_single_vs_padded_batch(self) -> None:
        distractor = {
            "basket_id": "BSK-DIST-02",
            "cultivar": "shuixian",
            "roast_stage": "zuhuo",
            "charcoal_bed_temp_c": 410.0,
            "leaf_moisture_pct": 1.1,
            "z_features": {
                "charcoal_bed_temp_c": 7.5,
                "leaf_moisture_pct": -6.0,
                "flue_humidity_pct": 4.0,
                "moisture_loss_rate_pct_per_hr": 5.5,
                "ash_blanket_cm": -4.0,
                "roast_duration_min": 6.5,
            },
        }
        mixed_batch = [
            {"basket_id": "PAD-A", "is_padding": True},
            distractor,
            self.normal_item,
            {"basket_id": "PAD-B", "is_padding": True},
        ]
        cmp_res = self.packer.compare_single_vs_padded(self.normal_item, mixed_batch)
        self.assertTrue(cmp_res["batch_invariant"])
        self.assertLess(cmp_res["max_abs_diff"], 1e-6)

    def test_fused_lean_scorer_matches_legacy_scorer_bit_for_bit(self) -> None:
        z_fields = (
            "charcoal_bed_temp_c",
            "leaf_moisture_pct",
            "flue_humidity_pct",
            "moisture_loss_rate_pct_per_hr",
            "ash_blanket_cm",
            "roast_duration_min",
        )
        items: list[dict] = [
            {"basket_id": "PAD-0", "is_padding": True},
        ]
        for idx in range(40):
            items.append(
                {
                    "basket_id": f"BSK-FUSED-{idx}",
                    "cultivar": ("rougui", "shuixian", "dahongpao", "laocong", "qidan")[idx % 5],
                    "roast_stage": ("wenhuo", "zhonghuo", "zuhuo", "dunhuo")[idx % 4],
                    "historical_scorched_score": (idx % 7) / 10.0,
                    "charcoal_bed_temp_c": 95.0 + idx * 4.5,
                    "leaf_moisture_pct": 2.0 + (idx % 9) * 0.7,
                    "probe_tier": (None, "KILN_ROLLING_MEDIAN", "CULTIVAR_BASELINE")[idx % 3],
                    "z_features": {name: ((idx % 11) - 5) * 0.37 for name in z_fields},
                }
            )
        legacy_tuple, la, lp, lo = self.packer.score_items_lean(items, fused=False)
        fused_tuple, fa, fp, fo = self.packer.score_items_lean(items, fused=True)
        self.assertEqual((la, lp, lo), (fa, fp, fo))
        self.assertEqual(len(legacy_tuple), len(fused_tuple))
        for legacy_score, fused_score in zip(legacy_tuple, fused_tuple):
            self.assertEqual(legacy_score, fused_score)

    def test_helmholtz_ood_rejection(self) -> None:
        ood_item = {
            "basket_id": "BSK-OOD-99",
            "cultivar": "qidan",
            "roast_stage": "zuhuo",
            "charcoal_bed_temp_c": 385.0,
            "leaf_moisture_pct": 1.2,
            "z_features": {
                "charcoal_bed_temp_c": 6.8,
                "leaf_moisture_pct": -5.5,
                "flue_humidity_pct": 4.2,
                "moisture_loss_rate_pct_per_hr": 4.0,
                "ash_blanket_cm": -3.1,
                "roast_duration_min": 5.0,
            },
        }
        batch = self.packer.pack_and_score_batch([self.normal_item, ood_item])
        self.assertFalse(batch.items[0].is_ood)
        self.assertTrue(batch.items[1].is_ood)
        self.assertEqual(batch.items[1].recommended_action, "HOLD_MANUAL_INSPECTION")
        self.assertIn("OOD_ENERGY_REJECTED", batch.items[1].reason_codes)
        self.assertEqual(batch.ood_rejected_count, 1)

    def test_auto_pad_to_size_masks_padding_slots(self) -> None:
        batch = self.packer.pack_and_score_batch([self.normal_item], pad_to_size=4)
        self.assertEqual(batch.batch_size, 4)
        self.assertEqual(batch.active_count, 1)
        self.assertEqual(batch.padding_count, 3)
        for slot in batch.items[1:]:
            self.assertTrue(slot.is_padding)
            self.assertEqual(slot.attention_mask, 0)
            self.assertEqual(slot.recommended_action, "PADDING_IGNORED")

    def test_calibrated_probabilities_sum_to_one(self) -> None:
        batch = self.packer.pack_and_score_batch([self.normal_item])
        probs = batch.items[0].calibrated_probs
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)

    def test_extreme_logits_softmax_and_energy_stay_finite(self) -> None:
        extreme = {
            "basket_id": "BSK-EXT",
            "charcoal_bed_temp_c": 130.0,
            "leaf_moisture_pct": 5.0,
            "z_features": {
                "charcoal_bed_temp_c": 400.0,
                "leaf_moisture_pct": -400.0,
                "flue_humidity_pct": 0.0,
                "moisture_loss_rate_pct_per_hr": 200.0,
                "ash_blanket_cm": -100.0,
                "roast_duration_min": 300.0,
            },
        }
        batch = self.packer.pack_and_score_batch([extreme])
        score = batch.items[0]
        self.assertAlmostEqual(sum(score.calibrated_probs.values()), 1.0, places=6)
        self.assertTrue(score.is_ood)

    def test_probe_fallback_tier_propagates_reason_code(self) -> None:
        fallback_item = dict(self.normal_item)
        fallback_item["probe_tier"] = "KILN_ROLLING_MEDIAN"
        batch = self.packer.pack_and_score_batch([fallback_item])
        self.assertIn("PROBE_OUTAGE_MEDIAN_FALLBACK", batch.items[0].reason_codes)


if __name__ == "__main__":
    unittest.main()
