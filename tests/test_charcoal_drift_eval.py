"""Unit tests for charcoal_drift_eval PSI, missingness, and empty-bucket isolation."""

from __future__ import annotations

import math
import unittest

from tea_roast_feats.charcoal_drift_eval import CharcoalDriftEvalService, DriftEvalConfig


class TestCharcoalDriftEval(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = CharcoalDriftEvalService(
            DriftEvalConfig(
                psi_warn_threshold=0.1,
                psi_alert_threshold=0.25,
                missing_rate_alert=0.3,
                bucket_eps=1e-4,
            )
        )

    def test_empty_bucket_isolation_and_psi(self) -> None:
        # Bins [80, 100), [100, 120), [120, 140), [140, 160]:
        # bin 0: ref=2, cur=0 -> CUR_EMPTY
        # bin 2: ref=0, cur=0 -> BOTH_EMPTY
        # bin 3: ref=0, cur=2 -> REF_EMPTY
        payload = {
            "feature_name": "charcoal_bed_temp_c",
            "bin_edges": [80.0, 100.0, 120.0, 140.0, 160.0],
            "reference_values": [85.0, 90.0, 105.0, 110.0],
            "current_values": [108.0, 112.0, 145.0, 152.0],
            "probe_tiers": ["LIVE_PROBE", "LIVE_PROBE", "KILN_ROLLING_MEDIAN", "LIVE_PROBE"],
            "ood_predictions": [False, False, True, False],
            "ood_labels": [False, False, True, False],
        }
        report = self.evaluator.evaluate_drift(payload)
        self.assertTrue(math.isfinite(report.total_psi))
        self.assertEqual(report.empty_bucket_count, 3)
        statuses = {b.bin_index: b.bucket_status for b in report.all_buckets}
        self.assertEqual(statuses[0], "CUR_EMPTY")
        self.assertEqual(statuses[1], "POPULATED")
        self.assertEqual(statuses[2], "BOTH_EMPTY")
        self.assertEqual(statuses[3], "REF_EMPTY")
        self.assertEqual(report.all_buckets[2].psi_contribution, 0.0)
        self.assertIn("EMPTY_BUCKET_ISOLATED", report.reason_codes)

    def test_identical_distributions_yield_zero_psi(self) -> None:
        vals = [90.0, 110.0, 130.0, 150.0]
        report = self.evaluator.evaluate_drift(
            {
                "bin_edges": [80.0, 100.0, 120.0, 140.0, 160.0],
                "reference_values": vals,
                "current_values": list(vals),
            }
        )
        self.assertAlmostEqual(report.total_psi, 0.0, places=8)
        self.assertEqual(report.drift_status, "STABLE")

    def test_probe_missingness_alert_triggered(self) -> None:
        report = self.evaluator.evaluate_drift(
            {
                "bin_edges": [80.0, 120.0, 160.0],
                "reference_values": [100.0, 130.0],
                "current_values": [105.0, 132.0],
                "probe_tiers": ["KILN_ROLLING_MEDIAN", "CULTIVAR_BASELINE", "LIVE_PROBE"],
            }
        )
        self.assertAlmostEqual(report.probe_distribution.fallback_rate, 2 / 3, places=5)
        self.assertTrue(report.probe_distribution.missing_alert_triggered)
        self.assertIn("PROBE_MISSINGNESS_ALERT", report.reason_codes)

    def test_zero_positive_support_ood_eval_does_not_divide_by_zero(self) -> None:
        clean = self.evaluator.evaluate_ood_predictions([False, False], [False, False])
        self.assertEqual(clean.status_code, "ZERO_POSITIVE_SUPPORT_CLEAN")
        self.assertEqual(clean.precision, 1.0)

        false_alarm = self.evaluator.evaluate_ood_predictions([True, False], [False, False])
        self.assertEqual(false_alarm.status_code, "ZERO_POSITIVE_SUPPORT_FALSE_ALARM")
        self.assertEqual(false_alarm.recall, 0.0)

    def test_empty_inputs_and_non_finite_values_isolated(self) -> None:
        report = self.evaluator.evaluate_drift(
            {
                "bin_edges": [80.0, 120.0, 160.0],
                "reference_values": [None, float("nan")],
                "current_values": [],
            }
        )
        self.assertEqual(report.total_psi, 0.0)
        self.assertIn("EMPTY_DISTRIBUTION_INPUT", report.reason_codes)
        self.assertEqual(report.ood_summary.status_code, "EMPTY_OOD_EVAL_SET")

    def test_invalid_bin_edges_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluator.compute_psi_buckets([100.0], [110.0], [120.0, 100.0])


if __name__ == "__main__":
    unittest.main()
