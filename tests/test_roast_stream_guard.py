"""Unit tests for roast_stream_guard point-in-time causality."""

from __future__ import annotations

import unittest

from tea_roast_feats.roast_stream_guard import (
    RoastStreamGuardService,
    TastingLeakageError,
    parse_utc_timestamp,
)


class TestRoastStreamGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = RoastStreamGuardService()
        self.baskets = [
            {
                "basket_id": "BSK-RG-01",
                "kiln_pit_id": "pit-east-01",
                "roast_ts_utc": "2026-10-18T10:20:00Z",
                "leaf_moisture_pct": 5.8,
            },
            {
                "basket_id": "BSK-SX-02",
                "kiln_pit_id": "pit-west-02",
                "roast_ts_utc": "2026-10-18T10:25:00Z",
                "leaf_moisture_pct": 8.4,
            },
        ]

    def test_future_tasting_labels_blocked(self) -> None:
        tastings = [
            {
                "basket_id": "BSK-RG-01",
                "tasting_ts_utc": "2026-10-18T09:50:00Z",
                "scorched_note_score": 0.12,
                "aroma_grade": "clean_cinnamon",
            },
            {
                "basket_id": "BSK-RG-01",
                "tasting_ts_utc": "2026-10-18T12:15:00Z",
                "scorched_note_score": 0.96,
                "aroma_grade": "heavy_char",
            },
        ]
        report = self.guard.assemble_point_in_time(
            self.baskets, tastings, cutoff_ts_utc="2026-10-18T10:30:00Z"
        )
        rg_event = next(e for e in report.events if e.basket_id == "BSK-RG-01")
        self.assertEqual(rg_event.historical_tasting_count, 1)
        self.assertEqual(rg_event.blocked_future_tasting_count, 1)
        self.assertAlmostEqual(rg_event.historical_scorched_score, 0.12, places=6)
        self.assertIn("FUTURE_TASTING_BLOCKED", rg_event.reason_codes)

    def test_changing_future_tasting_never_alters_history(self) -> None:
        base_tastings = [
            {
                "basket_id": "BSK-RG-01",
                "tasting_ts_utc": "2026-10-18T09:40:00Z",
                "scorched_note_score": 0.10,
                "aroma_grade": "floral",
            },
            {
                "basket_id": "BSK-RG-01",
                "tasting_ts_utc": "2026-10-18T14:00:00Z",
                "scorched_note_score": 0.05,
                "aroma_grade": "sweet",
            },
        ]
        perturbed_tastings = [
            base_tastings[0],
            {
                "basket_id": "BSK-RG-01",
                "tasting_ts_utc": "2026-10-18T14:00:00Z",
                "scorched_note_score": 0.99,
                "aroma_grade": "burnt",
            },
            {
                "basket_id": "BSK-SX-02",
                "tasting_ts_utc": "2026-10-18T13:10:00Z",
                "scorched_note_score": 0.88,
                "aroma_grade": "char",
            },
        ]
        check = self.guard.verify_temporal_invariance(
            self.baskets,
            base_tastings,
            perturbed_tastings,
            cutoff_ts_utc="2026-10-18T10:30:00Z",
        )
        self.assertTrue(check["invariant"])
        self.assertEqual(check["diffs"], [])

    def test_boundary_equal_timestamp_tasting_is_blocked(self) -> None:
        tastings = [
            {
                "basket_id": "BSK-RG-01",
                "tasting_ts_utc": "2026-10-18T10:20:00Z",
                "scorched_note_score": 0.75,
                "aroma_grade": "smoky",
            }
        ]
        report = self.guard.assemble_point_in_time(
            self.baskets, tastings, cutoff_ts_utc="2026-10-18T10:30:00Z"
        )
        self.assertEqual(report.blocked_future_tastings, 1)
        rg_event = next(e for e in report.events if e.basket_id == "BSK-RG-01")
        self.assertEqual(rg_event.historical_tasting_count, 0)

    def test_telemetry_after_cutoff_is_isolated(self) -> None:
        baskets_with_future = self.baskets + [
            {
                "basket_id": "BSK-FUTURE-03",
                "kiln_pit_id": "pit-east-01",
                "roast_ts_utc": "2026-10-18T10:45:00Z",
                "leaf_moisture_pct": 4.1,
            }
        ]
        report = self.guard.assemble_point_in_time(
            baskets_with_future, [], cutoff_ts_utc="2026-10-18T10:30:00Z"
        )
        self.assertEqual(report.blocked_future_events, 1)
        self.assertEqual(len(report.events), 2)

    def test_strict_mode_raises_tasting_leakage_error(self) -> None:
        strict_guard = RoastStreamGuardService(strict_reject_future=True)
        tastings = [
            {
                "basket_id": "BSK-RG-01",
                "tasting_ts_utc": "2026-10-18T11:00:00Z",
                "scorched_note_score": 0.9,
                "aroma_grade": "burnt",
            }
        ]
        with self.assertRaises(TastingLeakageError):
            strict_guard.assemble_point_in_time(
                self.baskets, tastings, cutoff_ts_utc="2026-10-18T10:30:00Z"
            )

    def test_timezone_offset_normalization_and_inline_label_stripping(self) -> None:
        # +08:00 18:10 equals 10:10Z (strictly before 10:20Z roast time)
        baskets = [
            {
                "basket_id": "BSK-TZ-01",
                "kiln_pit_id": "pit-east-01",
                "roast_ts_utc": "2026-10-18T18:20:00+08:00",
                "future_scorched_label": 0.99,
            }
        ]
        tastings = [
            {
                "basket_id": "BSK-TZ-01",
                "tasting_ts_utc": "2026-10-18T18:10:00+08:00",
                "scorched_note_score": 0.25,
                "aroma_grade": "roasted_nut",
            }
        ]
        dt = parse_utc_timestamp("2026-10-18T18:20:00+08:00")
        self.assertEqual(dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "2026-10-18T10:20:00Z")
        report = self.guard.assemble_point_in_time(
            baskets, tastings, cutoff_ts_utc="2026-10-18T10:30:00Z"
        )
        ev = report.events[0]
        self.assertNotIn("future_scorched_label", ev.raw_payload)
        self.assertAlmostEqual(ev.historical_scorched_score, 0.25, places=6)


if __name__ == "__main__":
    unittest.main()
