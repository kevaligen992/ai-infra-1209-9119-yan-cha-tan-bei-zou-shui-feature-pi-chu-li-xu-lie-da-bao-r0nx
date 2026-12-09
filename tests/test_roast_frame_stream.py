"""Unit tests for streaming water-loss frame assembly, voidance, and idempotency."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from tea_roast_feats.pipeline import RoastFeaturePipeline
from tea_roast_feats.roast_frame_stream import (
    FRAME_STATUS_ACTIVE,
    FRAME_STATUS_VOID,
    FrameStreamError,
    FrameStreamSealedError,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_STREAM = REPO_ROOT / "sample_data" / "roast_basket_stream.json"
SAMPLE_OUTAGES = REPO_ROOT / "sample_data" / "probe_dirty_outages.json"
POLICY_CFG = REPO_ROOT / "configs" / "oolong_roast_policy.json"
SEED_CFG = REPO_ROOT / "configs" / "charcoal_kiln_seed.json"


class _PipelineMixin:
    def make_pipeline(self, tmpdir: str, name: str) -> RoastFeaturePipeline:
        return RoastFeaturePipeline(
            db_path=Path(tmpdir) / f"{name}.sqlite",
            policy_path=POLICY_CFG,
            seed_path=SEED_CFG,
        )


class TestStreamReassemblyEquivalence(unittest.TestCase, _PipelineMixin):
    def _split_out_of_order(self, baskets, chunk_size, rng):
        rows = list(baskets)
        rng.shuffle(rows)
        return [rows[i : i + chunk_size] for i in range(0, len(rows), chunk_size)]

    def test_out_of_order_chunks_match_whole_batch_per_basket(self) -> None:
        payload = json.loads(SAMPLE_STREAM.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            legacy_pipe = self.make_pipeline(tmp, "legacy")
            try:
                legacy = legacy_pipe.assemble_batch(dict(payload), pad_to_size=5)
            finally:
                legacy_pipe.close()

            pipe = self.make_pipeline(tmp, "stream")
            try:
                pipe.open_frame_stream(
                    "stream-eq",
                    "req-eq",
                    cutoff_ts_utc=payload["cutoff_ts_utc"],
                    pad_to_size=5,
                    cup_tastings=payload.get("cup_tastings"),
                )
                chunks = self._split_out_of_order(payload["baskets"], 1, __import__("random").Random(11))
                for chunk in chunks:
                    ack = pipe.ingest_frame_chunk("stream-eq", {"baskets": chunk})
                    self.assertFalse(ack["sealed"])
                seal = pipe.seal_frame_stream("stream-eq", "req-eq")

                # Per-basket numeric vectors, probabilities and advice identical.
                self.assertEqual(seal["packed_batch"], legacy["packed_batch"])
                self.assertEqual(seal["welford_moments"], legacy["welford_moments"])
                self.assertEqual(seal["guard_summary"], legacy["guard_summary"])
                legacy_actions = {
                    it["basket_id"]: it["recommended_action"]
                    for it in legacy["packed_batch"]["items"]
                    if not it["is_padding"]
                }
                stream_actions = {a["basket_id"]: a["recommended_action"] for a in seal["advice"]}
                self.assertEqual(stream_actions, legacy_actions)
            finally:
                pipe.close()

    def test_interleaved_padding_and_duplicates_preserve_canonical_output(self) -> None:
        payload = json.loads(SAMPLE_OUTAGES.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            legacy_pipe = self.make_pipeline(tmp, "legacy")
            try:
                legacy = legacy_pipe.assemble_batch(dict(payload))
            finally:
                legacy_pipe.close()

            pipe = self.make_pipeline(tmp, "stream")
            try:
                pipe.open_frame_stream(
                    "stream-pad",
                    "req-pad",
                    cutoff_ts_utc=payload.get("cutoff_ts_utc"),
                    cup_tastings=payload.get("cup_tastings"),
                )
                rows = list(payload["baskets"])
                padding = [r for r in rows if r.get("is_padding")]
                active = [r for r in rows if not r.get("is_padding")]
                __import__("random").Random(5).shuffle(active)
                # Interleave an explicit padding slot between out-of-order active rows.
                first = {"baskets": [active[0], padding[0]]}
                rest = {"baskets": active[1:]}
                pipe.ingest_frame_chunk("stream-pad", first)
                dup_ack = pipe.ingest_frame_chunk("stream-pad", {"baskets": [active[0]]})
                self.assertEqual(dup_ack["duplicate_baskets"], 1)
                pipe.ingest_frame_chunk("stream-pad", rest)
                seal = pipe.seal_frame_stream("stream-pad", "req-pad")
                self.assertEqual(seal["packed_batch"], legacy["packed_batch"])
                self.assertEqual(seal["welford_moments"], legacy["welford_moments"])
            finally:
                pipe.close()

    def test_repeated_chunk_partition_layouts_all_converge(self) -> None:
        payload = json.loads(SAMPLE_STREAM.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            reference_pipe = self.make_pipeline(tmp, "ref")
            try:
                reference = reference_pipe.assemble_batch(dict(payload))
            finally:
                reference_pipe.close()

            for chunk_size in (1, 2, 7):
                pipe = self.make_pipeline(tmp, f"stream-{chunk_size}")
                try:
                    stream_id = f"layout-{chunk_size}"
                    pipe.open_frame_stream(
                        stream_id,
                        f"req-{chunk_size}",
                        cutoff_ts_utc=payload["cutoff_ts_utc"],
                        cup_tastings=payload.get("cup_tastings"),
                    )
                    chunks = self._split_out_of_order(
                        payload["baskets"], chunk_size, __import__("random").Random(chunk_size)
                    )
                    for chunk in chunks:
                        pipe.ingest_frame_chunk(stream_id, {"baskets": chunk})
                    seal = pipe.seal_frame_stream(stream_id, f"req-{chunk_size}")
                    self.assertEqual(seal["packed_batch"], reference["packed_batch"])
                finally:
                    pipe.close()


class TestStreamIdempotency(unittest.TestCase, _PipelineMixin):
    def test_concurrent_retry_seals_only_once(self) -> None:
        payload = json.loads(SAMPLE_STREAM.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            pipe = self.make_pipeline(tmp, "idem")
            try:
                pipe.open_frame_stream(
                    "idem-stream",
                    "idem-req",
                    cutoff_ts_utc=payload["cutoff_ts_utc"],
                    cup_tastings=payload.get("cup_tastings"),
                )
                for row in payload["baskets"]:
                    pipe.ingest_frame_chunk("idem-stream", {"baskets": [row]})

                results: list[dict] = []
                errors: list[Exception] = []

                def worker() -> None:
                    try:
                        results.append(pipe.seal_frame_stream("idem-stream", "idem-req"))
                    except Exception as exc:  # pragma: no cover - defensive
                        errors.append(exc)

                threads = [threading.Thread(target=worker) for _ in range(8)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(errors, [])
                self.assertEqual(len(results), 8)
                frame_ids = {r["frame_id"] for r in results}
                batch_ids = {r["batch_id"] for r in results}
                self.assertEqual(len(frame_ids), 1)
                self.assertEqual(len(batch_ids), 1)
                # Quality control recognizes exactly one framed result / audit entry.
                audit = pipe.verify_audit()
                self.assertTrue(audit["valid"])
                self.assertEqual(audit["total_entries"], 1)
            finally:
                pipe.close()

    def test_sealed_stream_rejects_further_ingestion(self) -> None:
        payload = json.loads(SAMPLE_STREAM.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            pipe = self.make_pipeline(tmp, "sealed")
            try:
                pipe.open_frame_stream("sealed-stream", "sealed-req")
                pipe.ingest_frame_chunk("sealed-stream", {"baskets": payload["baskets"][:1]})
                pipe.seal_frame_stream("sealed-stream", "sealed-req")
                with self.assertRaises(FrameStreamSealedError):
                    pipe.ingest_frame_chunk("sealed-stream", {"baskets": payload["baskets"][1:]})
            finally:
                pipe.close()

    def test_request_id_ownership_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = self.make_pipeline(tmp, "own")
            try:
                pipe.open_frame_stream("own-stream", "owner-req")
                with self.assertRaises(FrameStreamError):
                    pipe.seal_frame_stream("own-stream", "intruder-req")
            finally:
                pipe.close()


class TestProbeWithdrawalVoidance(unittest.TestCase, _PipelineMixin):
    def test_withdrawing_live_reading_voids_only_dependent_advice(self) -> None:
        payload = json.loads(SAMPLE_STREAM.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            pipe = self.make_pipeline(tmp, "withdraw")
            try:
                pipe.open_frame_stream(
                    "wd-stream",
                    "wd-req",
                    cutoff_ts_utc=payload["cutoff_ts_utc"],
                    cup_tastings=payload.get("cup_tastings"),
                )
                for row in payload["baskets"]:
                    pipe.ingest_frame_chunk("wd-stream", {"baskets": [row]})
                seal = pipe.seal_frame_stream("wd-stream", "wd-req")

                live_records = [a for a in seal["advice"] if a["probe_tier"] == "LIVE_PROBE"]
                self.assertTrue(live_records)
                target = live_records[0]
                other_ids = {
                    a["basket_id"] for a in seal["advice"] if a["basket_id"] != target["basket_id"]
                }

                outcome = pipe.withdraw_frame_probe("wd-stream", target["probe_reading_id"])
                self.assertEqual(outcome["voided_basket_ids"], [target["basket_id"]])
                self.assertEqual(set(outcome["untouched_active_basket_ids"]), other_ids)

                statuses = {a["basket_id"]: a for a in pipe.get_frame_advice("wd-stream")}
                self.assertEqual(statuses[target["basket_id"]]["status"], FRAME_STATUS_VOID)
                self.assertEqual(
                    statuses[target["basket_id"]]["void_reason"], "PROBE_READING_WITHDRAWN"
                )
                for basket_id in other_ids:
                    self.assertEqual(statuses[basket_id]["status"], FRAME_STATUS_ACTIVE)

                # The single recognized frame keeps its id but reflects new statuses.
                refreshed = pipe.seal_frame_stream("wd-stream", "wd-req")
                self.assertEqual(refreshed["frame_id"], seal["frame_id"])
                refreshed_status = {a["basket_id"]: a["status"] for a in refreshed["advice"]}
                self.assertEqual(refreshed_status[target["basket_id"]], FRAME_STATUS_VOID)
                self.assertEqual(pipe.verify_audit()["total_entries"], 1)
            finally:
                pipe.close()

    def test_fallback_advice_is_not_voided_by_withdrawing_unrelated_reading(self) -> None:
        payload = json.loads(SAMPLE_OUTAGES.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            pipe = self.make_pipeline(tmp, "fallback")
            try:
                pipe.open_frame_stream(
                    "fb-stream",
                    "fb-req",
                    cutoff_ts_utc=payload.get("cutoff_ts_utc"),
                    cup_tastings=payload.get("cup_tastings"),
                )
                pipe.ingest_frame_chunk("fb-stream", {"baskets": payload["baskets"]})
                seal = pipe.seal_frame_stream("fb-stream", "fb-req")
                median_rec = next(
                    a for a in seal["advice"] if a["probe_tier"] == "KILN_ROLLING_MEDIAN"
                )
                # A live reading id that no median advice depends on.
                unrelated = "live:pit-nowhere:999.0"
                outcome = pipe.withdraw_frame_probe("fb-stream", unrelated)
                self.assertEqual(outcome["voided_basket_ids"], [])
                self.assertTrue(
                    all(a["status"] == FRAME_STATUS_ACTIVE for a in pipe.get_frame_advice("fb-stream"))
                )
                # Withdrawing the median evidence id itself voids that advice.
                outcome2 = pipe.withdraw_frame_probe("fb-stream", median_rec["probe_reading_id"])
                self.assertEqual(outcome2["voided_basket_ids"], [median_rec["basket_id"]])
            finally:
                pipe.close()

    def test_withdrawal_before_seal_is_honored_and_not_resurrected(self) -> None:
        payload = json.loads(SAMPLE_STREAM.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            pipe = self.make_pipeline(tmp, "preseal")
            try:
                pipe.open_frame_stream(
                    "ps-stream",
                    "ps-req",
                    cutoff_ts_utc=payload["cutoff_ts_utc"],
                    cup_tastings=payload.get("cup_tastings"),
                )
                pipe.ingest_frame_chunk("ps-stream", {"baskets": payload["baskets"]})
                # Withdraw a live reading before the frame is ever sealed.
                outcome = pipe.withdraw_frame_probe("ps-stream", "live:pit-east-01:123.6")
                self.assertEqual(outcome["voided_basket_ids"], [])
                seal = pipe.seal_frame_stream("ps-stream", "ps-req")
                by_basket = {a["basket_id"]: a for a in seal["advice"]}
                self.assertEqual(by_basket["BSK-RG-101"]["status"], FRAME_STATUS_VOID)
                self.assertEqual(
                    by_basket["BSK-RG-101"]["void_reason"], "PROBE_READING_WITHDRAWN"
                )
                for basket_id, advice in by_basket.items():
                    if basket_id != "BSK-RG-101":
                        self.assertEqual(advice["status"], FRAME_STATUS_ACTIVE)
            finally:
                pipe.close()

    def test_status_reports_partial_availability_for_next_frame(self) -> None:
        payload = json.loads(SAMPLE_STREAM.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            pipe = self.make_pipeline(tmp, "partial")
            try:
                pipe.open_frame_stream(
                    "pt-stream",
                    "pt-req",
                    cutoff_ts_utc=payload["cutoff_ts_utc"],
                    cup_tastings=payload.get("cup_tastings"),
                )
                pipe.ingest_frame_chunk("pt-stream", {"baskets": payload["baskets"]})
                seal = pipe.seal_frame_stream("pt-stream", "pt-req")
                target = seal["advice"][0]
                pipe.withdraw_frame_probe("pt-stream", target["probe_reading_id"])
                status = pipe.get_frame_status("pt-stream")
                self.assertTrue(status["sealed"])
                self.assertEqual(status["active_advice_count"], len(seal["advice"]) - 1)
                self.assertEqual(status["void_advice_count"], 1)
                self.assertIn(target["probe_reading_id"], status["withdrawn_reading_ids"])
            finally:
                pipe.close()


class TestStreamLifecycleErrors(unittest.TestCase, _PipelineMixin):
    def test_unknown_stream_and_duplicate_open_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = self.make_pipeline(tmp, "life")
            try:
                with self.assertRaises(FrameStreamError):
                    pipe.get_frame_status("does-not-exist")
                pipe.open_frame_stream("life-stream", "req-a")
                with self.assertRaises(FrameStreamError):
                    pipe.open_frame_stream("life-stream", "req-b")
                # Idempotent re-open with the same request id is allowed.
                again = pipe.open_frame_stream("life-stream", "req-a")
                self.assertEqual(again["stream_id"], "life-stream")
            finally:
                pipe.close()

    def test_get_frame_before_seal_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = self.make_pipeline(tmp, "early")
            try:
                pipe.open_frame_stream("early-stream", "early-req")
                with self.assertRaises(FrameStreamError):
                    pipe.frame_stream.get_frame("early-stream")
            finally:
                pipe.close()


if __name__ == "__main__":
    unittest.main()
