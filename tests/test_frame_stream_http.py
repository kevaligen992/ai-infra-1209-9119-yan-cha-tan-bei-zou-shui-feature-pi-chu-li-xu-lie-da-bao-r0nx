"""End-to-end HTTP tests for the streaming frame assembly routes."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from tea_roast_feats.server import create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_STREAM = REPO_ROOT / "sample_data" / "roast_basket_stream.json"
POLICY_CFG = REPO_ROOT / "configs" / "oolong_roast_policy.json"
SEED_CFG = REPO_ROOT / "configs" / "charcoal_kiln_seed.json"


def _post(base_url: str, path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get(base_url: str, path: str) -> dict:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


class TestFrameStreamHttp(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        db_path = Path(self._tmp.name) / "frame_http.sqlite"
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            db_path=str(db_path),
            policy_path=str(POLICY_CFG),
            seed_path=str(SEED_CFG),
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.pipeline.close()
        self.server.server_close()
        self.thread.join(timeout=2)
        self._tmp.cleanup()

    def test_full_streaming_lifecycle_over_http(self) -> None:
        payload = json.loads(SAMPLE_STREAM.read_text(encoding="utf-8"))
        opened = _post(
            self.base_url,
            "/api/v1/roast/frames/open",
            {
                "stream_id": "http-stream",
                "request_id": "http-req",
                "cutoff_ts_utc": payload["cutoff_ts_utc"],
                "cup_tastings": payload.get("cup_tastings"),
            },
        )
        self.assertFalse(opened["sealed"])

        # Feed baskets one at a time in reversed (out-of-order) order.
        for row in reversed(payload["baskets"]):
            ack = _post(
                self.base_url,
                "/api/v1/roast/frames/ingest",
                {"stream_id": "http-stream", "baskets": [row]},
            )
            self.assertEqual(ack["duplicate_baskets"], 0)

        # Concurrent seal retries all return the single recognized frame.
        sealed: list[dict] = []
        barrier: list[Exception] = []

        def seal_worker() -> None:
            try:
                sealed.append(
                    _post(
                        self.base_url,
                        "/api/v1/roast/frames/seal",
                        {"stream_id": "http-stream", "request_id": "http-req"},
                    )
                )
            except Exception as exc:  # pragma: no cover - defensive
                barrier.append(exc)

        threads = [threading.Thread(target=seal_worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(barrier, [])
        self.assertEqual(len(sealed), 6)
        self.assertEqual({f["frame_id"] for f in sealed}, {sealed[0]["frame_id"]})

        # Ingestion after seal is a 409 conflict.
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _post(
                self.base_url,
                "/api/v1/roast/frames/ingest",
                {"stream_id": "http-stream", "baskets": payload["baskets"][:1]},
            )
        self.assertEqual(ctx.exception.code, 409)

        # Withdraw one live reading; only its advice goes VOID.
        target = next(a for a in sealed[0]["advice"] if a["probe_tier"] == "LIVE_PROBE")
        withdrawal = _post(
            self.base_url,
            "/api/v1/roast/frames/withdraw",
            {"stream_id": "http-stream", "probe_reading_id": target["probe_reading_id"]},
        )
        self.assertEqual(withdrawal["voided_basket_ids"], [target["basket_id"]])
        self.assertEqual(withdrawal["active_advice_count"], len(sealed[0]["advice"]) - 1)

        status = _get(self.base_url, "/api/v1/roast/frames/status?stream_id=http-stream")
        self.assertTrue(status["sealed"])
        self.assertEqual(status["void_advice_count"], 1)
        self.assertEqual(status["active_advice_count"], len(sealed[0]["advice"]) - 1)

    def test_unknown_stream_status_is_404(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _get(self.base_url, "/api/v1/roast/frames/status?stream_id=missing")
        self.assertEqual(ctx.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
