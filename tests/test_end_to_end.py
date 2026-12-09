"""End-to-end tests covering pipeline, CLI, HTTP API, and unwritable SQLite fallback."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from tea_roast_feats.cli import main as cli_main
from tea_roast_feats.pipeline import RoastFeaturePipeline
from tea_roast_feats.server import create_server


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_STREAM = REPO_ROOT / "sample_data" / "roast_basket_stream.json"
SAMPLE_OUTAGES = REPO_ROOT / "sample_data" / "probe_dirty_outages.json"
SAMPLE_EVAL = REPO_ROOT / "sample_data" / "charcoal_eval_bench.json"
POLICY_CFG = REPO_ROOT / "configs" / "oolong_roast_policy.json"
SEED_CFG = REPO_ROOT / "configs" / "charcoal_kiln_seed.json"


class TestEndToEnd(unittest.TestCase):
    def test_full_pipeline_blocks_future_tastings_and_bridges_all_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "e2e.sqlite"
            pipe = RoastFeaturePipeline(db_path=db_path, policy_path=POLICY_CFG, seed_path=SEED_CFG)
            try:
                payload = json.loads(SAMPLE_STREAM.read_text(encoding="utf-8"))
                res = pipe.assemble_batch(payload, pad_to_size=5)
                self.assertEqual(res["guard_summary"]["blocked_future_tastings"], 2)
                self.assertEqual(res["packed_batch"]["active_count"], 3)
                self.assertEqual(res["packed_batch"]["padding_count"], 2)
                audit_check = pipe.verify_audit()
                self.assertTrue(audit_check["valid"])
                self.assertEqual(audit_check["total_entries"], 1)
            finally:
                pipe.close()

    def test_dirty_outages_pipeline_triggers_median_baseline_and_ood(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "outages.sqlite"
            pipe = RoastFeaturePipeline(db_path=db_path, policy_path=POLICY_CFG, seed_path=SEED_CFG)
            try:
                payload = json.loads(SAMPLE_OUTAGES.read_text(encoding="utf-8"))
                res = pipe.assemble_batch(payload)
                tiers = {r["basket_id"]: r["tier"] for r in res["probe_resolutions"]}
                self.assertEqual(tiers["BSK-OUT-201"], "KILN_ROLLING_MEDIAN")
                self.assertEqual(tiers["BSK-OUT-202"], "CULTIVAR_BASELINE")
                self.assertEqual(tiers["PAD-SLOT-000"], "PADDING_SKIPPED")

                ood_item = next(
                    it for it in res["packed_batch"]["items"] if it["basket_id"] == "BSK-OOD-203"
                )
                self.assertTrue(ood_item["is_ood"])
                self.assertEqual(ood_item["recommended_action"], "HOLD_MANUAL_INSPECTION")
            finally:
                pipe.close()

    def test_unwritable_sqlite_path_falls_back_to_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker_file = Path(tmpdir) / "blocker_file"
            blocker_file.write_text("not a directory", encoding="utf-8")
            unwritable_db = blocker_file / "nested.sqlite"

            pipe = RoastFeaturePipeline(db_path=unwritable_db, policy_path=POLICY_CFG, seed_path=SEED_CFG)
            try:
                status = pipe.status_summary()
                self.assertTrue(status["degraded_to_memory"])
                self.assertIn("STORAGE_DEGRADED_MEMORY", status["fallback_reason"])
                payload = json.loads(SAMPLE_STREAM.read_text(encoding="utf-8"))
                res = pipe.assemble_batch(payload)
                self.assertTrue(res["degraded_to_memory"])
                self.assertEqual(res["packed_batch"]["active_count"], 3)
            finally:
                pipe.close()

    def test_http_server_routes_and_optimistic_lock_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "http.sqlite"
            server = create_server(
                host="127.0.0.1",
                port=0,
                db_path=str(db_path),
                policy_path=str(POLICY_CFG),
                seed_path=str(SEED_CFG),
            )
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base_url}/healthz", timeout=3) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")
                    self.assertEqual(health["active_version"], 1)

                req_pub = urllib.request.Request(
                    f"{base_url}/api/v1/roast/vault/publish",
                    data=json.dumps(
                        {
                            "expected_version": 1,
                            "policy_updates": {"probe_bounds": {"temp_max_c": 420.0}},
                            "author": "api_test",
                            "reason": "test upgrade",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_pub, timeout=3) as resp:
                    pub_res = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(pub_res["active_snapshot"]["version"], 2)

                # Replay with stale expected_version=1 -> HTTP 409
                req_stale = urllib.request.Request(
                    f"{base_url}/api/v1/roast/vault/publish",
                    data=json.dumps(
                        {"expected_version": 1, "policy_updates": {"probe_bounds": {"temp_max_c": 430.0}}}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as http_err:
                    urllib.request.urlopen(req_stale, timeout=3)
                self.assertEqual(http_err.exception.code, 409)

                # Assemble via HTTP POST
                stream_payload = json.loads(SAMPLE_STREAM.read_text(encoding="utf-8"))
                req_asm = urllib.request.Request(
                    f"{base_url}/api/v1/roast/features/assemble",
                    data=json.dumps(stream_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_asm, timeout=3) as resp:
                    asm_res = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(asm_res["packed_batch"]["active_count"], 3)
            finally:
                server.shutdown()
                server.pipeline.close()
                server.server_close()
                thread.join(timeout=2)

    def test_cli_assemble_verify_export_and_eval_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "cli.sqlite")
            export_path = Path(tmpdir) / "cli_audit.json"

            rc_asm = cli_main(
                [
                    "--db",
                    db_path,
                    "--policy-config",
                    str(POLICY_CFG),
                    "--seed-config",
                    str(SEED_CFG),
                    "assemble",
                    "--input",
                    str(SAMPLE_STREAM),
                ]
            )
            self.assertEqual(rc_asm, 0)

            rc_ver = cli_main(
                [
                    "--db",
                    db_path,
                    "--policy-config",
                    str(POLICY_CFG),
                    "--seed-config",
                    str(SEED_CFG),
                    "verify-audit",
                ]
            )
            self.assertEqual(rc_ver, 0)

            rc_exp = cli_main(
                [
                    "--db",
                    db_path,
                    "--policy-config",
                    str(POLICY_CFG),
                    "--seed-config",
                    str(SEED_CFG),
                    "export-audit",
                    "--output",
                    str(export_path),
                ]
            )
            self.assertEqual(rc_exp, 0)
            self.assertTrue(export_path.is_file())

            rc_eval = cli_main(
                [
                    "--db",
                    db_path,
                    "--policy-config",
                    str(POLICY_CFG),
                    "--seed-config",
                    str(SEED_CFG),
                    "eval-drift",
                    "--input",
                    str(SAMPLE_EVAL),
                ]
            )
            self.assertEqual(rc_eval, 0)

    def test_vault_publish_invalidates_pipeline_caches_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "inval.sqlite"
            pipe = RoastFeaturePipeline(db_path=db_path, policy_path=POLICY_CFG, seed_path=SEED_CFG)
            try:
                old_hash = pipe.vault.get_active_snapshot().config_hash
                pipe.assemble_batch(json.loads(SAMPLE_STREAM.read_text(encoding="utf-8")))
                receipt = pipe.publish_policy(
                    policy_updates={"probe_bounds": {"temp_max_c": 380.0}},
                    expected_version=1,
                    author="e2e_test",
                    reason="update ceiling",
                )
                new_hash = receipt["new_hash"]
                self.assertNotEqual(old_hash, new_hash)
                self.assertEqual(pipe.schema_bridge.active_config_hash, new_hash)
                self.assertEqual(pipe.probe_mux.active_config_hash, new_hash)
                self.assertEqual(pipe.audit_service.active_config_hash, new_hash)
            finally:
                pipe.close()


if __name__ == "__main__":
    unittest.main()
