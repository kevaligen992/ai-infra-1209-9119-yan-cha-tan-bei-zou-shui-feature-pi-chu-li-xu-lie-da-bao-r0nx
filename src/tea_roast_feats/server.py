"""Pure-stdlib ThreadingHTTPServer JSON API for tea_roast_feats."""

from __future__ import annotations

import argparse
import json
import os
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tea_roast_feats.oolong_schema_bridge import SchemaCycleError, UnsupportedSchemaError
from tea_roast_feats.pipeline import RoastFeaturePipeline
from tea_roast_feats.roast_feat_audit import AuditTamperError
from tea_roast_feats.roast_frame_stream import FrameStreamError, FrameStreamSealedError
from tea_roast_feats.roast_stream_guard import TastingLeakageError
from tea_roast_feats.teahouse_wal_store import OptimisticVersionConflictError, TargetContractNotFoundError


ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health, active version, and memory fallback state"},
    {"method": "GET", "path": "/routes", "summary": "List all JSON API routes"},
    {"method": "GET", "path": "/api/v1/roast/vault/active", "summary": "Read active contract snapshot and config_hash"},
    {"method": "POST", "path": "/api/v1/roast/vault/publish", "summary": "Publish contract version via optimistic lock"},
    {"method": "POST", "path": "/api/v1/roast/vault/rollback", "summary": "Rollback contract version via optimistic lock"},
    {"method": "POST", "path": "/api/v1/roast/features/assemble", "summary": "Assemble causal, bridged, fallback-muxed batch"},
    {"method": "POST", "path": "/api/v1/roast/frames/open", "summary": "Open an out-of-order streaming frame assembly bound to a request id"},
    {"method": "POST", "path": "/api/v1/roast/frames/ingest", "summary": "Ingest one out-of-order chunk (padding and duplicates tolerated)"},
    {"method": "POST", "path": "/api/v1/roast/frames/seal", "summary": "Seal the single idempotent canonical frame for a request id"},
    {"method": "POST", "path": "/api/v1/roast/frames/withdraw", "summary": "Withdraw a probe reading and void only dependent advice"},
    {"method": "GET", "path": "/api/v1/roast/frames/status", "summary": "Read stream lifecycle and ACTIVE/VOID advice availability"},
    {"method": "POST", "path": "/api/v1/roast/audit/verify", "summary": "Verify SHA-256 provenance hash chain"},
    {"method": "POST", "path": "/api/v1/roast/audit/export", "summary": "Verify and atomically export JSON audit snapshot"},
    {"method": "POST", "path": "/api/v1/roast/eval/drift", "summary": "Run offline PSI drift, missingness, and OOD eval"},
)


class RoastHttpServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a shared RoastFeaturePipeline instance."""

    def __init__(
        self,
        server_address: tuple[str, int],
        pipeline: RoastFeaturePipeline,
    ) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, RoastRequestHandler)


class RoastRequestHandler(BaseHTTPRequestHandler):
    """JSON-only HTTP handler for Wuyi rock oolong feature compatibility endpoints."""

    server: RoastHttpServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Request JSON body must be an object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path, _, query = self.path.partition("?")
        try:
            if path == "/healthz":
                self._send_json(HTTPStatus.OK, self.server.pipeline.status_summary())
                return
            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
                return
            if path == "/api/v1/roast/vault/active":
                snap = self.server.pipeline.vault.get_active_snapshot()
                self._send_json(HTTPStatus.OK, snap.to_dict())
                return
            if path == "/api/v1/roast/frames/status":
                params = urllib.parse.parse_qs(query)
                stream_ids = params.get("stream_id", [])
                if not stream_ids or not stream_ids[0].strip():
                    raise ValueError("stream_id query parameter is required")
                status = self.server.pipeline.get_frame_status(stream_ids[0].strip())
                self._send_json(HTTPStatus.OK, status)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET route: {path}"})
        except FrameStreamError as exc:
            status = HTTPStatus.NOT_FOUND if str(exc).startswith("unknown frame stream") else HTTPStatus.BAD_REQUEST
            self._send_json(
                status,
                {"error_code": "FRAME_STREAM_INVALID", "error": str(exc)},
            )
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error_code": "INVALID_REQUEST", "error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json_body()
            if path == "/api/v1/roast/vault/publish":
                if "expected_version" not in body:
                    raise ValueError("expected_version is required")
                result = self.server.pipeline.publish_policy(
                    policy_updates=dict(body.get("policy_updates") or {}),
                    expected_version=int(body["expected_version"]),
                    author=str(body.get("author", "api_operator")),
                    reason=str(body.get("reason", "api contract publish")),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/roast/vault/rollback":
                if "expected_version" not in body or "target_version" not in body:
                    raise ValueError("target_version and expected_version are required")
                result = self.server.pipeline.rollback_policy(
                    target_version=int(body["target_version"]),
                    expected_version=int(body["expected_version"]),
                    author=str(body.get("author", "api_operator")),
                    reason=str(body.get("reason", "api contract rollback")),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/roast/features/assemble":
                result = self.server.pipeline.assemble_batch(
                    payload=body,
                    cutoff_ts_utc=body.get("cutoff_ts_utc"),
                    pad_to_size=int(body["pad_to_size"]) if body.get("pad_to_size") is not None else None,
                    fit_welford=bool(body.get("fit_welford", True)),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/roast/frames/open":
                for required in ("stream_id", "request_id"):
                    if not str(body.get(required, "")).strip():
                        raise ValueError(f"{required} is required")
                result = self.server.pipeline.open_frame_stream(
                    stream_id=str(body["stream_id"]).strip(),
                    request_id=str(body["request_id"]).strip(),
                    cutoff_ts_utc=body.get("cutoff_ts_utc"),
                    pad_to_size=int(body["pad_to_size"]) if body.get("pad_to_size") is not None else None,
                    fit_welford=bool(body.get("fit_welford", True)),
                    cup_tastings=list(body.get("cup_tastings") or []),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/roast/frames/ingest":
                if not str(body.get("stream_id", "")).strip():
                    raise ValueError("stream_id is required")
                result = self.server.pipeline.ingest_frame_chunk(
                    stream_id=str(body["stream_id"]).strip(),
                    chunk=body,
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/roast/frames/seal":
                for required in ("stream_id", "request_id"):
                    if not str(body.get(required, "")).strip():
                        raise ValueError(f"{required} is required")
                result = self.server.pipeline.seal_frame_stream(
                    stream_id=str(body["stream_id"]).strip(),
                    request_id=str(body["request_id"]).strip(),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/roast/frames/withdraw":
                for required in ("stream_id", "probe_reading_id"):
                    if not str(body.get(required, "")).strip():
                        raise ValueError(f"{required} is required")
                result = self.server.pipeline.withdraw_frame_probe(
                    stream_id=str(body["stream_id"]).strip(),
                    reading_id=str(body["probe_reading_id"]).strip(),
                    reason=str(body.get("reason", "PROBE_READING_WITHDRAWN")),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/roast/audit/verify":
                self._send_json(HTTPStatus.OK, self.server.pipeline.verify_audit())
                return

            if path == "/api/v1/roast/audit/export":
                output_path = str(body.get("output_path", "")).strip()
                if not output_path:
                    raise ValueError("output_path is required")
                self._send_json(HTTPStatus.OK, self.server.pipeline.export_audit(output_path))
                return

            if path == "/api/v1/roast/eval/drift":
                self._send_json(HTTPStatus.OK, self.server.pipeline.evaluate_drift(body))
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST route: {path}"})
        except OptimisticVersionConflictError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error_code": "VERSION_CONFLICT",
                    "error": str(exc),
                    "expected_version": exc.expected_version,
                    "current_version": exc.current_version,
                },
            )
        except AuditTamperError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error_code": "AUDIT_TAMPER_DETECTED",
                    "error": str(exc),
                    "broken_seq_no": exc.broken_seq_no,
                },
            )
        except TargetContractNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error_code": "TARGET_VERSION_NOT_FOUND", "error": str(exc)})
        except FrameStreamSealedError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {"error_code": "FRAME_STREAM_SEALED", "error": str(exc)},
            )
        except FrameStreamError as exc:
            status = HTTPStatus.NOT_FOUND if str(exc).startswith("unknown frame stream") else HTTPStatus.BAD_REQUEST
            self._send_json(
                status,
                {"error_code": "FRAME_STREAM_INVALID", "error": str(exc)},
            )
        except (SchemaCycleError, UnsupportedSchemaError, TastingLeakageError, ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error_code": "INVALID_REQUEST", "error": str(exc)})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str = ":memory:",
    policy_path: str | None = None,
    seed_path: str | None = None,
) -> RoastHttpServer:
    pipeline = RoastFeaturePipeline(db_path=db_path, policy_path=policy_path, seed_path=seed_path)
    return RoastHttpServer((host, port), pipeline)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run tea_roast_feats ThreadingHTTPServer JSON API")
    parser.add_argument("--host", default=os.environ.get("TEA_ROAST_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("TEA_ROAST_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("TEA_ROAST_DB_PATH", "data/tea_roast_feats.sqlite"))
    parser.add_argument("--policy-config", default=os.environ.get("TEA_ROAST_POLICY_PATH", "configs/oolong_roast_policy.json"))
    parser.add_argument("--seed-config", default=os.environ.get("TEA_ROAST_SEED_PATH", "configs/charcoal_kiln_seed.json"))
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        policy_path=args.policy_config,
        seed_path=args.seed_config,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.pipeline.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
