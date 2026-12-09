"""Structured CLI entry point for tea_roast_feats."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from tea_roast_feats.pipeline import RoastFeaturePipeline
from tea_roast_feats.roast_feat_audit import AuditTamperError
from tea_roast_feats.teahouse_wal_store import OptimisticVersionConflictError, TargetContractNotFoundError


def _default_db_path() -> str:
    return os.environ.get("TEA_ROAST_DB_PATH", "data/tea_roast_feats.sqlite")


def _default_policy_path() -> str:
    return os.environ.get("TEA_ROAST_POLICY_PATH", "configs/oolong_roast_policy.json")


def _default_seed_path() -> str:
    return os.environ.get("TEA_ROAST_SEED_PATH", "configs/charcoal_kiln_seed.json")


def _build_pipeline(args: argparse.Namespace) -> RoastFeaturePipeline:
    return RoastFeaturePipeline(
        db_path=args.db,
        policy_path=args.policy_config,
        seed_path=args.seed_config,
    )


def _read_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tea-roast-feats",
        description="Wuyi rock oolong charcoal-roast feature compatibility and probe fallback CLI",
    )
    parser.add_argument("--db", default=_default_db_path(), help="SQLite WAL database path")
    parser.add_argument("--policy-config", default=_default_policy_path(), help="Seed policy JSON path")
    parser.add_argument("--seed-config", default=_default_seed_path(), help="Kiln cultivar seed JSON path")

    sub = parser.add_subparsers(dest="command", required=True)

    p_asm = sub.add_parser("assemble", help="Assemble point-in-time roast features from JSON payload")
    p_asm.add_argument("--input", required=True, help="Input stream JSON file")
    p_asm.add_argument("--cutoff-ts", default=None, help="Override UTC cutoff timestamp")
    p_asm.add_argument("--pad-to", type=int, default=None, help="Optional fixed batch size with padding")

    p_pub = sub.add_parser("publish-policy", help="Publish updated roast policy with optimistic lock")
    p_pub.add_argument("--policy", required=True, help="JSON file containing policy updates")
    p_pub.add_argument("--expected-version", type=int, required=True, help="Expected current version")
    p_pub.add_argument("--author", default="roast_master", help="Author name")
    p_pub.add_argument("--reason", default="cli policy publish", help="Change reason")

    p_rb = sub.add_parser("rollback-policy", help="Rollback to an earlier contract version")
    p_rb.add_argument("--target-version", type=int, required=True, help="Target version to activate")
    p_rb.add_argument("--expected-version", type=int, required=True, help="Expected current version")
    p_rb.add_argument("--author", default="roast_master", help="Author name")
    p_rb.add_argument("--reason", default="cli policy rollback", help="Rollback reason")

    sub.add_parser("verify-audit", help="Verify SHA-256 provenance audit chain")

    p_exp = sub.add_parser("export-audit", help="Verify and atomically export audit snapshot JSON")
    p_exp.add_argument("--output", required=True, help="Destination JSON file path")

    p_eval = sub.add_parser("eval-drift", help="Evaluate offline PSI drift and probe missingness")
    p_eval.add_argument("--input", required=True, help="Evaluation JSON input path")

    p_frame = sub.add_parser(
        "frame-stream",
        help="Assemble a frame from an out-of-order stream and print the canonical result",
    )
    p_frame.add_argument("--input", required=True, help="Input stream JSON file (same shape as assemble)")
    p_frame.add_argument("--stream-id", default="cli-frame-stream")
    p_frame.add_argument("--request-id", default="cli-frame-request")
    p_frame.add_argument("--chunk-size", type=int, default=1, help="Baskets per out-of-order chunk")

    sub.add_parser("vault-status", help="Inspect active contract version and config hash")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = _build_pipeline(args)
    try:
        if args.command == "assemble":
            payload = _read_json(args.input)
            result = pipeline.assemble_batch(
                payload,
                cutoff_ts_utc=args.cutoff_ts,
                pad_to_size=args.pad_to,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if args.command == "publish-policy":
            updates = _read_json(args.policy)
            result = pipeline.publish_policy(
                policy_updates=updates,
                expected_version=args.expected_version,
                author=args.author,
                reason=args.reason,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if args.command == "rollback-policy":
            result = pipeline.rollback_policy(
                target_version=args.target_version,
                expected_version=args.expected_version,
                author=args.author,
                reason=args.reason,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if args.command == "verify-audit":
            result = pipeline.verify_audit()
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result.get("valid") else 2
        if args.command == "export-audit":
            result = pipeline.export_audit(args.output)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if args.command == "eval-drift":
            payload = _read_json(args.input)
            result = pipeline.evaluate_drift(payload)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if args.command == "frame-stream":
            payload = _read_json(args.input)
            pipeline.open_frame_stream(
                stream_id=args.stream_id,
                request_id=args.request_id,
                cutoff_ts_utc=payload.get("cutoff_ts_utc"),
                cup_tastings=payload.get("cup_tastings"),
            )
            rows = list(payload.get("baskets") or [])
            for idx in range(0, len(rows), max(1, args.chunk_size)):
                pipeline.ingest_frame_chunk(
                    args.stream_id,
                    {"baskets": rows[idx : idx + max(1, args.chunk_size)]},
                )
            result = pipeline.seal_frame_stream(args.stream_id, args.request_id)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if args.command == "vault-status":
            result = pipeline.status_summary()
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        return 1
    except (OptimisticVersionConflictError, TargetContractNotFoundError, AuditTamperError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    finally:
        pipeline.close()


if __name__ == "__main__":
    sys.exit(main())
