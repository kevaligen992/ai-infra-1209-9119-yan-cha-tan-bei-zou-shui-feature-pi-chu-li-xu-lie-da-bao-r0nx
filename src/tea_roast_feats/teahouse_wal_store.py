"""SQLite WAL storage engine with automatic memory fallback and optimistic version locking."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_policy_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class OptimisticVersionConflictError(RuntimeError):
    """Raised when a contract publish or rollback fails expected_version check."""

    def __init__(self, expected_version: int, current_version: int) -> None:
        self.expected_version = expected_version
        self.current_version = current_version
        super().__init__(
            f"Optimistic lock conflict: expected version {expected_version}, "
            f"but active version is {current_version}"
        )


class TargetContractNotFoundError(KeyError):
    """Raised when rolling back to an unknown contract version."""


class TeahouseWalStore:
    """Thread-safe SQLite WAL store for roast contracts, invalidation logs, and audit ledger."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.requested_path = str(db_path)
        self.degraded_to_memory = False
        self.fallback_reason: str | None = None
        self._lock = threading.RLock()
        self._conn = self._open_connection(self.requested_path)
        self._init_schema()

    def _open_connection(self, db_path: str) -> sqlite3.Connection:
        if db_path == ":memory:":
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.row_factory = sqlite3.Row
            return conn
        target = Path(db_path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(target), timeout=10.0, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            return conn
        except (OSError, sqlite3.Error) as exc:
            self.degraded_to_memory = True
            self.fallback_reason = f"STORAGE_DEGRADED_MEMORY: {exc}"
            conn = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            return conn

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS roast_policy_versions (
                    version INTEGER PRIMARY KEY,
                    schema_generation TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    author TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_invalidation_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version INTEGER NOT NULL,
                    old_hash TEXT NOT NULL,
                    new_hash TEXT NOT NULL,
                    targets_json TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS roast_audit_chain (
                    seq_no INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                """
            )

    def ensure_seed_policy(
        self,
        policy: dict[str, Any],
        author: str = "system_bootstrap",
        reason: str = "initial seed policy",
    ) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT version, schema_generation, config_hash, policy_json, author, reason, created_at_utc "
                "FROM roast_policy_versions WHERE is_active = 1 LIMIT 1;"
            ).fetchone()
            if row is not None:
                return self._row_to_policy_record(row)
            version = int(policy.get("version", 1))
            clean_policy = dict(policy)
            clean_policy["version"] = version
            cfg_hash = compute_policy_hash(clean_policy)
            now = utc_now_iso()
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT version, schema_generation, config_hash, policy_json, author, reason, created_at_utc "
                    "FROM roast_policy_versions WHERE is_active = 1 LIMIT 1;"
                ).fetchone()
                if existing is not None:
                    self._conn.execute("ROLLBACK;")
                    return self._row_to_policy_record(existing)
                self._conn.execute(
                    """
                    INSERT INTO roast_policy_versions
                    (version, schema_generation, config_hash, policy_json, author, reason, is_active, created_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?);
                    """,
                    (
                        version,
                        str(clean_policy.get("schema_generation", "v3")),
                        cfg_hash,
                        json.dumps(clean_policy, sort_keys=True, ensure_ascii=False),
                        author,
                        reason,
                        now,
                    ),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            return self.get_active_policy()

    def _row_to_policy_record(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "version": int(row["version"]),
            "schema_generation": str(row["schema_generation"]),
            "config_hash": str(row["config_hash"]),
            "policy": json.loads(row["policy_json"]),
            "author": str(row["author"]),
            "reason": str(row["reason"]),
            "created_at_utc": str(row["created_at_utc"]),
        }

    def get_active_policy(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT version, schema_generation, config_hash, policy_json, author, reason, created_at_utc "
                "FROM roast_policy_versions WHERE is_active = 1 LIMIT 1;"
            ).fetchone()
            if row is None:
                raise TargetContractNotFoundError("No active roast policy stored in vault")
            return self._row_to_policy_record(row)

    def list_policy_versions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT version, schema_generation, config_hash, policy_json, author, reason, is_active, created_at_utc "
                "FROM roast_policy_versions ORDER BY version ASC;"
            ).fetchall()
            return [
                {
                    **self._row_to_policy_record(row),
                    "is_active": bool(row["is_active"]),
                }
                for row in rows
            ]

    def publish_policy(
        self,
        new_policy: dict[str, Any],
        expected_version: int,
        author: str,
        reason: str,
        invalidation_targets: list[str],
    ) -> dict[str, Any]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                active = self._conn.execute(
                    "SELECT version, config_hash FROM roast_policy_versions WHERE is_active = 1 LIMIT 1;"
                ).fetchone()
                current_version = int(active["version"]) if active is not None else 0
                old_hash = str(active["config_hash"]) if active is not None else ""
                if current_version != expected_version:
                    raise OptimisticVersionConflictError(expected_version, current_version)
                max_row = self._conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS max_ver FROM roast_policy_versions;"
                ).fetchone()
                next_version = int(max_row["max_ver"]) + 1
                stored_policy = dict(new_policy)
                stored_policy["version"] = next_version
                new_hash = compute_policy_hash(stored_policy)
                now = utc_now_iso()
                self._conn.execute("UPDATE roast_policy_versions SET is_active = 0 WHERE is_active = 1;")
                self._conn.execute(
                    """
                    INSERT INTO roast_policy_versions
                    (version, schema_generation, config_hash, policy_json, author, reason, is_active, created_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?);
                    """,
                    (
                        next_version,
                        str(stored_policy.get("schema_generation", "v3")),
                        new_hash,
                        json.dumps(stored_policy, sort_keys=True, ensure_ascii=False),
                        author,
                        reason,
                        now,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO policy_invalidation_events
                    (version, old_hash, new_hash, targets_json, recorded_at_utc)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (
                        next_version,
                        old_hash,
                        new_hash,
                        json.dumps(invalidation_targets, ensure_ascii=False),
                        now,
                    ),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            return {
                "active_record": self.get_active_policy(),
                "old_hash": old_hash,
                "new_hash": new_hash,
                "invalidation_targets": list(invalidation_targets),
            }

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        author: str,
        reason: str,
        invalidation_targets: list[str],
    ) -> dict[str, Any]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                active = self._conn.execute(
                    "SELECT version, config_hash FROM roast_policy_versions WHERE is_active = 1 LIMIT 1;"
                ).fetchone()
                current_version = int(active["version"]) if active is not None else 0
                old_hash = str(active["config_hash"]) if active is not None else ""
                if current_version != expected_version:
                    raise OptimisticVersionConflictError(expected_version, current_version)
                target = self._conn.execute(
                    "SELECT version, config_hash, policy_json FROM roast_policy_versions WHERE version = ?;",
                    (target_version,),
                ).fetchone()
                if target is None:
                    raise TargetContractNotFoundError(f"Contract version {target_version} does not exist")
                new_hash = str(target["config_hash"])
                now = utc_now_iso()
                self._conn.execute("UPDATE roast_policy_versions SET is_active = 0 WHERE is_active = 1;")
                self._conn.execute(
                    "UPDATE roast_policy_versions SET is_active = 1, author = ?, reason = ? WHERE version = ?;",
                    (author, reason, target_version),
                )
                self._conn.execute(
                    """
                    INSERT INTO policy_invalidation_events
                    (version, old_hash, new_hash, targets_json, recorded_at_utc)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (
                        target_version,
                        old_hash,
                        new_hash,
                        json.dumps(invalidation_targets, ensure_ascii=False),
                        now,
                    ),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            return {
                "active_record": self.get_active_policy(),
                "old_hash": old_hash,
                "new_hash": new_hash,
                "invalidation_targets": list(invalidation_targets),
            }

    def list_invalidation_events(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT event_id, version, old_hash, new_hash, targets_json, recorded_at_utc "
                "FROM policy_invalidation_events ORDER BY event_id ASC;"
            ).fetchall()
            return [
                {
                    "event_id": int(r["event_id"]),
                    "version": int(r["version"]),
                    "old_hash": str(r["old_hash"]),
                    "new_hash": str(r["new_hash"]),
                    "targets": json.loads(r["targets_json"]),
                    "recorded_at_utc": str(r["recorded_at_utc"]),
                }
                for r in rows
            ]

    def append_audit_entry(
        self,
        batch_id: str,
        config_hash: str,
        payload_json: str,
        prev_hash: str,
        entry_hash: str,
        created_at_utc: str,
    ) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO roast_audit_chain
                    (batch_id, config_hash, payload_json, prev_hash, entry_hash, created_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (batch_id, config_hash, payload_json, prev_hash, entry_hash, created_at_utc),
                )
                self._conn.execute("COMMIT;")
                return int(cur.lastrowid)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def fetch_audit_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq_no, batch_id, config_hash, payload_json, prev_hash, entry_hash, created_at_utc "
                "FROM roast_audit_chain ORDER BY seq_no ASC;"
            ).fetchall()
            return [
                {
                    "seq_no": int(r["seq_no"]),
                    "batch_id": str(r["batch_id"]),
                    "config_hash": str(r["config_hash"]),
                    "payload_json": str(r["payload_json"]),
                    "prev_hash": str(r["prev_hash"]),
                    "entry_hash": str(r["entry_hash"]),
                    "created_at_utc": str(r["created_at_utc"]),
                }
                for r in rows
            ]

    def update_audit_payload_for_test(self, seq_no: int, tampered_payload_json: str) -> None:
        """Low-level hook used only in tests to simulate storage corruption."""
        with self._lock:
            self._conn.execute(
                "UPDATE roast_audit_chain SET payload_json = ? WHERE seq_no = ?;",
                (tampered_payload_json, seq_no),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
