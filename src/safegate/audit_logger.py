"""SQLite parameterized audit logging for full-chain traceability."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from safegate.schemas import AuditLogEntry


class AuditLogger:
    """Persists every AI query and security event using parameterized SQL queries."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                user_id TEXT NOT NULL,
                department TEXT NOT NULL,
                clearance_level INTEGER NOT NULL,
                query TEXT NOT NULL,
                route_layer TEXT NOT NULL,
                allowed_pool_size INTEGER NOT NULL,
                returned_doc_ids TEXT NOT NULL,
                blocked_reason TEXT,
                latency_ms REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def record(self, entry: AuditLogEntry) -> int:
        """Insert an audit entry strictly via parameterized placeholders (SQLi-safe)."""
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO audit_logs (
                    timestamp,
                    user_id,
                    department,
                    clearance_level,
                    query,
                    route_layer,
                    allowed_pool_size,
                    returned_doc_ids,
                    blocked_reason,
                    latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.timestamp,
                    entry.user_id,
                    entry.department,
                    entry.clearance_level,
                    entry.query,
                    entry.route_layer,
                    entry.allowed_pool_size,
                    json.dumps(entry.returned_doc_ids, ensure_ascii=False),
                    entry.blocked_reason,
                    entry.latency_ms,
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def get_recent_logs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_logs_by_user(self, user_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM audit_logs WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def count_logs_by_department(self) -> dict[str, int]:
        rows = self._conn.execute(
            """
            SELECT department, COUNT(*) AS cnt
            FROM audit_logs
            GROUP BY department
            """
        ).fetchall()
        return {str(row["department"]): int(row["cnt"]) for row in rows}

    def close(self) -> None:
        self._conn.close()
