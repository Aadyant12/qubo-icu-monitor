"""Lightweight SQLite store for vitals history and alert audit log."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "monitor.db"


class MonitorStore:
    """Thread-safe SQLite logger for vitals readings and triggered alerts."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=10.0)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vitals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    readable INTEGER NOT NULL,
                    hr INTEGER,
                    spo2 INTEGER,
                    bp_sys INTEGER,
                    bp_dia INTEGER,
                    notes TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    alert_type TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    meta_json TEXT
                )
                """
            )

    def log_vitals(
        self,
        *,
        readable: bool,
        hr: int | None = None,
        spo2: int | None = None,
        bp_sys: int | None = None,
        bp_dia: int | None = None,
        notes: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vitals (ts, readable, hr, spo2, bp_sys, bp_dia, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time(), int(readable), hr, spo2, bp_sys, bp_dia, notes),
            )

    def log_alert(
        self,
        *,
        alert_type: str,
        priority: str,
        title: str,
        message: str,
        meta: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (ts, alert_type, priority, title, message, meta_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    alert_type,
                    priority,
                    title,
                    message,
                    json.dumps(meta or {}),
                ),
            )

    def recent_vitals(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM vitals ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
