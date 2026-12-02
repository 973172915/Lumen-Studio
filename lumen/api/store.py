"""作业存储：SQLite 单文件，够用且方便整包交付。"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    workflow    TEXT NOT NULL,
    status      TEXT NOT NULL,
    params      TEXT NOT NULL DEFAULT '{}',
    image       TEXT,
    mask        TEXT,
    artifacts   TEXT NOT NULL DEFAULT '{}',
    trace       TEXT,
    error_class TEXT,
    error       TEXT,
    seconds     REAL,
    created     REAL NOT NULL,
    updated     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created DESC);
"""


class JobStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript("PRAGMA journal_mode=WAL;" + _SCHEMA)
            self._conn.commit()

    def create(self, job_id: str, *, workflow: str, params: dict, image: str, mask: str | None) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO jobs (id, workflow, status, params, image, mask, created, updated)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (job_id, workflow, "pending", json.dumps(params, ensure_ascii=False), image, mask, now, now),
            )
            self._conn.commit()

    def update(self, job_id: str, **fields: Any) -> None:
        allowed = {"status", "artifacts", "trace", "error_class", "error", "seconds"}
        sets, vals = ["updated = ?"], [time.time()]
        for key, value in fields.items():
            if key not in allowed:
                continue
            sets.append(f"{key} = ?")
            if key in ("artifacts", "trace"):
                value = json.dumps(value, ensure_ascii=False)
            vals.append(value)
        vals.append(job_id)
        with self._lock:
            self._conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", vals)
            self._conn.commit()

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row(row) if row else None

    def list(self, limit: int = 30) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [_row(r) for r in rows]

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) c FROM jobs GROUP BY status").fetchall()
        return {r["status"]: r["c"] for r in rows}


def _row(row: sqlite3.Row) -> dict:
    d = dict(row)
    for key in ("params", "artifacts", "trace"):
        if d.get(key):
            try:
                d[key] = json.loads(d[key])
            except json.JSONDecodeError:
                pass
    return d
