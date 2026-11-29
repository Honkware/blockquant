"""SQLite WAL state store for jobs, runs, events, settings, accounts, and leases."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

TERMINAL_JOB_STATUSES = frozenset({"completed", "failed", "rejected", "cancelled", "stopped"})
ACTIVE_JOB_STATUSES = frozenset({"queued", "running"})
RECOVERABLE_JOB_STATUSES = frozenset({"queued", "running", "interrupted"})
ACTIVE_RUN_STATUSES = frozenset({"provisioning", "bootstrapping", "running"})

DEFAULT_SETTINGS: dict[str, Any] = {
    "paused": False,
    "quanter_role_id": None,
    "default_provider": "auto",
    "max_variants": 12,
    "stale_pending_hours": 6,
    "reminder_interval_hours": 12,
    "kl_eval": True,
    "kl_split": True,
}


def _parse_env_bool(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return None

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'quant' CHECK (kind IN ('quant', 'catbench')),
    status TEXT NOT NULL CHECK (status IN (
        'pending_approval', 'queued', 'running', 'interrupted',
        'completed', 'failed', 'rejected', 'cancelled', 'stopped'
    )),
    model_id TEXT NOT NULL,
    subfolder TEXT NOT NULL DEFAULT '',
    requester_id TEXT NOT NULL DEFAULT '',
    requester_name TEXT NOT NULL DEFAULT '',
    provider_requested TEXT NOT NULL DEFAULT 'auto',
    provider_selected TEXT,
    config_json TEXT NOT NULL DEFAULT '{}',
    quote_json TEXT,
    result_json TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    retry_of TEXT REFERENCES jobs(id) ON DELETE SET NULL,
    retried_as TEXT REFERENCES jobs(id) ON DELETE SET NULL,
    approved_by TEXT,
    approved_at REAL,
    rejected_by TEXT,
    rejected_at REAL,
    stopped_by TEXT,
    stopped_at REAL,
    started_at REAL,
    completed_at REAL,
    failed_at REAL,
    reminded_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs (status, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_requester_status ON jobs (requester_id, status);
CREATE INDEX IF NOT EXISTS idx_jobs_kind_status ON jobs (kind, status);

CREATE TABLE IF NOT EXISTS job_runs (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    attempt INTEGER NOT NULL DEFAULT 1,
    provider TEXT NOT NULL,
    account_id TEXT,
    instance_id TEXT,
    gpu_type TEXT,
    gpu_count INTEGER NOT NULL DEFAULT 1,
    vram_gb INTEGER,
    cloud_type TEXT,
    cost_per_hour REAL NOT NULL DEFAULT 0.0,
    estimated_cost_usd REAL,
    actual_cost_usd REAL,
    status TEXT NOT NULL CHECK (status IN (
        'provisioning', 'bootstrapping', 'running',
        'preempted', 'completed', 'failed', 'stopped'
    )),
    error TEXT,
    result_json TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    started_at REAL NOT NULL,
    ended_at REAL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_job_runs_job_attempt ON job_runs (job_id, attempt);
CREATE INDEX IF NOT EXISTS idx_job_runs_status ON job_runs (status);

CREATE TABLE IF NOT EXISTS run_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    run_id TEXT REFERENCES job_runs(id) ON DELETE SET NULL,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    stage TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_run_events_job_id_id ON run_events (job_id, id);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS provider_accounts (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    label TEXT NOT NULL,
    email TEXT,
    tier TEXT NOT NULL DEFAULT 'unknown',
    encrypted_credentials TEXT NOT NULL,
    token_expires_at REAL,
    cu_balance REAL,
    cu_burn_rate REAL,
    max_concurrency INTEGER NOT NULL DEFAULT 1,
    active_count INTEGER NOT NULL DEFAULT 0,
    cooldown_until REAL,
    disabled INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    last_checked_at REAL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_provider_accounts_provider ON provider_accounts (provider, disabled);

CREATE TABLE IF NOT EXISTS leases (
    lease_key TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    expires_at REAL NOT NULL,
    acquired_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_leases_expires_at ON leases (expires_at);
"""

_JOB_JSON_FIELDS = {
    "config": "config_json",
    "quote": "quote_json",
    "result": "result_json",
    "metadata": "metadata_json",
}
_JOB_SCALAR_FIELDS = frozenset(
    {
        "kind",
        "status",
        "model_id",
        "subfolder",
        "requester_id",
        "requester_name",
        "provider_requested",
        "provider_selected",
        "error",
        "retry_of",
        "retried_as",
        "approved_by",
        "approved_at",
        "rejected_by",
        "rejected_at",
        "stopped_by",
        "stopped_at",
        "started_at",
        "completed_at",
        "failed_at",
        "reminded_at",
    }
)
_RUN_JSON_FIELDS = {
    "result": "result_json",
    "metadata": "metadata_json",
}
_RUN_SCALAR_FIELDS = frozenset(
    {
        "attempt",
        "provider",
        "account_id",
        "instance_id",
        "gpu_type",
        "gpu_count",
        "vram_gb",
        "cloud_type",
        "cost_per_hour",
        "estimated_cost_usd",
        "actual_cost_usd",
        "status",
        "error",
        "started_at",
        "ended_at",
    }
)
_ACCOUNT_JSON_FIELDS = {
    "metadata": "metadata_json",
}
_ACCOUNT_SCALAR_FIELDS = frozenset(
    {
        "label",
        "email",
        "tier",
        "encrypted_credentials",
        "token_expires_at",
        "cu_balance",
        "cu_burn_rate",
        "max_concurrency",
        "active_count",
        "cooldown_until",
        "disabled",
        "last_error",
        "last_checked_at",
    }
)


def _loads(raw: str | None, default: Any) -> Any:
    if raw is None:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _dumps(val: Any) -> str:
    return json.dumps(val, separators=(",", ":"), ensure_ascii=False)


class Database:
    """Thread-safe SQLite WAL persistence layer for the BlockQuant control plane."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path_str = str(db_path)
        self._is_memory = self.db_path_str == ":memory:"
        self._write_lock = threading.RLock()
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self._shared_conn: sqlite3.Connection | None = None

        if not self._is_memory:
            p = Path(self.db_path_str)
            p.parent.mkdir(parents=True, exist_ok=True)
        else:
            self._shared_conn = self._open_conn(check_same_thread=False)

        self._init_schema()

    def _open_conn(self, *, check_same_thread: bool = True) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path_str,
            timeout=5.0,
            isolation_level=None,
            check_same_thread=check_same_thread,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        with self._conns_lock:
            self._conns.append(conn)
        return conn

    def _conn(self) -> sqlite3.Connection:
        if self._is_memory:
            assert self._shared_conn is not None
            return self._shared_conn
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open_conn(check_same_thread=True)
            self._local.conn = conn
        return conn

    def _init_schema(self) -> None:
        with self._write_lock:
            self._conn().executescript(_SCHEMA_SQL)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def _read(self, query: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        if self._is_memory:
            with self._write_lock:
                return self._conn().execute(query, params).fetchall()
        return self._conn().execute(query, params).fetchall()

    def _read_one(self, query: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        if self._is_memory:
            with self._write_lock:
                return self._conn().execute(query, params).fetchone()
        return self._conn().execute(query, params).fetchone()

    def pragma(self, name: str) -> Any:
        row = self._read_one(f"PRAGMA {name};")
        return row[0] if row is not None else None

    def close(self) -> None:
        with self._conns_lock:
            conns = list(self._conns)
            self._conns.clear()
        for c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass
        self._shared_conn = None
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["config"] = _loads(d.pop("config_json"), {})
        d["quote"] = _loads(d.pop("quote_json"), None)
        d["result"] = _loads(d.pop("result_json"), None)
        d["metadata"] = _loads(d.pop("metadata_json"), {})
        quote = d["quote"] if isinstance(d["quote"], dict) else {}
        d["fallback_to_runpod"] = bool(quote.get("fallback_to_runpod", False))
        d["fallback_reason"] = quote.get("fallback_reason")
        d["requires_runpod_spend_ack"] = bool(quote.get("requires_runpod_spend_ack", False))
        return d

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["result"] = _loads(d.pop("result_json"), None)
        d["metadata"] = _loads(d.pop("metadata_json"), {})
        return d

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "job_id": row["job_id"],
            "run_id": row["run_id"],
            "ts": row["ts"],
            "kind": row["kind"],
            "stage": row["stage"],
            "payload": _loads(row["payload_json"], {}),
        }

    @staticmethod
    def _row_to_account(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["disabled"] = bool(d["disabled"])
        d["metadata"] = _loads(d.pop("metadata_json"), {})
        return d

    @staticmethod
    def _row_to_lease(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["metadata"] = _loads(d.pop("metadata_json"), {})
        return d

    def create_job(self, job: dict[str, Any]) -> dict[str, Any]:
        now = float(job.get("created_at") or time.time())
        job_id = str(job.get("id") or uuid.uuid4().hex[:16])
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, kind, status, model_id, subfolder, requester_id, requester_name,
                    provider_requested, provider_selected, config_json, quote_json,
                    result_json, metadata_json, error, retry_of, retried_as,
                    approved_by, approved_at, rejected_by, rejected_at,
                    stopped_by, stopped_at, started_at, completed_at,
                    failed_at, reminded_at, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?
                )
                """,
                (
                    job_id,
                    job.get("kind", "quant"),
                    job.get("status", "pending_approval"),
                    job["model_id"],
                    job.get("subfolder", ""),
                    job.get("requester_id", ""),
                    job.get("requester_name", ""),
                    job.get("provider_requested", "auto"),
                    job.get("provider_selected"),
                    _dumps(job.get("config") or {}),
                    _dumps(job["quote"]) if job.get("quote") is not None else None,
                    _dumps(job["result"]) if job.get("result") is not None else None,
                    _dumps(job.get("metadata") or {}),
                    job.get("error"),
                    job.get("retry_of"),
                    job.get("retried_as"),
                    job.get("approved_by"),
                    job.get("approved_at"),
                    job.get("rejected_by"),
                    job.get("rejected_at"),
                    job.get("stopped_by"),
                    job.get("stopped_at"),
                    job.get("started_at"),
                    job.get("completed_at"),
                    job.get("failed_at"),
                    job.get("reminded_at"),
                    now,
                    float(job.get("updated_at") or now),
                ),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        assert row is not None
        return self._row_to_job(row)

    def get_job(self, job_id: str, *, include_runs: bool = False) -> dict[str, Any] | None:
        row = self._read_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if row is None:
            return None
        job = self._row_to_job(row)
        if include_runs:
            job["runs"] = self.list_runs(job_id)
        return job

    def list_jobs(
        self,
        *,
        status: str | Iterable[str] | None = None,
        kind: str | None = None,
        model_id: str | None = None,
        requester_id: str | None = None,
        stale: bool = False,
        stale_older_than_s: float = 21600.0,
        remind_every_s: float = 43200.0,
        limit: int = 50,
        offset: int = 0,
        now: float | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses: list[str] = []
        params: list[Any] = []
        ts = time.time() if now is None else float(now)

        if stale:
            clauses.append("status = 'pending_approval'")
            clauses.append("(? - created_at) >= ?")
            params.extend([ts, float(stale_older_than_s)])
            clauses.append("(reminded_at IS NULL OR (? - reminded_at) >= ?)")
            params.extend([ts, float(remind_every_s)])
        elif status is not None:
            if isinstance(status, str):
                statuses = [s.strip() for s in status.split(",") if s.strip()]
            else:
                statuses = [str(s).strip() for s in status if str(s).strip()]
            if statuses:
                placeholders = ",".join("?" for _ in statuses)
                clauses.append(f"status IN ({placeholders})")
                params.extend(statuses)

        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if model_id:
            clauses.append("model_id = ?")
            params.append(model_id)
        if requester_id:
            clauses.append("requester_id = ?")
            params.append(requester_id)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        order = "ORDER BY created_at ASC" if stale else "ORDER BY created_at DESC"
        count_row = self._read_one(f"SELECT COUNT(*) FROM jobs{where}", tuple(params))
        total = int(count_row[0]) if count_row is not None else 0
        rows = self._read(
            f"SELECT * FROM jobs{where} {order} LIMIT ? OFFSET ?",
            tuple(params + [max(1, int(limit)), max(0, int(offset))]),
        )
        return [self._row_to_job(r) for r in rows], total

    def _build_job_updates(self, fields: dict[str, Any]) -> tuple[list[str], list[Any]]:
        sets: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            if k in _JOB_JSON_FIELDS:
                col = _JOB_JSON_FIELDS[k]
                sets.append(f"{col} = ?")
                vals.append(_dumps(v) if v is not None else None)
            elif k in _JOB_SCALAR_FIELDS:
                sets.append(f"{k} = ?")
                vals.append(v)
            else:
                raise ValueError(f"Unknown job field: {k!r}")
        sets.append("updated_at = ?")
        vals.append(time.time())
        return sets, vals

    def update_job(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get_job(job_id)
        sets, vals = self._build_job_updates(fields)
        with self.transaction() as conn:
            cur = conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", tuple(vals + [job_id]))
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row is not None else None

    def update_job_with_event(
        self,
        job_id: str,
        *,
        kind: str,
        payload: dict[str, Any] | None = None,
        run_id: str | None = None,
        stage: str | None = None,
        **fields: Any,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Atomically update a job row and append a run_events record in one transaction."""
        ev_ts = time.time()
        body = payload or {}
        sets, vals = self._build_job_updates(fields) if fields else ([], [])
        with self.transaction() as conn:
            if sets:
                cur = conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", tuple(vals + [job_id]))
                if cur.rowcount == 0:
                    return None, None
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return None, None
            ev_cur = conn.execute(
                "INSERT INTO run_events (job_id, run_id, ts, kind, stage, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                (job_id, run_id, ev_ts, kind, stage, _dumps(body)),
            )
            ev_id = int(ev_cur.lastrowid)
        ev = {
            "id": ev_id,
            "job_id": job_id,
            "run_id": run_id,
            "ts": ev_ts,
            "kind": kind,
            "stage": stage,
            "payload": body,
        }
        return self._row_to_job(row), ev

    def transition_job_status(
        self,
        job_id: str,
        expected_statuses: Iterable[str],
        new_status: str,
        **extra_fields: Any,
    ) -> tuple[bool, dict[str, Any] | None]:
        expected = set(expected_statuses)
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return False, None
            if row["status"] not in expected:
                return False, self._row_to_job(row)
            fields = dict(extra_fields)
            fields["status"] = new_status
            sets, vals = self._build_job_updates(fields)
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", tuple(vals + [job_id]))
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return True, (self._row_to_job(updated) if updated is not None else None)

    def transition_job_status_with_event(
        self,
        job_id: str,
        expected_statuses: Iterable[str],
        new_status: str,
        *,
        event_kind: str = "status",
        event_payload: dict[str, Any] | None = None,
        run_id: str | None = None,
        stage: str | None = None,
        **extra_fields: Any,
    ) -> tuple[bool, dict[str, Any] | None, dict[str, Any] | None]:
        """Atomically transition job status if expected and insert a run_events record."""
        expected = set(expected_statuses)
        ev_ts = time.time()
        body = dict(event_payload or {})
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return False, None, None
            if row["status"] not in expected:
                return False, self._row_to_job(row), None
            fields = dict(extra_fields)
            fields["status"] = new_status
            sets, vals = self._build_job_updates(fields)
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", tuple(vals + [job_id]))
            ev_cur = conn.execute(
                "INSERT INTO run_events (job_id, run_id, ts, kind, stage, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                (job_id, run_id, ev_ts, event_kind, stage, _dumps(body)),
            )
            ev_id = int(ev_cur.lastrowid)
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        ev = {
            "id": ev_id,
            "job_id": job_id,
            "run_id": run_id,
            "ts": ev_ts,
            "kind": event_kind,
            "stage": stage,
            "payload": body,
        }
        return True, (self._row_to_job(updated) if updated is not None else None), ev

    def patch_job_metadata(self, job_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        with self.transaction() as conn:
            row = conn.execute("SELECT metadata_json, reminded_at FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            meta = _loads(row["metadata_json"], {})
            meta.update(patch)
            reminded_at = row["reminded_at"]
            if "reminded_at" in patch:
                reminded_at = patch["reminded_at"]
            conn.execute(
                "UPDATE jobs SET metadata_json = ?, reminded_at = ?, updated_at = ? WHERE id = ?",
                (_dumps(meta), reminded_at, time.time(), job_id),
            )
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_job(updated) if updated is not None else None

    def count_active_runs(self) -> int:
        row = self._read_one(
            "SELECT COUNT(*) FROM job_runs WHERE status IN ('provisioning', 'bootstrapping', 'running')"
        )
        return int(row[0]) if row is not None else 0

    def count_active_jobs_for_requester(self, requester_id: str, *, kind: str | None = None) -> int:
        if kind:
            row = self._read_one(
                "SELECT COUNT(*) FROM jobs WHERE requester_id = ? AND kind = ? AND status IN ('queued', 'running')",
                (requester_id, kind),
            )
        else:
            row = self._read_one(
                "SELECT COUNT(*) FROM jobs WHERE requester_id = ? AND status IN ('queued', 'running')",
                (requester_id,),
            )
        return int(row[0]) if row is not None else 0

    def create_run(self, run: dict[str, Any]) -> dict[str, Any]:
        now = float(run.get("started_at") or time.time())
        run_id = str(run.get("id") or uuid.uuid4().hex[:16])
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO job_runs (
                    id, job_id, attempt, provider, account_id, instance_id,
                    gpu_type, gpu_count, vram_gb, cloud_type, cost_per_hour,
                    estimated_cost_usd, actual_cost_usd, status, error,
                    result_json, metadata_json, started_at, ended_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    run["job_id"],
                    int(run.get("attempt", 1)),
                    run["provider"],
                    run.get("account_id"),
                    run.get("instance_id"),
                    run.get("gpu_type"),
                    int(run.get("gpu_count", 1)),
                    run.get("vram_gb"),
                    run.get("cloud_type"),
                    float(run.get("cost_per_hour", 0.0)),
                    run.get("estimated_cost_usd"),
                    run.get("actual_cost_usd"),
                    run.get("status", "provisioning"),
                    run.get("error"),
                    _dumps(run["result"]) if run.get("result") is not None else None,
                    _dumps(run.get("metadata") or {}),
                    now,
                    run.get("ended_at"),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM job_runs WHERE id = ?", (run_id,)).fetchone()
        assert row is not None
        return self._row_to_run(row)

    def update_run(self, run_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            row = self._read_one("SELECT * FROM job_runs WHERE id = ?", (run_id,))
            return self._row_to_run(row) if row is not None else None
        sets: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            if k in _RUN_JSON_FIELDS:
                sets.append(f"{_RUN_JSON_FIELDS[k]} = ?")
                vals.append(_dumps(v) if v is not None else None)
            elif k in _RUN_SCALAR_FIELDS:
                sets.append(f"{k} = ?")
                vals.append(v)
            else:
                raise ValueError(f"Unknown job_run field: {k!r}")
        sets.append("updated_at = ?")
        vals.append(time.time())
        with self.transaction() as conn:
            cur = conn.execute(f"UPDATE job_runs SET {', '.join(sets)} WHERE id = ?", tuple(vals + [run_id]))
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM job_runs WHERE id = ?", (run_id,)).fetchone()
        return self._row_to_run(row) if row is not None else None

    def list_runs(self, job_id: str) -> list[dict[str, Any]]:
        rows = self._read("SELECT * FROM job_runs WHERE job_id = ? ORDER BY attempt ASC, started_at ASC", (job_id,))
        return [self._row_to_run(r) for r in rows]

    def get_active_runs(self, job_id: str | None = None) -> list[dict[str, Any]]:
        if job_id is not None:
            rows = self._read(
                "SELECT * FROM job_runs WHERE job_id = ? AND status IN ('provisioning', 'bootstrapping', 'running') ORDER BY attempt ASC",
                (job_id,),
            )
        else:
            rows = self._read(
                "SELECT * FROM job_runs WHERE status IN ('provisioning', 'bootstrapping', 'running') ORDER BY started_at ASC"
            )
        return [self._row_to_run(r) for r in rows]

    def append_event(
        self,
        job_id: str,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        run_id: str | None = None,
        stage: str | None = None,
        ts: float | None = None,
    ) -> dict[str, Any]:
        ev_ts = time.time() if ts is None else float(ts)
        body = payload or {}
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO run_events (job_id, run_id, ts, kind, stage, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                (job_id, run_id, ev_ts, kind, stage, _dumps(body)),
            )
            ev_id = int(cur.lastrowid)
        return {
            "id": ev_id,
            "job_id": job_id,
            "run_id": run_id,
            "ts": ev_ts,
            "kind": kind,
            "stage": stage,
            "payload": body,
        }

    def list_events(self, job_id: str, *, after_id: int = 0, limit: int = 1000) -> list[dict[str, Any]]:
        rows = self._read(
            "SELECT * FROM run_events WHERE job_id = ? AND id > ? ORDER BY id ASC LIMIT ?",
            (job_id, max(0, int(after_id)), max(1, int(limit))),
        )
        return [self._row_to_event(r) for r in rows]

    def get_settings(self) -> dict[str, Any]:
        merged = dict(DEFAULT_SETTINGS)
        env_provider = (os.environ.get("DEFAULT_PROVIDER") or "").strip().lower()
        if env_provider in ("auto", "colab", "runpod"):
            merged["default_provider"] = env_provider
        env_kl_eval = _parse_env_bool("BLOCKQUANT_KL_EVAL")
        if env_kl_eval is not None:
            merged["kl_eval"] = env_kl_eval
        env_kl_split = _parse_env_bool("BLOCKQUANT_KL_SPLIT")
        if env_kl_split is not None:
            merged["kl_split"] = env_kl_split
        for row in self._read("SELECT key, value_json FROM settings"):
            merged[row["key"]] = _loads(row["value_json"], None)
        return merged

    def patch_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        with self.transaction() as conn:
            for k, v in patch.items():
                conn.execute(
                    """
                    INSERT INTO settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (k, _dumps(v), now),
                )
        return self.get_settings()

    def acquire_lease(
        self,
        lease_key: str,
        owner_id: str,
        kind: str,
        ttl_s: float,
        *,
        metadata: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> bool:
        ts = time.time() if now is None else float(now)
        expires_at = ts + float(ttl_s)
        with self.transaction() as conn:
            conn.execute("DELETE FROM leases WHERE lease_key = ? AND expires_at <= ?", (lease_key, ts))
            row = conn.execute("SELECT owner_id FROM leases WHERE lease_key = ?", (lease_key,)).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO leases (lease_key, owner_id, kind, expires_at, acquired_at, updated_at, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (lease_key, owner_id, kind, expires_at, ts, ts, _dumps(metadata or {})),
                )
                return True
            if row["owner_id"] == owner_id:
                conn.execute(
                    "UPDATE leases SET expires_at = ?, updated_at = ?, metadata_json = ? WHERE lease_key = ?",
                    (expires_at, ts, _dumps(metadata or {}), lease_key),
                )
                return True
            return False

    def renew_lease(
        self,
        lease_key: str,
        owner_id: str,
        ttl_s: float,
        *,
        now: float | None = None,
    ) -> bool:
        ts = time.time() if now is None else float(now)
        expires_at = ts + float(ttl_s)
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE leases SET expires_at = ?, updated_at = ? WHERE lease_key = ? AND owner_id = ? AND expires_at > ?",
                (expires_at, ts, lease_key, owner_id, ts),
            )
            return cur.rowcount == 1

    def release_lease(self, lease_key: str, owner_id: str | None = None) -> bool:
        with self.transaction() as conn:
            if owner_id is not None:
                cur = conn.execute(
                    "DELETE FROM leases WHERE lease_key = ? AND owner_id = ?",
                    (lease_key, owner_id),
                )
            else:
                cur = conn.execute("DELETE FROM leases WHERE lease_key = ?", (lease_key,))
            return cur.rowcount > 0

    def get_lease(self, lease_key: str, *, now: float | None = None) -> dict[str, Any] | None:
        ts = time.time() if now is None else float(now)
        row = self._read_one(
            "SELECT * FROM leases WHERE lease_key = ? AND expires_at > ?",
            (lease_key, ts),
        )
        return self._row_to_lease(row) if row is not None else None

    def purge_expired_leases(self, *, now: float | None = None) -> int:
        ts = time.time() if now is None else float(now)
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM leases WHERE expires_at <= ?", (ts,))
            return cur.rowcount

    def reconcile_orphaned_jobs(
        self,
        *,
        now: float | None = None,
        reason: str = "Control plane restarted while job was active",
    ) -> dict[str, Any]:
        """Mark queued/running jobs and active runs orphaned by a prior process restart as interrupted."""
        ts = time.time() if now is None else float(now)
        reconciled_job_ids: list[str] = []
        reconciled_run_ids: list[str] = []
        released_leases = 0

        with self.transaction() as conn:
            orphan_jobs = conn.execute(
                "SELECT id, kind, requester_id FROM jobs WHERE status IN ('queued', 'running') ORDER BY created_at ASC"
            ).fetchall()
            orphan_job_ids = {str(r["id"]) for r in orphan_jobs}

            active_runs = conn.execute(
                "SELECT id, job_id FROM job_runs WHERE status IN ('provisioning', 'bootstrapping', 'running')"
            ).fetchall()
            orphan_run_ids = {str(r["id"]) for r in active_runs}
            for r in active_runs:
                reconciled_run_ids.append(str(r["id"]))

            if orphan_run_ids:
                conn.execute(
                    """
                    UPDATE job_runs
                    SET status = 'failed',
                        ended_at = COALESCE(ended_at, ?),
                        error = COALESCE(error, ?),
                        updated_at = ?
                    WHERE status IN ('provisioning', 'bootstrapping', 'running')
                    """,
                    (ts, reason, ts),
                )

            all_job_run_ids: set[str] = set(orphan_run_ids)
            if orphan_job_ids:
                placeholders = ",".join("?" for _ in orphan_job_ids)
                for rr in conn.execute(
                    f"SELECT id FROM job_runs WHERE job_id IN ({placeholders})",
                    tuple(orphan_job_ids),
                ).fetchall():
                    all_job_run_ids.add(str(rr["id"]))

            ev_body = _dumps({"status": "interrupted", "error": reason})
            for row in orphan_jobs:
                jid = str(row["id"])
                reconciled_job_ids.append(jid)
                conn.execute(
                    "UPDATE jobs SET status = 'interrupted', error = ?, updated_at = ? WHERE id = ?",
                    (reason, ts, jid),
                )
                conn.execute(
                    "INSERT INTO run_events (job_id, run_id, ts, kind, stage, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                    (jid, None, ts, "status", "interrupted", ev_body),
                )
                if row["kind"] == "catbench":
                    cur = conn.execute(
                        "DELETE FROM leases WHERE lease_key = 'catbench:global' AND owner_id = ?",
                        (jid,),
                    )
                    released_leases += cur.rowcount
                req_id = str(row["requester_id"] or "")
                if req_id:
                    cur = conn.execute(
                        "DELETE FROM leases WHERE lease_key = ? AND owner_id = ?",
                        (f"quanter:{req_id}", jid),
                    )
                    released_leases += cur.rowcount

            # Release any colab:account:* or other leases owned by reconciled jobs/runs.
            orphan_owners = orphan_job_ids | all_job_run_ids
            if orphan_owners or orphan_job_ids:
                lease_rows = conn.execute("SELECT lease_key, owner_id, metadata_json FROM leases").fetchall()
                keys_to_delete: list[str] = []
                for lr in lease_rows:
                    lkey = str(lr["lease_key"])
                    lowner = str(lr["owner_id"] or "")
                    if lowner in orphan_owners:
                        keys_to_delete.append(lkey)
                        continue
                    if lkey.startswith("colab:account:"):
                        meta = _loads(lr["metadata_json"], {})
                        if isinstance(meta, dict) and str(meta.get("job_id") or "") in orphan_job_ids:
                            keys_to_delete.append(lkey)
                for lkey in keys_to_delete:
                    cur = conn.execute("DELETE FROM leases WHERE lease_key = ?", (lkey,))
                    released_leases += cur.rowcount

            expired_cur = conn.execute("DELETE FROM leases WHERE expires_at <= ?", (ts,))
            released_leases += expired_cur.rowcount

            # Sync provider_accounts.active_count to remaining live colab leases.
            live_colab_rows = conn.execute(
                "SELECT lease_key, metadata_json FROM leases WHERE kind = 'colab_account' AND expires_at > ?",
                (ts,),
            ).fetchall()
            live_counts: dict[str, int] = {}
            for lr in live_colab_rows:
                meta = _loads(lr["metadata_json"], {})
                acc_id = str(meta.get("account_id") or "") if isinstance(meta, dict) else ""
                if not acc_id:
                    parts = str(lr["lease_key"] or "").split(":")
                    if len(parts) >= 4 and parts[0] == "colab" and parts[1] == "account":
                        acc_id = parts[2]
                if acc_id:
                    live_counts[acc_id] = live_counts.get(acc_id, 0) + 1
            for acc in conn.execute("SELECT id, active_count FROM provider_accounts WHERE provider = 'colab'").fetchall():
                acc_id = str(acc["id"])
                desired = live_counts.get(acc_id, 0)
                if int(acc["active_count"] or 0) != desired:
                    conn.execute(
                        "UPDATE provider_accounts SET active_count = ?, updated_at = ? WHERE id = ?",
                        (desired, ts, acc_id),
                    )

        return {
            "jobs": reconciled_job_ids,
            "runs": reconciled_run_ids,
            "released_leases": released_leases,
        }

    def consume_lease(
        self,
        lease_key: str,
        *,
        kind: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        ts = time.time() if now is None else float(now)
        with self.transaction() as conn:
            if kind is not None:
                conn.execute("DELETE FROM leases WHERE kind = ? AND expires_at <= ?", (kind, ts))
                row = conn.execute(
                    "SELECT * FROM leases WHERE lease_key = ? AND kind = ? AND expires_at > ?",
                    (lease_key, kind, ts),
                ).fetchone()
            else:
                conn.execute("DELETE FROM leases WHERE lease_key = ? AND expires_at <= ?", (lease_key, ts))
                row = conn.execute(
                    "SELECT * FROM leases WHERE lease_key = ? AND expires_at > ?",
                    (lease_key, ts),
                ).fetchone()
            if row is None:
                return None
            conn.execute("DELETE FROM leases WHERE lease_key = ?", (lease_key,))
        return self._row_to_lease(row)


    def upsert_provider_account(self, account: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        acc_id = str(account.get("id") or uuid.uuid4().hex[:16])
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO provider_accounts (
                    id, provider, label, email, tier, encrypted_credentials,
                    token_expires_at, cu_balance, cu_burn_rate, max_concurrency,
                    active_count, cooldown_until, disabled, last_error,
                    last_checked_at, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    provider = excluded.provider,
                    label = excluded.label,
                    email = excluded.email,
                    tier = excluded.tier,
                    encrypted_credentials = excluded.encrypted_credentials,
                    token_expires_at = excluded.token_expires_at,
                    cu_balance = excluded.cu_balance,
                    cu_burn_rate = excluded.cu_burn_rate,
                    max_concurrency = excluded.max_concurrency,
                    active_count = excluded.active_count,
                    cooldown_until = excluded.cooldown_until,
                    disabled = excluded.disabled,
                    last_error = excluded.last_error,
                    last_checked_at = excluded.last_checked_at,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    acc_id,
                    account["provider"],
                    account["label"],
                    account.get("email"),
                    account.get("tier", "unknown"),
                    account["encrypted_credentials"],
                    account.get("token_expires_at"),
                    account.get("cu_balance"),
                    account.get("cu_burn_rate"),
                    int(account.get("max_concurrency", 1)),
                    int(account.get("active_count", 0)),
                    account.get("cooldown_until"),
                    1 if account.get("disabled") else 0,
                    account.get("last_error"),
                    account.get("last_checked_at"),
                    _dumps(account.get("metadata") or {}),
                    float(account.get("created_at") or now),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM provider_accounts WHERE id = ?", (acc_id,)).fetchone()
        assert row is not None
        return self._row_to_account(row)

    def list_provider_accounts(
        self,
        provider: str | None = None,
        *,
        include_disabled: bool = False,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if provider:
            clauses.append("provider = ?")
            params.append(provider)
        if not include_disabled:
            clauses.append("disabled = 0")
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._read(
            f"SELECT * FROM provider_accounts{where} ORDER BY created_at ASC",
            tuple(params),
        )
        return [self._row_to_account(r) for r in rows]

    def get_provider_account(self, account_id: str) -> dict[str, Any] | None:
        row = self._read_one("SELECT * FROM provider_accounts WHERE id = ?", (account_id,))
        return self._row_to_account(row) if row is not None else None

    def update_provider_account(self, account_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get_provider_account(account_id)
        sets: list[str] = []
        params: list[Any] = []
        for k, v in fields.items():
            if k in _ACCOUNT_JSON_FIELDS:
                sets.append(f"{_ACCOUNT_JSON_FIELDS[k]} = ?")
                params.append(_dumps(v))
            elif k in _ACCOUNT_SCALAR_FIELDS:
                sets.append(f"{k} = ?")
                if k == "disabled":
                    params.append(1 if v else 0)
                elif k in ("max_concurrency", "active_count") and v is not None:
                    params.append(max(0, int(v)))
                else:
                    params.append(v)
            else:
                raise ValueError(f"Unknown provider_account update field: {k!r}")
        sets.append("updated_at = ?")
        params.append(time.time())
        params.append(account_id)
        with self.transaction() as conn:
            cur = conn.execute(
                f"UPDATE provider_accounts SET {', '.join(sets)} WHERE id = ?",
                tuple(params),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM provider_accounts WHERE id = ?", (account_id,)).fetchone()
        return self._row_to_account(row) if row is not None else None

    def delete_provider_account(self, account_id: str) -> bool:
        lease_prefix = f"colab:account:{account_id}:"
        with self.transaction() as conn:
            conn.execute(
                "DELETE FROM leases WHERE kind = 'colab_account' AND substr(lease_key, 1, ?) = ?",
                (len(lease_prefix), lease_prefix),
            )
            cur = conn.execute("DELETE FROM provider_accounts WHERE id = ?", (account_id,))
            return cur.rowcount > 0

