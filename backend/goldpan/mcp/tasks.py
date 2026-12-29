"""Multi-process durable SQLite WAL async task store and background runner (Tier 2)."""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..core.paths import resolve_default_tasks_db
from .protocol import RequestCancelledError

logger = logging.getLogger(__name__)

DEFAULT_TASK_TTL_MS = 3_600_000  # 1 hour
DEFAULT_TASK_MAX_PENDING = 32
DEFAULT_TASK_MAX_RESULT_BYTES = 2 * 1024 * 1024  # 2 MiB
DEFAULT_TASK_HEARTBEAT_S = 5.0
DEFAULT_TASK_STALE_S = 30.0
DEFAULT_TASK_HISTORY_MAX = 500
DEFAULT_TASK_POLL_S = 0.25
DEFAULT_POLL_INTERVAL_MS = 1000
_PROGRESS_WRITE_MIN_INTERVAL_S = 0.25

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
ACTIVE_STATUSES = frozenset({"queued", "running"})


class TaskQueueFullError(RuntimeError):
    """Raised when the pending background task queue reaches its configured cap."""


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, minimum: float = 0.05) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


class TaskProgressAdapter:
    """Progress & cancellation bridge for background tasks (cross-process safe)."""

    def __init__(
        self,
        manager: TaskManager,
        task_id: str,
        cancel_event: threading.Event,
        sink: Callable[[str, dict[str, Any]], None] | None = None,
        progress_token: str | int | None = None,
    ) -> None:
        self._manager = manager
        self._task_id = task_id
        self._cancel_event = cancel_event
        self._sink = sink
        self._progress_token = progress_token
        self._last_write_ts = 0.0
        self._last_progress = 0.0
        self._lock = threading.Lock()

    def check_cancelled(self) -> None:
        if self._cancel_event.is_set() or self._manager.is_cancel_requested(
            self._task_id
        ):
            self._cancel_event.set()
            raise RequestCancelledError("Task cancelled.")

    def __call__(
        self,
        progress: float,
        total: float | None = None,
        message: str | None = None,
    ) -> None:
        self.check_cancelled()
        now = time.monotonic()
        with self._lock:
            val = float(progress)
            if val <= self._last_progress:
                val = self._last_progress + 1e-6
            self._last_progress = val
            should_write = (now - self._last_write_ts) >= _PROGRESS_WRITE_MIN_INTERVAL_S
            if should_write:
                self._last_write_ts = now
            sink = self._sink
            token = self._progress_token

        if should_write:
            self._manager._update_progress(self._task_id, val, total, message)

        if sink is not None and token is not None:
            params: dict[str, Any] = {
                "progressToken": token,
                "progress": val,
            }
            if total is not None:
                params["total"] = float(total)
            if message is not None:
                params["message"] = str(message)
            try:
                sink("notifications/progress", params)
            except Exception:
                return


class TaskManager:
    """Durable SQLite WAL task store & executor safe across concurrent sibling processes."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        persist_directory: str | Path | None = None,
        max_workers: int | None = None,
        max_pending: int | None = None,
        ttl_ms: int | None = None,
        max_result_bytes: int | None = None,
        heartbeat_s: float | None = None,
        stale_s: float | None = None,
        poll_s: float | None = None,
        history_max: int | None = None,
    ) -> None:
        resolved_db = (
            Path(db_path)
            if db_path is not None
            else resolve_default_tasks_db(persist_directory)
        )
        self.db_path = resolved_db
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.spill_dir = self.db_path.parent / "task_results"

        default_workers = min(4, max(2, os.cpu_count() or 2))
        self.max_workers = max(
            1,
            max_workers
            if max_workers is not None
            else _env_int("GOLDPAN_TASK_WORKERS", default_workers),
        )
        self.max_pending = max(
            1,
            max_pending
            if max_pending is not None
            else _env_int("GOLDPAN_TASK_MAX_PENDING", DEFAULT_TASK_MAX_PENDING),
        )
        self.default_ttl_ms = max(
            1000,
            ttl_ms
            if ttl_ms is not None
            else _env_int("GOLDPAN_TASK_TTL_MS", DEFAULT_TASK_TTL_MS, minimum=1000),
        )
        self.max_result_bytes = max(
            512,
            max_result_bytes
            if max_result_bytes is not None
            else _env_int(
                "GOLDPAN_TASK_MAX_RESULT_BYTES",
                DEFAULT_TASK_MAX_RESULT_BYTES,
                minimum=512,
            ),
        )
        self.heartbeat_s = (
            float(heartbeat_s)
            if heartbeat_s is not None
            else _env_float("GOLDPAN_TASK_HEARTBEAT_S", DEFAULT_TASK_HEARTBEAT_S)
        )
        self.stale_s = (
            float(stale_s)
            if stale_s is not None
            else _env_float("GOLDPAN_TASK_STALE_S", DEFAULT_TASK_STALE_S)
        )
        self.poll_s = (
            float(poll_s)
            if poll_s is not None
            else _env_float("GOLDPAN_TASK_POLL_S", DEFAULT_TASK_POLL_S)
        )
        self.history_max = max(
            1,
            history_max
            if history_max is not None
            else _env_int("GOLDPAN_TASK_HISTORY_MAX", DEFAULT_TASK_HISTORY_MAX),
        )

        self.instance_id = uuid.uuid4().hex
        # Leaf-only lock: never held across tool execution, DB polling, or notification sinks.
        self._lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._done_events: dict[str, threading.Event] = {}
        self._active_local_count = 0
        self._closed = False
        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers, thread_name_prefix="goldpan-task"
        )

        self._init_db()
        self.recover_stale_tasks()
        self._prune_tasks()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    owner_scope TEXT NOT NULL DEFAULT 'default',
                    instance_id TEXT NOT NULL,
                    heartbeat_at REAL NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('queued','running','completed','failed','cancelled')),
                    progress REAL NOT NULL DEFAULT 0.0,
                    total REAL,
                    status_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    ttl_ms INTEGER NOT NULL DEFAULT 3600000,
                    expires_at REAL NOT NULL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT,
                    error_json TEXT,
                    result_truncated INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_tasks_status_expires ON tasks(status, expires_at);
                CREATE INDEX IF NOT EXISTS idx_tasks_status_heartbeat ON tasks(status, heartbeat_at);
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _ensure_heartbeat_started(self) -> None:
        with self._lock:
            if self._closed or (
                self._heartbeat_thread is not None and self._heartbeat_thread.is_alive()
            ):
                return
            t = threading.Thread(
                target=self._heartbeat_loop,
                name=f"goldpan-task-hb-{self.instance_id[:8]}",
                daemon=True,
            )
            self._heartbeat_thread = t
            t.start()

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self.heartbeat_s):
            if self._closed:
                break
            now = time.time()
            iso = _utc_iso_now()
            try:
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        UPDATE tasks
                        SET heartbeat_at = ?, updated_at = ?
                        WHERE instance_id = ? AND status IN ('queued', 'running')
                        """,
                        (now, iso, self.instance_id),
                    )
                    conn.commit()
                finally:
                    conn.close()
            except Exception as exc:
                logger.warning("[TaskManager] Heartbeat update warning: %s", exc)

    def recover_stale_tasks(self) -> int:
        """Fail ONLY active rows whose owning process heartbeat exceeded ``stale_s``."""
        now = time.time()
        cutoff = now - self.stale_s
        iso = _utc_iso_now()
        err_json = json.dumps(
            {
                "code": "TASK_INTERRUPTED",
                "message": "Owning process stopped before task completed",
            },
            ensure_ascii=False,
        )
        recovered_ids: list[str] = []
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                SELECT task_id FROM tasks
                WHERE status IN ('queued', 'running') AND heartbeat_at < ?
                """,
                (cutoff,),
            )
            recovered_ids = [str(r["task_id"]) for r in cur.fetchall()]
            if recovered_ids:
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'failed',
                        error_json = ?,
                        status_message = 'Owning process stopped before task completed',
                        updated_at = ?
                    WHERE status IN ('queued', 'running') AND heartbeat_at < ?
                    """,
                    (err_json, iso, cutoff),
                )
                conn.commit()
        finally:
            conn.close()

        if recovered_ids:
            with self._lock:
                for tid in recovered_ids:
                    ev = self._done_events.get(tid)
                    if ev is not None:
                        ev.set()
        return len(recovered_ids)

    def _remove_spill_file(self, task_id: str) -> None:
        spill_path = self.spill_dir / f"{task_id}.json"
        if spill_path.exists():
            with contextlib.suppress(OSError):
                spill_path.unlink()

    def _prune_conn(self, conn: sqlite3.Connection, now: float) -> list[str]:
        removed_ids: list[str] = []
        cur = conn.execute(
            """
            SELECT task_id FROM tasks
            WHERE expires_at < ? AND status IN ('completed', 'failed', 'cancelled')
            """,
            (now,),
        )
        expired_ids = [str(r["task_id"]) for r in cur.fetchall()]
        if expired_ids:
            placeholders = ",".join("?" for _ in expired_ids)
            conn.execute(
                f"DELETE FROM tasks WHERE task_id IN ({placeholders})",
                expired_ids,
            )
            removed_ids.extend(expired_ids)

        cur = conn.execute(
            """
            SELECT task_id FROM tasks
            WHERE status IN ('completed', 'failed', 'cancelled')
            ORDER BY updated_at DESC, created_at DESC, rowid DESC
            LIMIT -1 OFFSET ?
            """,
            (self.history_max,),
        )
        overflow_ids = [str(r["task_id"]) for r in cur.fetchall()]
        if overflow_ids:
            placeholders = ",".join("?" for _ in overflow_ids)
            conn.execute(
                f"DELETE FROM tasks WHERE task_id IN ({placeholders})",
                overflow_ids,
            )
            removed_ids.extend(overflow_ids)
        return removed_ids

    def _prune_tasks(self) -> None:
        now = time.time()
        removed_ids: list[str] = []
        conn = self._connect()
        try:
            removed_ids = self._prune_conn(conn, now)
            if removed_ids:
                conn.commit()
        except Exception as exc:
            logger.warning("[TaskManager] Prune warning: %s", exc)
        finally:
            conn.close()

        for tid in removed_ids:
            self._remove_spill_file(tid)

    def _update_progress(
        self,
        task_id: str,
        progress: float,
        total: float | None,
        message: str | None,
    ) -> None:
        now = time.time()
        iso = _utc_iso_now()
        try:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE tasks
                    SET progress = ?, total = ?, status_message = ?, heartbeat_at = ?, updated_at = ?
                    WHERE task_id = ? AND status IN ('queued', 'running')
                    """,
                    (float(progress), total, message, now, iso, task_id),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception:
            pass

    def is_cancel_requested(self, task_id: str) -> bool:
        try:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT cancel_requested FROM tasks WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                return bool(row and int(row["cancel_requested"]) != 0)
            finally:
                conn.close()
        except Exception:
            return False

    def _serialize_result(self, task_id: str, result: dict[str, Any]) -> tuple[str, int]:
        raw = json.dumps(result, ensure_ascii=False)
        raw_bytes = raw.encode("utf-8")
        if len(raw_bytes) <= self.max_result_bytes:
            return raw, 0

        self.spill_dir.mkdir(parents=True, exist_ok=True)
        spill_path = self.spill_dir / f"{task_id}.json"
        spill_path.write_text(raw, encoding="utf-8")
        summary_payload = {
            "truncated": True,
            "result_file": str(spill_path),
            "total_bytes": len(raw_bytes),
            "max_inline_bytes": self.max_result_bytes,
            "message": (
                f"Task result ({len(raw_bytes)} bytes) exceeded inline cap "
                f"({self.max_result_bytes} bytes) and was written to {spill_path}."
            ),
        }
        truncated_envelope: dict[str, Any] = {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(summary_payload, ensure_ascii=False, indent=2),
                }
            ],
            "structuredContent": summary_payload,
            "isError": bool(result.get("isError", False)),
        }
        return json.dumps(truncated_envelope, ensure_ascii=False), 1

    def submit_task(
        self,
        tool_name: str,
        fn: Callable[[TaskProgressAdapter], dict[str, Any]],
        *,
        owner_scope: str = "default",
        ttl_ms: int | None = None,
        sink: Callable[[str, dict[str, Any]], None] | None = None,
        progress_token: str | int | None = None,
    ) -> dict[str, Any]:
        """Persist a queued task and schedule execution on the bounded ThreadPoolExecutor."""
        if self._closed:
            raise RuntimeError("TaskManager is closed.")

        effective_ttl_ms = (
            max(1000, int(ttl_ms)) if ttl_ms is not None else self.default_ttl_ms
        )
        task_id = uuid.uuid4().hex
        now = time.time()
        iso = _utc_iso_now()
        expires_at = now + (effective_ttl_ms / 1000.0)

        with self._lock:
            if self._active_local_count >= self.max_pending:
                raise TaskQueueFullError(
                    f"Async task queue is full ({self.max_pending} pending/running tasks)."
                )
            cancel_event = threading.Event()
            done_event = threading.Event()
            self._cancel_events[task_id] = cancel_event
            self._done_events[task_id] = done_event
            self._active_local_count += 1

        try:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO tasks (
                        task_id, tool_name, owner_scope, instance_id, heartbeat_at,
                        status, progress, total, status_message,
                        created_at, updated_at, ttl_ms, expires_at,
                        cancel_requested, result_json, error_json, result_truncated
                    ) VALUES (?, ?, ?, ?, ?, 'queued', 0.0, NULL, 'Queued', ?, ?, ?, ?, 0, NULL, NULL, 0)
                    """,
                    (
                        task_id,
                        tool_name,
                        owner_scope,
                        self.instance_id,
                        now,
                        iso,
                        iso,
                        effective_ttl_ms,
                        expires_at,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception:
            with self._lock:
                self._cancel_events.pop(task_id, None)
                self._done_events.pop(task_id, None)
                self._active_local_count = max(0, self._active_local_count - 1)
            raise

        self._ensure_heartbeat_started()
        adapter = TaskProgressAdapter(
            self,
            task_id,
            cancel_event,
            sink=sink,
            progress_token=progress_token,
        )

        def _worker() -> None:
            now_start = time.time()
            iso_start = _utc_iso_now()
            pruned_ids: list[str] = []
            try:
                if cancel_event.is_set() or self.is_cancel_requested(task_id):
                    raise RequestCancelledError("Task cancelled before execution.")

                conn = self._connect()
                try:
                    conn.execute(
                        """
                        UPDATE tasks
                        SET status = 'running', status_message = 'Running',
                            heartbeat_at = ?, updated_at = ?
                        WHERE task_id = ? AND status = 'queued'
                        """,
                        (now_start, iso_start, task_id),
                    )
                    conn.commit()
                finally:
                    conn.close()

                res = fn(adapter)
                if cancel_event.is_set() or self.is_cancel_requested(task_id):
                    raise RequestCancelledError("Task cancelled.")

                res_json, truncated = self._serialize_result(task_id, res)
                msg = (
                    "Completed with tool error"
                    if isinstance(res, dict) and res.get("isError")
                    else "Completed"
                )
                now_done = time.time()
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        UPDATE tasks
                        SET status = 'completed', result_json = ?, result_truncated = ?,
                            status_message = ?, heartbeat_at = ?, updated_at = ?
                        WHERE task_id = ?
                        """,
                        (
                            res_json,
                            truncated,
                            msg,
                            now_done,
                            _utc_iso_now(),
                            task_id,
                        ),
                    )
                    pruned_ids = self._prune_conn(conn, now_done)
                    conn.commit()
                finally:
                    conn.close()
            except RequestCancelledError:
                now_done = time.time()
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        UPDATE tasks
                        SET status = 'cancelled', status_message = 'Cancelled',
                            heartbeat_at = ?, updated_at = ?
                        WHERE task_id = ?
                        """,
                        (now_done, _utc_iso_now(), task_id),
                    )
                    pruned_ids = self._prune_conn(conn, now_done)
                    conn.commit()
                finally:
                    conn.close()
            except Exception as exc:
                err_payload = json.dumps(
                    {"code": type(exc).__name__, "message": str(exc)},
                    ensure_ascii=False,
                )
                now_done = time.time()
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        UPDATE tasks
                        SET status = 'failed', error_json = ?,
                            status_message = ?, heartbeat_at = ?, updated_at = ?
                        WHERE task_id = ?
                        """,
                        (
                            err_payload,
                            str(exc)[:300],
                            now_done,
                            _utc_iso_now(),
                            task_id,
                        ),
                    )
                    pruned_ids = self._prune_conn(conn, now_done)
                    conn.commit()
                finally:
                    conn.close()
            finally:
                for tid in pruned_ids:
                    self._remove_spill_file(tid)
                with self._lock:
                    self._cancel_events.pop(task_id, None)
                    ev = self._done_events.pop(task_id, None)
                    self._active_local_count = max(0, self._active_local_count - 1)
                    if ev is not None:
                        ev.set()

        initial_task = self.get_task(task_id, owner_scope=owner_scope)
        try:
            self._executor.submit(_worker)
        except Exception:
            with self._lock:
                self._cancel_events.pop(task_id, None)
                ev = self._done_events.pop(task_id, None)
                self._active_local_count = max(0, self._active_local_count - 1)
                if ev is not None:
                    ev.set()
            raise

        return initial_task

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        result_obj = (
            json.loads(row["result_json"]) if row["result_json"] is not None else None
        )
        error_obj = (
            json.loads(row["error_json"]) if row["error_json"] is not None else None
        )
        return {
            "task_id": str(row["task_id"]),
            "tool_name": str(row["tool_name"]),
            "owner_scope": str(row["owner_scope"]),
            "instance_id": str(row["instance_id"]),
            "heartbeat_at": float(row["heartbeat_at"]),
            "status": str(row["status"]),
            "progress": float(row["progress"]),
            "total": float(row["total"]) if row["total"] is not None else None,
            "status_message": row["status_message"],
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
            "ttl_ms": int(row["ttl_ms"]),
            "expires_at": float(row["expires_at"]),
            "cancel_requested": bool(row["cancel_requested"]),
            "result": result_obj,
            "error": error_obj,
            "result_truncated": bool(row["result_truncated"]),
        }

    def get_task(self, task_id: str, *, owner_scope: str = "default") -> dict[str, Any]:
        self.recover_stale_tasks()
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ? AND owner_scope = ?",
                (task_id, owner_scope),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            raise LookupError(f"Task not found: {task_id}")
        return self._row_to_dict(row)

    def list_tasks(
        self,
        *,
        owner_scope: str = "default",
        cursor: str | None = None,
        limit: int = 50,
    ) -> tuple[list[dict[str, Any]], str | None]:
        self.recover_stale_tasks()
        page_size = max(1, min(200, int(limit)))
        offset = 0
        if cursor:
            try:
                decoded = base64.urlsafe_b64decode(cursor.encode("ascii")).decode(
                    "utf-8"
                )
                offset = max(0, int(decoded))
            except Exception as exc:
                raise ValueError(f"Invalid pagination cursor: {cursor!r}") from exc

        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM tasks
                WHERE owner_scope = ?
                ORDER BY created_at DESC, task_id DESC
                LIMIT ? OFFSET ?
                """,
                (owner_scope, page_size + 1, offset),
            ).fetchall()
        finally:
            conn.close()

        has_more = len(rows) > page_size
        page_rows = rows[:page_size]
        next_cursor = (
            base64.urlsafe_b64encode(str(offset + page_size).encode("utf-8")).decode(
                "ascii"
            )
            if has_more
            else None
        )
        return [self._row_to_dict(r) for r in page_rows], next_cursor

    def cancel_task(
        self, task_id: str, *, owner_scope: str = "default"
    ) -> dict[str, Any]:
        task = self.get_task(task_id, owner_scope=owner_scope)
        if task["status"] in TERMINAL_STATUSES:
            return task

        iso = _utc_iso_now()
        conn = self._connect()
        try:
            if task["status"] == "queued":
                conn.execute(
                    """
                    UPDATE tasks
                    SET cancel_requested = 1, status = 'cancelled',
                        status_message = 'Cancelled', updated_at = ?
                    WHERE task_id = ? AND owner_scope = ? AND status = 'queued'
                    """,
                    (iso, task_id, owner_scope),
                )
            else:
                conn.execute(
                    """
                    UPDATE tasks
                    SET cancel_requested = 1, status_message = 'Cancellation requested',
                        updated_at = ?
                    WHERE task_id = ? AND owner_scope = ? AND status IN ('queued', 'running')
                    """,
                    (iso, task_id, owner_scope),
                )
            conn.commit()
        finally:
            conn.close()

        with self._lock:
            ev = self._cancel_events.get(task_id)
            if ev is not None:
                ev.set()

        return self.get_task(task_id, owner_scope=owner_scope)

    def to_mcp_task(self, task: dict[str, Any]) -> dict[str, Any]:
        """Format internal task record as MCP 2025-11-25 ``Task`` object."""
        raw_status = task["status"]
        mcp_status = "working" if raw_status in ACTIVE_STATUSES else raw_status
        obj: dict[str, Any] = {
            "taskId": task["task_id"],
            "status": mcp_status,
            "createdAt": task["created_at"],
            "lastUpdatedAt": task["updated_at"],
            "ttl": task["ttl_ms"],
            "pollInterval": DEFAULT_POLL_INTERVAL_MS,
        }
        if task.get("status_message") is not None:
            obj["statusMessage"] = str(task["status_message"])
        return obj

    def to_status_payload(
        self, task: dict[str, Any], *, include_result: bool = True
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task_id": task["task_id"],
            "tool_name": task["tool_name"],
            "status": task["status"],
            "progress": task["progress"],
            "total": task["total"],
            "status_message": task.get("status_message"),
            "created_at": task["created_at"],
            "updated_at": task["updated_at"],
            "ttl_ms": task["ttl_ms"],
            "cancel_requested": task["cancel_requested"],
            "result_truncated": task["result_truncated"],
            "error": task["error"],
        }
        if include_result and task["status"] == "completed":
            payload["result"] = task["result"]
        return payload

    async def wait_for_terminal(
        self,
        task_id: str,
        *,
        owner_scope: str = "default",
        max_wait_s: float | None = None,
        on_keepalive: Callable[[], Awaitable[None]] | None = None,
        keepalive_interval_s: float = 15.0,
    ) -> dict[str, Any]:
        """Await task terminal state OUTSIDE ThreadPoolExecutor / CapacityLimiter.

        Local tasks wait on in-memory completion events (short async poll);
        cross-process tasks poll SQLite WAL at ``poll_s`` while running stale recovery.
        """
        import anyio

        task = self.get_task(task_id, owner_scope=owner_scope)
        if task["status"] in TERMINAL_STATUSES:
            return task

        started = time.monotonic()
        last_keepalive = started
        ttl_remaining = max(0.0, task["expires_at"] - time.time())
        deadline = (
            started + min(ttl_remaining, max_wait_s)
            if max_wait_s is not None
            else started + ttl_remaining
        )
        is_local = task["instance_id"] == self.instance_id
        sleep_step = min(0.05, self.poll_s) if is_local else self.poll_s

        while True:
            if is_local:
                with self._lock:
                    done_ev = self._done_events.get(task_id)
                if done_ev is None or done_ev.is_set():
                    task = self.get_task(task_id, owner_scope=owner_scope)
                    if task["status"] in TERMINAL_STATUSES:
                        return task
            else:
                task = self.get_task(task_id, owner_scope=owner_scope)
                if task["status"] in TERMINAL_STATUSES:
                    return task

            now_mono = time.monotonic()
            if now_mono >= deadline:
                return task

            if (
                on_keepalive is not None
                and (now_mono - last_keepalive) >= keepalive_interval_s
            ):
                await on_keepalive()
                last_keepalive = now_mono

            remaining = max(0.01, min(sleep_step, deadline - now_mono))
            await anyio.sleep(remaining)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._stop_event.set()
            for ev in self._cancel_events.values():
                ev.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
