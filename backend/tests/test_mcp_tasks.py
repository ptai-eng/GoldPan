"""Tests for multi-process durable SQLite WAL async tasks & cancellation (Layer 2)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from goldpan.mcp.protocol import RequestCancelledError
from goldpan.mcp.schemas import get_tool_definitions
from goldpan.mcp.server import GoldPanMCPServer
from goldpan.mcp.tasks import TaskManager, TaskQueueFullError
from goldpan.ocr.pdf_scanner import render_all_pdf_pages


def _wait_terminal(tm: TaskManager, task_id: str, *, owner_scope: str = "default", timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        t = tm.get_task(task_id, owner_scope=owner_scope)
        if t["status"] in ("completed", "failed", "cancelled"):
            return t
        time.sleep(0.05)
    raise AssertionError(f"Task {task_id} did not reach terminal state within {timeout_s}s")


def test_two_task_managers_share_db_heartbeat_cancel_and_stale_recovery(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "goldpan_tasks.db"
    tm1 = TaskManager(db_path=db_path, heartbeat_s=0.1, stale_s=0.8, poll_s=0.05)
    tm2 = TaskManager(db_path=db_path, heartbeat_s=0.1, stale_s=0.8, poll_s=0.05)
    release = threading.Event()
    started = threading.Event()

    try:
        # 1. Task owned by tm1 survives tm2 startup recovery because heartbeat is fresh
        def _long_job(adapter: Any) -> dict[str, Any]:
            started.set()
            for i in range(100):
                adapter.check_cancelled()
                if release.wait(0.05):
                    break
                adapter(float(i + 1), 100.0, f"step {i + 1}")
            return {
                "content": [{"type": "text", "text": '{"ok": true}'}],
                "structuredContent": {"ok": True},
                "isError": False,
            }

        row = tm1.submit_task("goldpan_scan_repo", _long_job, owner_scope="scope-a")
        assert started.wait(2.0)

        # Wait past stale window? No — heartbeat keeps updating every 0.1s!
        time.sleep(0.95)
        assert tm2.recover_stale_tasks() == 0
        seen_by_tm2 = tm2.get_task(row["task_id"], owner_scope="scope-a")
        assert seen_by_tm2["status"] in ("queued", "running")

        # 2. Owner-scope isolation
        with pytest.raises(LookupError):
            tm2.get_task(row["task_id"], owner_scope="scope-b")

        # 3. Cross-process cancel via tm2 stops tm1 job cleanly
        tm2.cancel_task(row["task_id"], owner_scope="scope-a")
        final = asyncio.run(
            tm2.wait_for_terminal(row["task_id"], owner_scope="scope-a", max_wait_s=3.0)
        )
        assert final["status"] == "cancelled"

        # 4. Cross-process wait_for_terminal for successful task
        def _fast_job(adapter: Any) -> dict[str, Any]:
            time.sleep(0.2)
            return {
                "content": [{"type": "text", "text": '{"done": 42}'}],
                "structuredContent": {"done": 42},
                "isError": False,
            }

        row2 = tm1.submit_task("goldpan_scan_repo", _fast_job)
        done2 = asyncio.run(tm2.wait_for_terminal(row2["task_id"], max_wait_s=3.0))
        assert done2["status"] == "completed"
        assert done2["result"]["structuredContent"] == {"done": 42}

        # 5. Stale crashed-process row becomes TASK_INTERRUPTED
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            """
            INSERT INTO tasks (
                task_id, tool_name, owner_scope, instance_id, heartbeat_at,
                status, progress, total, status_message, created_at, updated_at,
                ttl_ms, expires_at, cancel_requested
            ) VALUES ('dead-1', 'goldpan_ocr', 'default', 'dead-inst', ?, 'running', 0, NULL, 'Running', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00', 60000, ?, 0)
            """,
            (time.time() - 10.0, time.time() + 60.0),
        )
        conn.commit()
        conn.close()

        assert tm2.recover_stale_tasks() == 1
        dead = tm2.get_task("dead-1")
        assert dead["status"] == "failed"
        assert dead["error"]["code"] == "TASK_INTERRUPTED"
    finally:
        release.set()
        tm1.close()
        tm2.close()


def test_task_queue_cap_spill_and_history_pruning(tmp_path: Path) -> None:
    db_path = tmp_path / "tasks.db"
    tm = TaskManager(
        db_path=db_path,
        max_workers=1,
        max_pending=2,
        max_result_bytes=512,
        history_max=2,
    )
    gate = threading.Event()
    try:
        def _block(adapter: Any) -> dict[str, Any]:
            gate.wait(2.0)
            big = {"blob": "x" * 2000}
            return {
                "content": [{"type": "text", "text": json.dumps(big)}],
                "structuredContent": big,
                "isError": False,
            }

        r1 = tm.submit_task("goldpan_scan_repo", _block)
        r2 = tm.submit_task("goldpan_scan_repo", _block)
        with pytest.raises(TaskQueueFullError):
            tm.submit_task("goldpan_scan_repo", _block)

        gate.set()
        t1 = _wait_terminal(tm, r1["task_id"])
        assert t1["result_truncated"] is True
        spill = Path(t1["result"]["structuredContent"]["result_file"])
        assert spill.is_file()
        _wait_terminal(tm, r2["task_id"])

        # Add a third completed task -> history_max=2 prunes oldest + spill file
        r3 = tm.submit_task(
            "goldpan_scan_repo",
            lambda _a: {"content": [], "structuredContent": {"ok": 3}, "isError": False},
        )
        _wait_terminal(tm, r3["task_id"])
        rows, _ = tm.list_tasks(limit=10)
        assert len(rows) <= 2
    finally:
        gate.set()
        tm.close()


def test_dual_contract_async_mode_and_mcp_tasks_and_oneof_schema(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n", encoding="utf-8")

    srv = GoldPanMCPServer(
        persist_directory=str(tmp_path / "chroma"),
        kb_dir=str(tmp_path / "kb"),
        api_key="",
        allowed_roots=[str(ws)],
        roots_mode="enforce",
    )
    try:
        tools_v25 = get_tool_definitions("2025-11-25")
        scan_schema = next(t for t in tools_v25 if t["name"] == "goldpan_scan_repo")[
            "outputSchema"
        ]

        # 1. Explicit async_mode=True returns handle matching Draft 2020-12 oneOf
        resp = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "goldpan_scan_repo",
                    "arguments": {"path": str(ws), "async_mode": True},
                },
            }
        )
        handle = resp["result"]["structuredContent"]
        jsonschema.Draft202012Validator(scan_schema).validate(handle)
        tid = handle["task_id"]

        deadline = time.monotonic() + 5.0
        status_payload = {}
        while time.monotonic() < deadline:
            st = srv.call_tool("goldpan_task_status", {"task_id": tid})
            status_payload = st["structuredContent"]
            if status_payload["status"] == "completed":
                break
            time.sleep(0.05)
        assert status_payload["status"] == "completed"
        jsonschema.Draft202012Validator(scan_schema).validate(
            status_payload["result"]["structuredContent"]
        )

        # 2. MCP 2025-11-25 native params.task -> tasks/get -> tasks/result
        create = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "goldpan_scan_repo",
                    "arguments": {"path": str(ws)},
                    "task": {"ttl": 30000},
                },
            },
            protocol_version="2025-11-25",
        )
        mcp_tid = create["result"]["task"]["taskId"]
        got = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tasks/get",
                "params": {"taskId": mcp_tid},
            },
            protocol_version="2025-11-25",
        )
        assert got["result"]["taskId"] == mcp_tid
        res = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tasks/result",
                "params": {"taskId": mcp_tid},
            },
            protocol_version="2025-11-25",
        )
        assert res["result"]["structuredContent"]["files_scanned"] == 1

        # 3. Pre-validate roots synchronously before async enqueue
        denied = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "goldpan_scan_repo",
                    "arguments": {"path": str(tmp_path / "outside"), "async_mode": True},
                },
            }
        )
        assert denied["result"]["isError"] is True
        denied_err = json.loads(denied["result"]["content"][0]["text"])
        assert denied_err["code"] == "ROOTS_ACCESS_DENIED"
    finally:
        srv.close()


def test_render_all_pdf_pages_honors_cancel_check(tmp_path: Path) -> None:
    # Create a minimal 2-page PDF via pypdfium2
    pdfium = pytest.importorskip("pypdfium2")
    pdf_path = tmp_path / "two_pages.pdf"
    doc = pdfium.PdfDocument.new()
    doc.new_page(200, 200)
    doc.new_page(200, 200)
    doc.save(str(pdf_path))
    doc.close()

    calls = {"n": 0}

    def _cancel() -> None:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RequestCancelledError("stop pdf render")

    with pytest.raises(RequestCancelledError):
        render_all_pdf_pages(pdf_path, dpi=72, max_pages=5, cancel_check=_cancel)
