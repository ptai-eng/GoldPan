"""Tests for standalone stateless Streamable HTTP MCP transport (Layer 3)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from goldpan.mcp.http_transport import MCPHttpConfig, create_mcp_http_app
from goldpan.mcp.server import GoldPanMCPServer


def _make_app(
    tmp_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
    allowed_origins: tuple[str, ...] = (),
    allowed_hosts: tuple[str, ...] = (),
    max_body_bytes: int = 16 * 1024 * 1024,
    keepalive_interval_s: float = 15.0,
    allowed_roots: list[str] | None = None,
    roots_mode: str | None = None,
) -> tuple[Any, GoldPanMCPServer]:
    srv = GoldPanMCPServer(
        persist_directory=str(tmp_path / "chroma"),
        kb_dir=str(tmp_path / "kb"),
        api_key="",
        allowed_roots=allowed_roots,
        roots_mode=roots_mode,
    )
    cfg = MCPHttpConfig(
        host=host,
        port=port,
        token=token,
        allowed_origins=allowed_origins,
        allowed_hosts=allowed_hosts,
        max_body_bytes=max_body_bytes,
        keepalive_interval_s=keepalive_interval_s,
    )
    app = create_mcp_http_app(cfg, server=srv, owns_server=False)
    return app, srv


def _run_async(coro: Any) -> Any:
    return asyncio.run(coro)


def test_startup_validation_refuses_unsafe_binds() -> None:
    # Non-loopback without token -> refuse
    with pytest.raises(ValueError, match="GOLDPAN_MCP_TOKEN"):
        MCPHttpConfig(host="192.168.1.10").validate()

    # Non-loopback with short token (< 32 chars) -> refuse
    with pytest.raises(ValueError, match="32"):
        MCPHttpConfig(host="192.168.1.10", token="short-token").validate()

    # Wildcard without allowed_hosts -> refuse
    tok = "a" * 32
    with pytest.raises(ValueError, match="GOLDPAN_MCP_ALLOWED_HOSTS"):
        MCPHttpConfig(host="0.0.0.0", token=tok).validate()
    with pytest.raises(ValueError, match="GOLDPAN_MCP_ALLOWED_HOSTS"):
        MCPHttpConfig(host="::", token=tok).validate()

    # Wildcard WITH allowed_hosts + strong token -> allowed
    cfg_wild = MCPHttpConfig(host="0.0.0.0", token=tok, allowed_hosts=("mcp.example.com",))
    cfg_wild.validate()
    assert cfg_wild.is_host_allowed("mcp.example.com:8765") is True
    assert cfg_wild.is_host_allowed("evil.example.com") is False

    # Concrete non-loopback IP auto-allows itself + configured allowed_hosts
    cfg_ip = MCPHttpConfig(
        host="10.0.0.5", token=tok, allowed_hosts=("internal.local",)
    )
    cfg_ip.validate()
    assert cfg_ip.is_host_allowed("10.0.0.5:8765") is True
    assert cfg_ip.is_host_allowed("internal.local") is True
    assert cfg_ip.is_host_allowed("10.0.0.6") is False


def test_http_security_headers_auth_and_status_codes(tmp_path: Path) -> None:
    tok = "t" * 40
    app, srv = _make_app(
        tmp_path,
        token=tok,
        allowed_origins=("https://trusted.example",),
        max_body_bytes=2048,
    )

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            auth = {"Authorization": f"Bearer {tok}"}

            # Bad Host -> 403
            r = await client.post(
                "/mcp",
                headers={**auth, "Host": "attacker.invalid"},
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
            assert r.status_code == 403

            # Bad / null / wildcard Origin -> 403
            for bad_origin in ("null", "*", "https://evil.example"):
                r = await client.post(
                    "/mcp",
                    headers={**auth, "Origin": bad_origin},
                    json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                )
                assert r.status_code == 403, f"Origin {bad_origin!r} must be 403"

            # Trusted Origin -> 200 with CORS echo
            r = await client.post(
                "/mcp",
                headers={**auth, "Origin": "https://trusted.example"},
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
            assert r.status_code == 200
            assert r.headers.get("access-control-allow-origin") == "https://trusted.example"

            # Missing/wrong Bearer token -> 401 + WWW-Authenticate
            r = await client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
            assert r.status_code == 401
            assert "bearer" in r.headers.get("www-authenticate", "").lower()

            # Query string token must NOT authenticate
            r = await client.post(
                f"/mcp?token={tok}",
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
            assert r.status_code == 401

            # GET / DELETE -> 405
            assert (await client.get("/mcp", headers=auth)).status_code == 405
            assert (await client.delete("/mcp", headers=auth)).status_code == 405

            # Wrong Content-Type -> 415
            r = await client.post(
                "/mcp",
                headers={**auth, "Content-Type": "text/plain"},
                content=b"{}",
            )
            assert r.status_code == 415

            # Unacceptable Accept -> 406
            r = await client.post(
                "/mcp",
                headers={**auth, "Accept": "text/plain"},
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
            assert r.status_code == 406

            # Unsupported MCP-Protocol-Version -> 400
            r = await client.post(
                "/mcp",
                headers={**auth, "MCP-Protocol-Version": "1999-01-01"},
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
            assert r.status_code == 400

            # Malformed JSON -> 400 -32700; batch array -> 400 -32600
            r = await client.post(
                "/mcp",
                headers={**auth, "Content-Type": "application/json"},
                content=b"{not-json",
            )
            assert r.status_code == 400
            assert r.json()["error"]["code"] == -32700

            r = await client.post(
                "/mcp",
                headers=auth,
                json=[{"jsonrpc": "2.0", "id": 1, "method": "ping"}],
            )
            assert r.status_code == 400
            assert r.json()["error"]["code"] == -32600

            # Notification -> 202 empty body
            r = await client.post(
                "/mcp",
                headers=auth,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            )
            assert r.status_code == 202
            assert r.content == b""

            # Fixed oversized body -> 413
            huge = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "pad": "x" * 3000}).encode()
            r = await client.post(
                "/mcp",
                headers={**auth, "Content-Type": "application/json"},
                content=huge,
            )
            assert r.status_code == 413

            # Chunked/streaming oversized body (no Content-Length) -> 413
            async def _chunked_body():
                for _ in range(10):
                    yield b"a" * 300

            r = await client.post(
                "/mcp",
                headers={**auth, "Content-Type": "application/json"},
                content=_chunked_body(),
            )
            assert r.status_code == 413

    try:
        _run_async(_scenario())
    finally:
        srv.close()


def test_parallel_posts_and_protocol_version_isolation(tmp_path: Path) -> None:
    app, srv = _make_app(tmp_path)
    orig_ver = srv.negotiated_protocol_version

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            # 12 parallel POSTs
            tasks = [
                client.post(
                    "/mcp",
                    headers={"MCP-Protocol-Version": "2025-11-25" if i % 2 == 0 else "2025-03-26"},
                    json={"jsonrpc": "2.0", "id": i, "method": "tools/list"},
                )
                for i in range(12)
            ]
            responses = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in responses)
            for i, r in enumerate(responses):
                tools = r.json()["result"]["tools"]
                assert len(tools) == 15
                ocr_tool = next(t for t in tools if t["name"] == "goldpan_ocr")
                if i % 2 == 0:
                    assert ocr_tool.get("execution") == {"taskSupport": "optional"}
                else:
                    assert "execution" not in ocr_tool

            # Server shared state must remain unmutated
            assert srv.negotiated_protocol_version == orig_ver
            assert srv.initialized is False

            # Older protocol header must reject tasks/list with -32601
            r_old = await client.post(
                "/mcp",
                headers={"MCP-Protocol-Version": "2025-03-26"},
                json={"jsonrpc": "2.0", "id": 99, "method": "tasks/list"},
            )
            assert r_old.status_code == 200
            assert r_old.json()["error"]["code"] == -32601

    try:
        _run_async(_scenario())
    finally:
        srv.close()


def test_http_cancelled_notification_does_not_cancel_sibling_same_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, srv = _make_app(tmp_path)
    started = threading.Event()
    release = threading.Event()

    def _slow_call(name: str, args: dict[str, Any], *, progress_callback: Any = None, **kw: Any):
        started.set()
        release.wait(timeout=2.0)
        if progress_callback is not None:
            progress_callback(1.0, 1.0, "done")
        return {
            "content": [{"type": "text", "text": json.dumps({"ok": True})}],
            "structuredContent": {"ok": True},
            "isError": False,
        }

    monkeypatch.setattr(srv, "call_tool", _slow_call)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            # Start client A request with id=1
            req_a = asyncio.create_task(
                client.post(
                    "/mcp",
                    headers={"MCP-Protocol-Version": "2025-11-25"},
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "goldpan_scan_repo", "arguments": {}},
                    },
                )
            )
            await asyncio.to_thread(started.wait, 2.0)

            # Client B sends notifications/cancelled with identical requestId=1
            r_cancel = await client.post(
                "/mcp",
                headers={"MCP-Protocol-Version": "2025-11-25"},
                json={
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": 1},
                },
            )
            assert r_cancel.status_code == 202

            # Release client A; it must succeed unaffected
            release.set()
            r_a = await req_a
            assert r_a.status_code == 200
            assert r_a.json()["result"]["structuredContent"] == {"ok": True}
            assert 1 not in srv._inproc_cancelled_ids

    try:
        _run_async(_scenario())
    finally:
        srv.close()


def test_http_sse_progress_and_tasks_result_keepalive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, srv = _make_app(tmp_path, keepalive_interval_s=0.1)

    def _progress_tool(name: str, args: dict[str, Any], *, progress_callback: Any = None, **kw: Any):
        if name == "goldpan_scan_repo" and progress_callback is not None:
            progress_callback(0.5, 1.0, "halfway")
            time.sleep(0.25)
            progress_callback(1.0, 1.0, "done")
        return {
            "content": [{"type": "text", "text": json.dumps({"finished": True})}],
            "structuredContent": {"finished": True},
            "isError": False,
        }

    monkeypatch.setattr(srv, "call_tool", _progress_tool)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            # 1. Request-scoped SSE progress stream
            r_sse = await client.post(
                "/mcp",
                headers={
                    "Accept": "application/json, text/event-stream",
                    "MCP-Protocol-Version": "2025-11-25",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "goldpan_scan_repo",
                        "arguments": {},
                        "_meta": {"progressToken": "tok-1"},
                    },
                },
            )
            assert r_sse.status_code == 200
            assert "text/event-stream" in r_sse.headers["content-type"]
            assert "notifications/progress" in r_sse.text
            assert '"finished": true' in r_sse.text

            # 2. tasks/result over SSE emits : keep-alive while waiting
            r_create = await client.post(
                "/mcp",
                headers={"MCP-Protocol-Version": "2025-11-25"},
                json={
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {
                        "name": "goldpan_scan_repo",
                        "arguments": {},
                        "task": {"ttl": 10000},
                    },
                },
            )
            tid = r_create.json()["result"]["task"]["taskId"]
            r_wait = await client.post(
                "/mcp",
                headers={
                    "Accept": "text/event-stream",
                    "MCP-Protocol-Version": "2025-11-25",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "tasks/result",
                    "params": {"taskId": tid},
                },
            )
            assert r_wait.status_code == 200
            assert ": keep-alive" in r_wait.text
            assert '"finished": true' in r_wait.text

    try:
        _run_async(_scenario())
    finally:
        srv.close()


def test_http_roots_guard_with_client_capabilities_roots(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")
    ok_file = allowed / "ok.txt"
    ok_file.write_text("hello", encoding="utf-8")

    app, srv = _make_app(
        tmp_path,
        allowed_roots=[str(allowed)],
        roots_mode="enforce",
    )

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            # Initialize advertising capabilities.roots on stateless HTTP must NOT break enforcement
            r_init = await client.post(
                "/mcp",
                headers={"MCP-Protocol-Version": "2025-11-25"},
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {"roots": {"listChanged": True}},
                        "clientInfo": {"name": "test", "version": "1.0"},
                    },
                },
            )
            assert r_init.status_code == 200
            assert srv.roots_guard.client_supports_roots is False

            # Out-of-root file denied
            r_deny = await client.post(
                "/mcp",
                headers={"MCP-Protocol-Version": "2025-11-25"},
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "goldpan_extract",
                        "arguments": {"source": str(secret)},
                    },
                },
            )
            assert r_deny.json()["result"]["isError"] is True
            deny_err = json.loads(r_deny.json()["result"]["content"][0]["text"])
            assert deny_err["code"] == "ROOTS_ACCESS_DENIED"

            # In-root file allowed
            r_ok = await client.post(
                "/mcp",
                headers={"MCP-Protocol-Version": "2025-11-25"},
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "goldpan_extract",
                        "arguments": {"source": str(ok_file)},
                    },
                },
            )
            assert r_ok.json()["result"].get("isError", False) is False

    try:
        _run_async(_scenario())
    finally:
        srv.close()
