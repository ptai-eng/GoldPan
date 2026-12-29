"""Standalone stateless Streamable HTTP MCP transport (Starlette + Uvicorn, isolated from FastAPI :8000)."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from .protocol import (
    ERR_INTERNAL_ERROR,
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE_ERROR,
    SUPPORTED_PROTOCOL_VERSIONS,
    MCPLogger,
    is_valid_request_id,
    make_error_response,
    version_gte,
)
from .server import GoldPanMCPServer
from .tasks import TERMINAL_STATUSES

logger = logging.getLogger(__name__)

DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB
MAX_ALLOWED_BODY_BYTES = 64 * 1024 * 1024  # 64 MiB
DEFAULT_MAX_CONCURRENCY = 8
DEFAULT_KEEPALIVE_INTERVAL_S = 15.0
MIN_NON_LOOPBACK_TOKEN_LEN = 32
_DEFAULT_NON_INIT_PROTOCOL = "2025-03-26"


class _BodyTooLargeError(Exception):
    """Raised when an HTTP request body exceeds ``max_body_bytes``."""


def _parse_csv_env(name: str) -> tuple[str, ...]:
    raw = os.environ.get(name, "")
    if not raw.strip():
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _strip_brackets(host: str) -> str:
    h = host.strip()
    if h.startswith("[") and h.endswith("]"):
        return h[1:-1]
    return h


def _is_loopback_host(host: str) -> bool:
    bare = _strip_brackets(host).lower()
    if bare == "localhost":
        return True
    try:
        return ipaddress.ip_address(bare).is_loopback
    except ValueError:
        return False


def _is_wildcard_host(host: str) -> bool:
    bare = _strip_brackets(host).lower()
    if bare == "*":
        return True
    try:
        return ipaddress.ip_address(bare).is_unspecified
    except ValueError:
        return False


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(_strip_brackets(host))
        return True
    except ValueError:
        return False


def _extract_host_only(host_header: str) -> str:
    raw = host_header.strip()
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return raw.lower()
        return raw[1:end].lower()
    if raw.count(":") == 1:
        return raw.rsplit(":", 1)[0].lower()
    return raw.lower()


def _normalize_origin(origin: str) -> str:
    return origin.strip().rstrip("/").lower()


def _parse_accept_header(raw_accept: str | None) -> tuple[bool, bool]:
    """Return ``(acceptable, wants_sse)`` per MCP Streamable HTTP rules."""
    if raw_accept is None or not raw_accept.strip():
        return True, False
    acceptable = False
    wants_sse = False
    for part in raw_accept.split(","):
        segments = [s.strip() for s in part.split(";") if s.strip()]
        if not segments:
            continue
        media = segments[0].lower()
        q_val = 1.0
        for param in segments[1:]:
            if param.lower().startswith("q="):
                try:
                    q_val = float(param[2:].strip())
                except ValueError:
                    q_val = 0.0
        if q_val <= 0.0:
            continue
        if media in ("application/json", "application/*", "*/*"):
            acceptable = True
        elif media in ("text/event-stream", "text/*"):
            acceptable = True
            if media == "text/event-stream":
                wants_sse = True
    return acceptable, wants_sse


def _is_json_content_type(raw_ct: str | None) -> bool:
    if not raw_ct:
        return False
    media = raw_ct.split(";", 1)[0].strip().lower()
    return media == "application/json"


def _format_sse_message(payload: dict[str, Any]) -> bytes:
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: message\ndata: {data}\n\n".encode()


@dataclass(frozen=True)
class MCPHttpConfig:
    """Configuration & startup security validation for standalone Streamable HTTP."""

    host: str = "127.0.0.1"
    port: int = 8765
    path: str = "/mcp"
    token: str | None = None
    allowed_origins: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ()
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY
    keepalive_interval_s: float = DEFAULT_KEEPALIVE_INTERVAL_S

    def __post_init__(self) -> None:
        norm_path = self.path.strip() or "/mcp"
        if not norm_path.startswith("/"):
            norm_path = f"/{norm_path}"
        if len(norm_path) > 1:
            norm_path = norm_path.rstrip("/")
        object.__setattr__(self, "path", norm_path)

        norm_token = self.token.strip() if self.token and self.token.strip() else None
        object.__setattr__(self, "token", norm_token)

        norm_origins = tuple(
            _normalize_origin(o)
            for o in self.allowed_origins
            if o and o.strip() and o.strip() not in ("*", "null")
        )
        object.__setattr__(self, "allowed_origins", norm_origins)

        norm_hosts = tuple(
            h.strip().lower() for h in self.allowed_hosts if h and h.strip()
        )
        object.__setattr__(self, "allowed_hosts", norm_hosts)

        clamped_body = max(1024, min(MAX_ALLOWED_BODY_BYTES, int(self.max_body_bytes)))
        object.__setattr__(self, "max_body_bytes", clamped_body)

        clamped_conc = max(1, min(64, int(self.max_concurrency)))
        object.__setattr__(self, "max_concurrency", clamped_conc)

        clamped_ka = max(0.05, float(self.keepalive_interval_s))
        object.__setattr__(self, "keepalive_interval_s", clamped_ka)

    @classmethod
    def from_env_and_args(
        cls,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        path: str = "/mcp",
        token: str | None = None,
        allowed_origins: list[str] | tuple[str, ...] | None = None,
        allowed_hosts: list[str] | tuple[str, ...] | None = None,
    ) -> MCPHttpConfig:
        env_token = os.environ.get("GOLDPAN_MCP_TOKEN")
        eff_token = token if token is not None else env_token

        env_origins = _parse_csv_env("GOLDPAN_MCP_ALLOWED_ORIGINS")
        arg_origins = tuple(allowed_origins) if allowed_origins else ()
        eff_origins = tuple(dict.fromkeys((*env_origins, *arg_origins)))

        env_hosts = _parse_csv_env("GOLDPAN_MCP_ALLOWED_HOSTS")
        arg_hosts = tuple(allowed_hosts) if allowed_hosts else ()
        eff_hosts = tuple(dict.fromkeys((*env_hosts, *arg_hosts)))

        raw_max_body = os.environ.get("GOLDPAN_MCP_MAX_BODY_BYTES")
        max_body = (
            int(raw_max_body)
            if raw_max_body and raw_max_body.strip().isdigit()
            else DEFAULT_MAX_BODY_BYTES
        )
        raw_conc = os.environ.get("GOLDPAN_MCP_MAX_CONCURRENCY")
        max_conc = (
            int(raw_conc)
            if raw_conc and raw_conc.strip().isdigit()
            else DEFAULT_MAX_CONCURRENCY
        )
        return cls(
            host=host,
            port=port,
            path=path,
            token=eff_token,
            allowed_origins=eff_origins,
            allowed_hosts=eff_hosts,
            max_body_bytes=max_body,
            max_concurrency=max_conc,
        )

    def validate(self) -> None:
        """Fail closed on unsafe non-loopback or wildcard bind configurations."""
        is_loopback = _is_loopback_host(self.host)
        is_wildcard = _is_wildcard_host(self.host)

        if not is_loopback and (
            self.token is None or len(self.token) < MIN_NON_LOOPBACK_TOKEN_LEN
        ):
            raise ValueError(
                f"Refusing non-loopback HTTP bind ({self.host!r}) without "
                f"GOLDPAN_MCP_TOKEN of at least {MIN_NON_LOOPBACK_TOKEN_LEN} characters."
            )
        if is_wildcard and not self.allowed_hosts:
            raise ValueError(
                f"Refusing wildcard HTTP bind ({self.host!r}) without explicit "
                "GOLDPAN_MCP_ALLOWED_HOSTS (--allow-host)."
            )

    def effective_allowed_hosts(self) -> frozenset[str]:
        hosts = set(self.allowed_hosts)
        if _is_loopback_host(self.host):
            hosts.update({"127.0.0.1", "localhost", "::1"})
        elif not _is_wildcard_host(self.host) and _is_ip_literal(self.host):
            hosts.add(_strip_brackets(self.host).lower())
        return frozenset(hosts)

    def is_host_allowed(self, host_header: str) -> bool:
        raw = host_header.strip().lower()
        if not raw or any(ch in raw for ch in ("/", "\\", "@", " ")):
            return False
        allowed = self.effective_allowed_hosts()
        if raw in allowed:
            return True
        host_only = _extract_host_only(raw)
        return host_only in allowed

    def is_origin_allowed(self, origin_header: str) -> bool:
        norm = _normalize_origin(origin_header)
        if not norm or norm in ("null", "*"):
            return False
        return norm in self.allowed_origins


async def _send_simple_response(
    send: Any,
    status: int,
    body: bytes = b"",
    *,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    resp_headers = list(headers or [])
    resp_headers.append((b"content-length", str(len(body)).encode("ascii")))
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": resp_headers,
        }
    )
    await send({"type": "http.response.body", "body": body})


class _MCPSecurityMiddleware:
    """Pure ASGI security & body-size middleware executed before routing or parsing."""

    def __init__(self, app: Any, config: MCPHttpConfig) -> None:
        self.app = app
        self.config = config

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers") or []
        header_map: dict[bytes, list[bytes]] = {}
        for k, v in raw_headers:
            header_map.setdefault(k.lower(), []).append(v)

        # 1. Exact Host header validation (DNS-rebinding defense)
        host_values = header_map.get(b"host", [])
        if len(host_values) != 1:
            await _send_simple_response(
                send,
                403,
                b'{"error":"Invalid or missing Host header"}',
                headers=[(b"content-type", b"application/json")],
            )
            return
        host_str = host_values[0].decode("latin-1", errors="ignore")
        if not self.config.is_host_allowed(host_str):
            await _send_simple_response(
                send,
                403,
                b'{"error":"Host header not allowed"}',
                headers=[(b"content-type", b"application/json")],
            )
            return

        # 2. Strict Origin validation (absent OK for CLI/IDE; null/*/unlisted -> 403)
        origin_values = header_map.get(b"origin", [])
        allowed_origin: str | None = None
        if origin_values:
            if len(origin_values) != 1:
                await _send_simple_response(
                    send,
                    403,
                    b'{"error":"Multiple Origin headers not allowed"}',
                    headers=[(b"content-type", b"application/json")],
                )
                return
            origin_str = origin_values[0].decode("latin-1", errors="ignore")
            if not self.config.is_origin_allowed(origin_str):
                await _send_simple_response(
                    send,
                    403,
                    b'{"error":"Origin not allowed"}',
                    headers=[(b"content-type", b"application/json")],
                )
                return
            allowed_origin = origin_str.strip()

        # 3. Constant-time Bearer auth (skip preflight OPTIONS? No, keep auth unless OPTIONS
        # from already-validated allowed origin). Never accept query-string tokens.
        method = str(scope.get("method", "")).upper()
        owner_scope = "default"
        if self.config.token is not None:
            is_allowed_preflight = method == "OPTIONS" and allowed_origin is not None
            if not is_allowed_preflight:
                auth_values = header_map.get(b"authorization", [])
                provided = ""
                if len(auth_values) == 1:
                    raw_auth = auth_values[0].decode("latin-1", errors="ignore").strip()
                    if raw_auth.lower().startswith("bearer "):
                        provided = raw_auth[7:].strip()
                if not provided or not hmac.compare_digest(
                    provided.encode("utf-8"), self.config.token.encode("utf-8")
                ):
                    await _send_simple_response(
                        send,
                        401,
                        b'{"error":"Unauthorized"}',
                        headers=[
                            (b"content-type", b"application/json"),
                            (b"www-authenticate", b'Bearer realm="goldpan-mcp"'),
                        ],
                    )
                    return
                owner_scope = hashlib.sha256(
                    self.config.token.encode("utf-8")
                ).hexdigest()[:16]

        # 4. Content-Length pre-check before body read
        cl_values = header_map.get(b"content-length", [])
        if cl_values:
            if len(cl_values) != 1:
                await _send_simple_response(
                    send,
                    400,
                    b'{"error":"Invalid Content-Length header"}',
                    headers=[(b"content-type", b"application/json")],
                )
                return
            try:
                content_len = int(cl_values[0].decode("ascii").strip())
            except ValueError:
                await _send_simple_response(
                    send,
                    400,
                    b'{"error":"Invalid Content-Length header"}',
                    headers=[(b"content-type", b"application/json")],
                )
                return
            if content_len < 0:
                await _send_simple_response(
                    send,
                    400,
                    b'{"error":"Negative Content-Length header"}',
                    headers=[(b"content-type", b"application/json")],
                )
                return
            if content_len > self.config.max_body_bytes:
                await _send_simple_response(
                    send,
                    413,
                    b'{"error":"Request body exceeds maximum allowed size"}',
                    headers=[(b"content-type", b"application/json")],
                )
                return

        state = scope.setdefault("state", {})
        state["goldpan_owner_scope"] = owner_scope
        state["goldpan_allowed_origin"] = allowed_origin

        # Streaming/chunked body size enforcement happens cleanly inside mcp_endpoint
        # via request.stream() so Starlette ExceptionMiddleware never converts overflow to 500.
        async def _cors_send(msg: dict[str, Any]) -> None:
            if msg.get("type") == "http.response.start" and allowed_origin is not None:
                hdrs = list(msg.get("headers") or [])
                hdrs.append(
                    (
                        b"access-control-allow-origin",
                        allowed_origin.encode("latin-1"),
                    )
                )
                hdrs.append((b"vary", b"Origin"))
                msg = {**msg, "headers": hdrs}
            await send(msg)

        await self.app(scope, receive, _cors_send)


def create_mcp_http_app(
    config: MCPHttpConfig | None = None,
    *,
    server: GoldPanMCPServer | None = None,
    owns_server: bool | None = None,
) -> Any:
    """Create the standalone stateless Streamable HTTP Starlette ASGI application."""
    import anyio
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response, StreamingResponse
    from starlette.routing import Route

    cfg = config or MCPHttpConfig.from_env_and_args()
    cfg.validate()

    mcp_server = server if server is not None else GoldPanMCPServer()
    should_close_server = (server is None) if owns_server is None else owns_server
    capacity_limiter = anyio.CapacityLimiter(cfg.max_concurrency)

    def _cors_preflight_headers(request: Request) -> dict[str, str]:
        headers = {"Allow": "POST, OPTIONS"}
        if request.scope.get("state", {}).get("goldpan_allowed_origin"):
            headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
            headers["Access-Control-Allow-Headers"] = (
                "Authorization, Content-Type, Accept, MCP-Protocol-Version"
            )
        return headers

    async def _handle_tasks_result(
        *,
        req_id: Any,
        params: dict[str, Any],
        effective_ver: str,
        owner_scope: str,
        wants_sse: bool,
    ) -> Response:
        if not version_gte(effective_ver, "2025-11-25"):
            return JSONResponse(
                make_error_response(
                    req_id,
                    ERR_METHOD_NOT_FOUND,
                    f"Method not found for protocol version {effective_ver}: tasks/result",
                )
            )
        tid = params.get("taskId")
        if not isinstance(tid, str) or not tid.strip():
            return JSONResponse(
                make_error_response(
                    req_id,
                    ERR_INVALID_PARAMS,
                    "Invalid params: 'taskId' must be a non-empty string.",
                )
            )
        task_id = tid.strip()
        try:
            mcp_server.task_manager.get_task(task_id, owner_scope=owner_scope)
        except LookupError as exc:
            return JSONResponse(
                make_error_response(req_id, ERR_INVALID_PARAMS, str(exc))
            )

        def _build_rpc_response(task: dict[str, Any]) -> dict[str, Any]:
            if task["status"] not in TERMINAL_STATUSES:
                return make_error_response(
                    req_id,
                    ERR_INTERNAL_ERROR,
                    "Task did not reach a terminal state before TTL elapsed.",
                )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": mcp_server.format_task_result(task),
            }

        if wants_sse:

            async def _sse_wait_stream() -> AsyncIterator[bytes]:
                send_ch, recv_ch = anyio.create_memory_object_stream[bytes](16)

                async def _waiter() -> None:
                    try:

                        async def _keepalive() -> None:
                            await send_ch.send(b": keep-alive\n\n")

                        task = await mcp_server.task_manager.wait_for_terminal(
                            task_id,
                            owner_scope=owner_scope,
                            on_keepalive=_keepalive,
                            keepalive_interval_s=cfg.keepalive_interval_s,
                        )
                        await send_ch.send(_format_sse_message(_build_rpc_response(task)))
                    except LookupError as exc:
                        await send_ch.send(
                            _format_sse_message(
                                make_error_response(req_id, ERR_INVALID_PARAMS, str(exc))
                            )
                        )
                    except Exception as exc:
                        await send_ch.send(
                            _format_sse_message(
                                make_error_response(req_id, ERR_INTERNAL_ERROR, str(exc))
                            )
                        )
                    finally:
                        await send_ch.aclose()

                async with anyio.create_task_group() as tg:
                    tg.start_soon(_waiter)
                    try:
                        async with recv_ch:
                            async for chunk in recv_ch:
                                yield chunk
                    finally:
                        tg.cancel_scope.cancel()

            return StreamingResponse(
                _sse_wait_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        task = await mcp_server.task_manager.wait_for_terminal(
            task_id,
            owner_scope=owner_scope,
        )
        return JSONResponse(_build_rpc_response(task))

    async def mcp_endpoint(request: Request) -> Response:
        method = request.method.upper()
        if method in ("GET", "DELETE"):
            return Response(
                content=b'{"error":"Method not allowed on stateless HTTP transport"}',
                status_code=405,
                media_type="application/json",
                headers={"Allow": "POST, OPTIONS"},
            )
        if method == "OPTIONS":
            return Response(status_code=204, headers=_cors_preflight_headers(request))

        if not _is_json_content_type(request.headers.get("content-type")):
            return JSONResponse(
                {"error": "Content-Type must be application/json"}, status_code=415
            )
        accept_ok, wants_sse = _parse_accept_header(request.headers.get("accept"))
        if not accept_ok:
            return JSONResponse(
                {"error": "Accept must allow application/json or text/event-stream"},
                status_code=406,
            )

        hdr_ver = request.headers.get("mcp-protocol-version")
        if hdr_ver is not None:
            hdr_ver = hdr_ver.strip()
            if hdr_ver not in SUPPORTED_PROTOCOL_VERSIONS:
                return JSONResponse(
                    {
                        "error": f"Unsupported MCP-Protocol-Version: {hdr_ver!r}",
                        "supported": list(SUPPORTED_PROTOCOL_VERSIONS),
                    },
                    status_code=400,
                )

        # Read bounded body directly inside endpoint so Starlette ExceptionMiddleware
        # cannot turn chunked-body overflow into HTTP 500.
        chunks: list[bytes] = []
        total_read = 0
        async for chunk in request.stream():
            if not chunk:
                continue
            total_read += len(chunk)
            if total_read > cfg.max_body_bytes:
                return JSONResponse(
                    {"error": "Request body exceeds maximum allowed size"},
                    status_code=413,
                )
            chunks.append(chunk)
        raw_body = b"".join(chunks)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse(
                make_error_response(None, ERR_PARSE_ERROR, f"Parse error: {exc}"),
                status_code=400,
            )

        if not isinstance(payload, dict):
            return JSONResponse(
                make_error_response(
                    None,
                    ERR_INVALID_REQUEST,
                    "Invalid Request: expected single JSON-RPC object (batch arrays unsupported).",
                ),
                status_code=400,
            )

        rpc_method = payload.get("method")
        req_id = payload.get("id")
        raw_params = payload.get("params")
        owner_scope = str(
            request.scope.get("state", {}).get("goldpan_owner_scope", "default")
        )

        # Notifications (including notifications/cancelled) return 202 with empty body
        # and never mutate shared server state.
        if "id" not in payload or req_id is None:
            return Response(status_code=202)

        params = {} if raw_params is None else raw_params
        if not isinstance(params, dict):
            return JSONResponse(
                make_error_response(
                    req_id, ERR_INVALID_PARAMS, "Invalid params: expected object."
                )
            )

        effective_ver = (
            hdr_ver if hdr_ver is not None else _DEFAULT_NON_INIT_PROTOCOL
        )

        # Wait for tasks/result asynchronously OUTSIDE CapacityLimiter & ThreadPoolExecutor.
        if rpc_method == "tasks/result":
            return await _handle_tasks_result(
                req_id=req_id,
                params=params,
                effective_ver=effective_ver,
                owner_scope=owner_scope,
                wants_sse=wants_sse,
            )

        req_roots = mcp_server.roots_guard.clone_for_request(
            transport_supports_roots=False
        )
        req_logger = MCPLogger()
        req_meta = params.get("_meta")
        has_progress_token = isinstance(req_meta, dict) and is_valid_request_id(
            req_meta.get("progressToken")
        )

        if wants_sse and has_progress_token:

            async def _sse_call_stream() -> AsyncIterator[bytes]:
                cancel_event = threading.Event()
                send_ch, recv_ch = anyio.create_memory_object_stream[bytes](64)
                from_thread_send = anyio.from_thread

                def _sink(notif_method: str, notif_params: dict[str, Any]) -> None:
                    frame = {
                        "jsonrpc": "2.0",
                        "method": notif_method,
                        "params": notif_params,
                    }
                    try:
                        from_thread_send.run(send_ch.send, _format_sse_message(frame))
                    except Exception:
                        return

                req_logger.set_sink(_sink)

                async def _runner() -> None:
                    try:
                        resp = await anyio.to_thread.run_sync(
                            lambda: mcp_server.handle_request(
                                payload,
                                protocol_version=effective_ver,
                                stateless_http=True,
                                notification_sink=_sink,
                                cancel_check=cancel_event.is_set,
                                roots_guard=req_roots,
                                mcp_logger=req_logger,
                                owner_scope=owner_scope,
                            ),
                            limiter=capacity_limiter,
                            abandon_on_cancel=True,
                        )
                        if resp is not None and not cancel_event.is_set():
                            await send_ch.send(_format_sse_message(resp))
                    finally:
                        await send_ch.aclose()

                async def _disconnect_watcher() -> None:
                    while not cancel_event.is_set():
                        if await request.is_disconnected():
                            cancel_event.set()
                            return
                        await anyio.sleep(0.1)

                async with anyio.create_task_group() as tg:
                    tg.start_soon(_runner)
                    tg.start_soon(_disconnect_watcher)
                    try:
                        while True:
                            with anyio.move_on_after(cfg.keepalive_interval_s) as scope:
                                chunk = await recv_ch.receive()
                                yield chunk
                                continue
                            if scope.cancelled_caught:
                                yield b": keep-alive\n\n"
                    except anyio.EndOfStream:
                        pass
                    finally:
                        cancel_event.set()
                        tg.cancel_scope.cancel()

            return StreamingResponse(
                _sse_call_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        cancel_event = threading.Event()
        result_holder: dict[str, Any] = {}

        async def _invoke_json() -> None:
            result_holder["resp"] = await anyio.to_thread.run_sync(
                lambda: mcp_server.handle_request(
                    payload,
                    protocol_version=effective_ver,
                    stateless_http=True,
                    notification_sink=None,
                    cancel_check=cancel_event.is_set,
                    roots_guard=req_roots,
                    mcp_logger=req_logger,
                    owner_scope=owner_scope,
                ),
                limiter=capacity_limiter,
                abandon_on_cancel=True,
            )

        async def _watch_json_disconnect() -> None:
            while "resp" not in result_holder and not cancel_event.is_set():
                if await request.is_disconnected():
                    cancel_event.set()
                    return
                await anyio.sleep(0.1)

        async with anyio.create_task_group() as tg:
            tg.start_soon(_invoke_json)
            tg.start_soon(_watch_json_disconnect)

        resp = result_holder.get("resp")
        if resp is None:
            return Response(status_code=204)
        return JSONResponse(resp)

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        yield
        if should_close_server:
            mcp_server.close()

    starlette_app = Starlette(
        routes=[
            Route(
                cfg.path,
                mcp_endpoint,
                methods=["GET", "POST", "DELETE", "OPTIONS"],
            )
        ],
        lifespan=lifespan,
    )
    return _MCPSecurityMiddleware(starlette_app, cfg)


def run_http_server(
    config: MCPHttpConfig | None = None,
    *,
    server: GoldPanMCPServer | None = None,
) -> None:
    """Validate config and serve GoldPan MCP Streamable HTTP via Uvicorn."""
    import uvicorn

    cfg = config or MCPHttpConfig.from_env_and_args()
    cfg.validate()
    app = create_mcp_http_app(cfg, server=server)
    logger.info("Starting GoldPan MCP Streamable HTTP on http://%s:%d%s", cfg.host, cfg.port, cfg.path)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning")
