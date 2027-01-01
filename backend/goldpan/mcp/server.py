"""Lean GoldPanMCPServer orchestrator & stdio entrypoint (Tier 3)."""

import argparse
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from .. import __version__
from ..core.exceptions import PromptInjectionBlockedError
from ..core.paths import require_extra, resolve_default_kb_dir
from .disclosure import (
    DocumentHandleCache,
    handle_inspect_outline,
    handle_read_slice,
)
from .helpers import ResourceNotFoundError, _validate_firewall_mode
from .prompts import get_prompt, list_prompts
from .protocol import (
    ERR_INTERNAL_ERROR,
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE_ERROR,
    ERR_RESOURCE_NOT_FOUND,
    PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    MCPLogger,
    NotificationSink,
    ProgressEmitter,
    RequestCancelledError,
    StdioTransport,
    is_valid_request_id,
    make_error_response,
    negotiate_protocol_version,
    version_gte,
)
from .resources import get_resource_templates, get_resources, read_resource
from .roots import RootsAccessDeniedError, WorkspaceRootsGuard
from .schemas import (
    ASYNC_CAPABLE_TOOLS,
    TOOL_NAMES,
    build_error_result,
    build_tool_result,
    get_tool_definitions,
)
from .tasks import (
    DEFAULT_POLL_INTERVAL_MS,
    TERMINAL_STATUSES,
    TaskManager,
    TaskQueueFullError,
)
from .tools import (
    handle_doctor,
    handle_extract,
    handle_kb_audit,
    handle_kb_delete,
    handle_kb_ingest,
    handle_kb_ingest_dir,
    handle_kb_list,
    handle_kb_search,
    handle_models_status,
    handle_ocr,
    handle_scan_repo,
    handle_task_cancel,
    handle_task_status,
    prevalidate_tool_roots,
)

SERVER_INSTRUCTIONS = (
    "GoldPan AI provides privacy-first document extraction, offline Vietnamese OCR, "
    "prompt-injection repo scanning, and hybrid E5+FTS5 RAG. "
    "Prefer goldpan_inspect_outline followed by goldpan_read_slice(spotlight=true) "
    "for long documents instead of dumping full text, and check firewall/coverage/residual_unknowns."
)


class GoldPanMCPServer:
    """Modern MCP server (2024-11-05..2025-11-25) with progressive disclosure, roots & dual-emit outputs."""

    def __init__(
        self,
        persist_directory: str | None = None,
        kb_dir: str | None = None,
        api_key: str | None = None,
        *,
        allowed_roots: Any = None,
        roots_mode: str | None = None,
        roots_fetcher: Callable[[], list[dict[str, Any]]] | None = None,
        notification_sink: NotificationSink | None = None,
        cache_max_docs: int | None = None,
        cache_max_bytes: int | None = None,
    ) -> None:
        # Resolve KB directory without creating folders during server construction.
        self.kb_dir = str(resolve_default_kb_dir(kb_dir))

        self._persist_directory = persist_directory
        self._init_lock = threading.Lock()
        self._cancel_lock = threading.Lock()
        self._chroma: Any = None
        self._task_manager: TaskManager | None = None
        self.api_key = (
            os.getenv("GEMINI_API_KEY") if api_key is None else (api_key or None)
        )
        self._ocr_engines: dict[str, Any] = {}

        self.mcp_logger = MCPLogger(sink=notification_sink)
        self.roots_guard = WorkspaceRootsGuard(
            allowed_roots=allowed_roots,
            roots_mode=roots_mode,
            roots_fetcher=roots_fetcher,
            logger_fn=self.mcp_logger.log,
        )
        self.doc_cache = DocumentHandleCache(
            max_docs=cache_max_docs,
            max_bytes=cache_max_bytes,
        )
        self._notification_sink = notification_sink
        self._cancel_check_factory: Callable[[Any], Callable[[], bool]] | None = None
        self._inproc_cancelled_ids: set[str | int] = set()
        self.negotiated_protocol_version: str = PROTOCOL_VERSION
        self.initialized: bool = False

    @property
    def chroma(self) -> Any:
        """Lazily initialize ChromaManager only when a KB operation executes."""
        if self._chroma is None:
            with self._init_lock:
                if self._chroma is None:
                    from ..kb.chroma_manager import ChromaManager

                    inst = ChromaManager(persist_directory=self._persist_directory)
                    if self.api_key:
                        inst.set_api_key(self.api_key)
                    self._chroma = inst
        return self._chroma

    @chroma.setter
    def chroma(self, value: Any) -> None:
        with self._init_lock:
            self._chroma = value

    @property
    def task_manager(self) -> TaskManager:
        """Lazily initialize the multi-process durable SQLite WAL TaskManager."""
        if self._task_manager is None:
            with self._init_lock:
                if self._task_manager is None:
                    self._task_manager = TaskManager(
                        persist_directory=self._persist_directory
                    )
        return self._task_manager

    @task_manager.setter
    def task_manager(self, value: TaskManager | None) -> None:
        with self._init_lock:
            self._task_manager = value

    def close(self) -> None:
        with self._init_lock:
            tm = self._task_manager
            self._task_manager = None
        if tm is not None:
            tm.close()

    def _get_chroma(self) -> Any:
        return self.chroma

    def _get_ocr_engine(self, firewall_mode: str = "sanitize") -> Any:
        mode = _validate_firewall_mode(firewall_mode)
        if mode not in self._ocr_engines:
            with self._init_lock:
                if mode not in self._ocr_engines:
                    from ..ocr.engine import VietnameseOfflineOCR

                    self._ocr_engines[mode] = VietnameseOfflineOCR(firewall_mode=mode)
        return self._ocr_engines[mode]

    def set_notification_sink(self, sink: NotificationSink | None) -> None:
        self._notification_sink = sink
        self.mcp_logger.set_sink(sink)

    def set_cancel_check_factory(
        self, factory: Callable[[Any], Callable[[], bool]] | None
    ) -> None:
        self._cancel_check_factory = factory

    def _make_progress_emitter(
        self,
        req_id: Any,
        meta: Any,
        *,
        sink: NotificationSink | None = None,
        cancel_check: Callable[[], bool] | None = None,
        use_inproc_cancel: bool = True,
        fallback_to_server_sink: bool = True,
    ) -> ProgressEmitter:
        progress_token = meta.get("progressToken") if isinstance(meta, dict) else None
        eff_sink = (
            sink
            if (sink is not None or not fallback_to_server_sink)
            else self._notification_sink
        )
        ext_check = (
            cancel_check
            if cancel_check is not None
            else (
                self._cancel_check_factory(req_id)
                if self._cancel_check_factory is not None
                else None
            )
        )

        def _combined_cancel() -> bool:
            if ext_check is not None and ext_check():
                return True
            if use_inproc_cancel and is_valid_request_id(req_id):
                with self._cancel_lock:
                    return req_id in self._inproc_cancelled_ids
            return False

        return ProgressEmitter(
            progress_token=progress_token,
            sink=eff_sink,
            cancel_check=_combined_cancel,
        )

    def get_tools(self, protocol_version: str | None = None) -> list[dict[str, Any]]:
        return get_tool_definitions(protocol_version=protocol_version)

    def get_resources(self) -> list[dict[str, Any]]:
        return get_resources(self.chroma)

    def get_resource_templates(self) -> list[dict[str, Any]]:
        return get_resource_templates()

    def read_resource(
        self, uri: Any, *, roots_guard: WorkspaceRootsGuard | None = None
    ) -> dict[str, Any]:
        return read_resource(
            uri,
            get_chroma=self._get_chroma,
            kb_dir=self.kb_dir,
            cache=self.doc_cache,
            roots_guard=roots_guard or self.roots_guard,
            get_ocr_engine=self._get_ocr_engine,
            api_key=self.api_key,
            persist_directory=self._persist_directory,
        )

    def format_task_result(self, task: dict[str, Any]) -> dict[str, Any]:
        """Format a terminal TaskManager record into an MCP CallToolResult."""
        status = task.get("status")
        if status == "completed" and isinstance(task.get("result"), dict):
            return task["result"]
        if status == "cancelled":
            return build_error_result(
                {"error": "Task cancelled.", "code": "TASK_CANCELLED"}
            )
        err = task.get("error")
        if isinstance(err, dict):
            return build_error_result(
                {
                    "error": err.get("message") or "Task failed.",
                    "code": err.get("code") or "TASK_FAILED",
                }
            )
        return build_error_result({"error": "Task failed.", "code": "TASK_FAILED"})

    def _wait_for_terminal_sync(
        self, task_id: str, *, owner_scope: str = "default"
    ) -> dict[str, Any]:
        """Synchronous poll wait for stdio ``tasks/result`` (avoids nested event loops)."""
        tm = self.task_manager
        task = tm.get_task(task_id, owner_scope=owner_scope)
        if task["status"] in TERMINAL_STATUSES:
            return task
        deadline = time.monotonic() + max(0.0, task["expires_at"] - time.time())
        while time.monotonic() < deadline:
            time.sleep(min(0.05, tm.poll_s))
            task = tm.get_task(task_id, owner_scope=owner_scope)
            if task["status"] in TERMINAL_STATUSES:
                return task
        return task

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        progress_callback: Any = None,
        roots_guard: WorkspaceRootsGuard | None = None,
        owner_scope: str = "default",
    ) -> dict[str, Any]:
        eff_roots = roots_guard or self.roots_guard
        if name == "goldpan_extract":
            return handle_extract(
                arguments,
                kb_dir=self.kb_dir,
                api_key=self.api_key,
                get_chroma=self._get_chroma,
                roots_guard=eff_roots,
                doc_cache=self.doc_cache,
                progress_callback=progress_callback,
            )
        if name == "goldpan_kb_ingest":
            return handle_kb_ingest(
                arguments,
                kb_dir=self.kb_dir,
                api_key=self.api_key,
                get_chroma=self._get_chroma,
                doc_cache=self.doc_cache,
            )
        if name == "goldpan_kb_ingest_dir":
            return handle_kb_ingest_dir(
                arguments,
                kb_dir=self.kb_dir,
                api_key=self.api_key,
                get_chroma=self._get_chroma,
                doc_cache=self.doc_cache,
                roots_guard=eff_roots,
                get_ocr_engine=self._get_ocr_engine,
                progress_callback=progress_callback,
            )
        if name == "goldpan_kb_search":
            return handle_kb_search(
                arguments,
                api_key=self.api_key,
                get_chroma=self._get_chroma,
            )
        if name == "goldpan_kb_list":
            return handle_kb_list(arguments, get_chroma=self._get_chroma)
        if name == "goldpan_kb_delete":
            return handle_kb_delete(
                arguments,
                kb_dir=self.kb_dir,
                get_chroma=self._get_chroma,
                doc_cache=self.doc_cache,
            )
        if name == "goldpan_kb_audit":
            return handle_kb_audit(arguments, get_chroma=self._get_chroma)
        if name == "goldpan_doctor":
            return handle_doctor(persist_directory=self._persist_directory)
        if name == "goldpan_models_status":
            return handle_models_status(
                arguments,
                get_loaded_chroma=lambda: self._chroma,
            )
        if name == "goldpan_ocr":
            return handle_ocr(
                arguments,
                get_ocr_engine=self._get_ocr_engine,
                roots_guard=eff_roots,
                progress_callback=progress_callback,
            )
        if name == "goldpan_scan_repo":
            return handle_scan_repo(
                arguments,
                roots_guard=eff_roots,
                progress_callback=progress_callback,
            )
        if name == "goldpan_inspect_outline":
            payload, meta_obj = handle_inspect_outline(
                arguments,
                cache=self.doc_cache,
                roots_guard=eff_roots,
                kb_dir=self.kb_dir,
                get_chroma=self._get_chroma,
                get_ocr_engine=self._get_ocr_engine,
                api_key=self.api_key,
                progress_callback=progress_callback,
            )
            return build_tool_result(payload, meta=meta_obj)
        if name == "goldpan_read_slice":
            payload, meta_obj = handle_read_slice(
                arguments,
                cache=self.doc_cache,
                roots_guard=eff_roots,
                kb_dir=self.kb_dir,
                get_chroma=self._get_chroma,
                get_ocr_engine=self._get_ocr_engine,
                api_key=self.api_key,
                progress_callback=progress_callback,
            )
            return build_tool_result(payload, meta=meta_obj)
        if name == "goldpan_task_status":
            return handle_task_status(
                arguments,
                task_manager=self.task_manager,
                owner_scope=owner_scope,
            )
        if name == "goldpan_task_cancel":
            return handle_task_cancel(
                arguments,
                task_manager=self.task_manager,
                owner_scope=owner_scope,
            )
        raise ValueError(f"Unknown tool: {name}")

    def handle_request(
        self,
        req: Any,
        *,
        protocol_version: str | None = None,
        stateless_http: bool = False,
        notification_sink: NotificationSink | None = None,
        cancel_check: Callable[[], bool] | None = None,
        roots_guard: WorkspaceRootsGuard | None = None,
        mcp_logger: MCPLogger | None = None,
        owner_scope: str = "default",
    ) -> dict[str, Any] | None:
        if not isinstance(req, dict):
            return make_error_response(
                None, ERR_INVALID_REQUEST, "Invalid Request: expected JSON object."
            )

        method = req.get("method")
        req_id = req.get("id")
        raw_params = req.get("params")
        eff_roots = roots_guard or self.roots_guard
        eff_logger = mcp_logger or self.mcp_logger

        # Notifications (no id or id is None) never receive a JSON-RPC response
        if "id" not in req or req_id is None:
            if stateless_http:
                # Stateless HTTP never mutates shared server state or cancels sibling clients.
                return None
            if method == "notifications/initialized":
                self.initialized = True
                if eff_roots.client_supports_roots:
                    eff_roots.mark_stale()
            elif method == "notifications/roots/list_changed":
                eff_roots.mark_stale()
            elif method == "notifications/cancelled" and isinstance(raw_params, dict):
                target_id = raw_params.get("requestId")
                if is_valid_request_id(target_id):
                    with self._cancel_lock:
                        self._inproc_cancelled_ids.add(target_id)
            return None

        params = {} if raw_params is None else raw_params
        if not isinstance(params, dict):
            return make_error_response(
                req_id, ERR_INVALID_PARAMS, "Invalid params: expected object."
            )

        if stateless_http:
            effective_ver = (
                protocol_version
                if isinstance(protocol_version, str)
                and protocol_version in SUPPORTED_PROTOCOL_VERSIONS
                else "2025-03-26"
            )
        else:
            effective_ver = protocol_version or self.negotiated_protocol_version

        try:
            if method == "initialize":
                neg_ver = negotiate_protocol_version(params.get("protocolVersion"))
                if not stateless_http:
                    self.negotiated_protocol_version = neg_ver
                eff_roots.on_client_capabilities(params.get("capabilities"))
                server_info: dict[str, Any] = {
                    "name": "goldpan-mcp",
                    "version": __version__,
                }
                if version_gte(neg_ver, "2025-06-18"):
                    server_info["title"] = "GoldPan AI"
                capabilities: dict[str, Any] = {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                    "logging": {},
                }
                if version_gte(neg_ver, "2025-11-25"):
                    capabilities["tasks"] = {
                        "list": {},
                        "cancel": {},
                        "requests": {"tools": {"call": {}}},
                    }
                result: dict[str, Any] = {
                    "protocolVersion": neg_ver,
                    "capabilities": capabilities,
                    "serverInfo": server_info,
                }
                if version_gte(neg_ver, "2025-03-26"):
                    result["instructions"] = SERVER_INSTRUCTIONS
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.get_tools(protocol_version=effective_ver)}
            elif method == "tools/call":
                tool_name = params.get("name", "")
                if not isinstance(tool_name, str) or tool_name not in TOOL_NAMES:
                    return make_error_response(
                        req_id,
                        ERR_INVALID_PARAMS,
                        f"Unknown tool: {tool_name!r}",
                    )
                raw_args = params.get("arguments")
                tool_args = {} if raw_args is None else raw_args
                if not isinstance(tool_args, dict):
                    return make_error_response(
                        req_id,
                        ERR_INVALID_PARAMS,
                        "Invalid params: 'arguments' must be an object.",
                    )

                task_opts = params.get("task")
                req_meta = params.get("_meta")
                req_progress_token = (
                    req_meta.get("progressToken")
                    if isinstance(req_meta, dict)
                    else None
                )
                task_sink = (
                    None
                    if stateless_http
                    else (
                        self._notification_sink
                        if notification_sink is None
                        else notification_sink
                    )
                )

                if task_opts is not None:
                    if not version_gte(effective_ver, "2025-11-25"):
                        return make_error_response(
                            req_id,
                            ERR_INVALID_PARAMS,
                            "Task-augmented tools/call requires protocol version 2025-11-25.",
                        )
                    if not isinstance(task_opts, dict):
                        return make_error_response(
                            req_id,
                            ERR_INVALID_PARAMS,
                            "Invalid params: 'task' must be an object.",
                        )
                    if tool_name not in ASYNC_CAPABLE_TOOLS:
                        return make_error_response(
                            req_id,
                            ERR_INVALID_PARAMS,
                            f"Tool '{tool_name}' does not support async task execution.",
                        )
                    raw_ttl = task_opts.get("ttl")
                    ttl_ms: int | None = None
                    if raw_ttl is not None:
                        if (
                            isinstance(raw_ttl, bool)
                            or not isinstance(raw_ttl, int)
                            or raw_ttl < 1000
                        ):
                            return make_error_response(
                                req_id,
                                ERR_INVALID_PARAMS,
                                "Invalid params: 'task.ttl' must be an integer >= 1000 ms.",
                            )
                        ttl_ms = raw_ttl
                    try:
                        prevalidate_tool_roots(tool_name, tool_args, eff_roots)
                    except RootsAccessDeniedError as denied:
                        return make_error_response(
                            req_id,
                            ERR_INVALID_PARAMS,
                            f"ROOTS_ACCESS_DENIED: {denied}",
                        )
                    except ValueError as verr:
                        return make_error_response(req_id, ERR_INVALID_PARAMS, str(verr))

                    task_args = dict(tool_args)
                    task_args["async_mode"] = False
                    task_roots = (
                        eff_roots.clone_for_request(transport_supports_roots=False)
                        if stateless_http
                        else eff_roots
                    )

                    def _run_mcp_task(
                        adapter: Any,
                        _name: str = tool_name,
                        _args: dict[str, Any] = task_args,
                        _roots: WorkspaceRootsGuard = task_roots,
                    ) -> dict[str, Any]:
                        try:
                            return self.call_tool(
                                _name,
                                _args,
                                progress_callback=adapter,
                                roots_guard=_roots,
                                owner_scope=owner_scope,
                            )
                        except RequestCancelledError:
                            raise
                        except PromptInjectionBlockedError as blocked:
                            return build_error_result(
                                {
                                    "error": str(blocked),
                                    "risk_score": blocked.risk_score,
                                    "signals": blocked.signals,
                                }
                            )
                        except RootsAccessDeniedError as denied:
                            return build_error_result(
                                {"error": str(denied), "code": "ROOTS_ACCESS_DENIED"}
                            )
                        except Exception as exc:
                            return build_error_result({"error": str(exc)})

                    try:
                        row = self.task_manager.submit_task(
                            tool_name,
                            _run_mcp_task,
                            owner_scope=owner_scope,
                            ttl_ms=ttl_ms,
                            sink=task_sink,
                            progress_token=None
                            if stateless_http
                            else req_progress_token,
                        )
                    except TaskQueueFullError as qfull:
                        return make_error_response(
                            req_id, ERR_INTERNAL_ERROR, str(qfull)
                        )
                    result = {"task": self.task_manager.to_mcp_task(row)}
                    return {"jsonrpc": "2.0", "id": req_id, "result": result}

                if tool_name in ASYNC_CAPABLE_TOOLS and bool(
                    tool_args.get("async_mode", False)
                ):
                    try:
                        prevalidate_tool_roots(tool_name, tool_args, eff_roots)
                    except RootsAccessDeniedError as denied:
                        return {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": build_error_result(
                                {"error": str(denied), "code": "ROOTS_ACCESS_DENIED"}
                            ),
                        }
                    except ValueError as verr:
                        return {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": build_error_result({"error": str(verr)}),
                        }
                    task_args = dict(tool_args)
                    task_args["async_mode"] = False
                    task_roots = (
                        eff_roots.clone_for_request(transport_supports_roots=False)
                        if stateless_http
                        else eff_roots
                    )

                    def _run_explicit_async(
                        adapter: Any,
                        _name: str = tool_name,
                        _args: dict[str, Any] = task_args,
                        _roots: WorkspaceRootsGuard = task_roots,
                    ) -> dict[str, Any]:
                        try:
                            return self.call_tool(
                                _name,
                                _args,
                                progress_callback=adapter,
                                roots_guard=_roots,
                                owner_scope=owner_scope,
                            )
                        except RequestCancelledError:
                            raise
                        except PromptInjectionBlockedError as blocked:
                            return build_error_result(
                                {
                                    "error": str(blocked),
                                    "risk_score": blocked.risk_score,
                                    "signals": blocked.signals,
                                }
                            )
                        except RootsAccessDeniedError as denied:
                            return build_error_result(
                                {"error": str(denied), "code": "ROOTS_ACCESS_DENIED"}
                            )
                        except Exception as exc:
                            return build_error_result({"error": str(exc)})

                    try:
                        row = self.task_manager.submit_task(
                            tool_name,
                            _run_explicit_async,
                            owner_scope=owner_scope,
                            sink=task_sink,
                            progress_token=None
                            if stateless_http
                            else req_progress_token,
                        )
                    except TaskQueueFullError as qfull:
                        return {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": build_error_result(
                                {"error": str(qfull), "code": "TASK_QUEUE_FULL"}
                            ),
                        }
                    result = build_tool_result(
                        {
                            "task_id": row["task_id"],
                            "status": row["status"],
                            "poll_tool": "goldpan_task_status",
                            "poll_interval_ms": DEFAULT_POLL_INTERVAL_MS,
                        }
                    )
                    return {"jsonrpc": "2.0", "id": req_id, "result": result}

                emitter = self._make_progress_emitter(
                    req_id,
                    req_meta,
                    sink=notification_sink,
                    cancel_check=cancel_check,
                    use_inproc_cancel=not stateless_http,
                    fallback_to_server_sink=not stateless_http,
                )
                try:
                    result = self.call_tool(
                        tool_name,
                        tool_args,
                        progress_callback=emitter,
                        roots_guard=eff_roots,
                        owner_scope=owner_scope,
                    )
                except RequestCancelledError:
                    return None
                except PromptInjectionBlockedError as blocked:
                    result = build_error_result(
                        {
                            "error": str(blocked),
                            "risk_score": blocked.risk_score,
                            "signals": blocked.signals,
                        }
                    )
                except RootsAccessDeniedError as denied:
                    result = build_error_result(
                        {
                            "error": str(denied),
                            "code": "ROOTS_ACCESS_DENIED",
                        }
                    )
                except LookupError as missing:
                    code = (
                        "TASK_NOT_FOUND"
                        if tool_name in ("goldpan_task_status", "goldpan_task_cancel")
                        else "NOT_FOUND"
                    )
                    result = build_error_result({"error": str(missing), "code": code})
                except Exception as exc:
                    result = build_error_result({"error": str(exc)})
                finally:
                    if not stateless_http and is_valid_request_id(req_id):
                        with self._cancel_lock:
                            self._inproc_cancelled_ids.discard(req_id)
            elif method in ("tasks/get", "tasks/cancel", "tasks/list", "tasks/result"):
                if not version_gte(effective_ver, "2025-11-25"):
                    return make_error_response(
                        req_id,
                        ERR_METHOD_NOT_FOUND,
                        f"Method not found for protocol version {effective_ver}: {method}",
                    )
                if method == "tasks/get":
                    tid = params.get("taskId")
                    if not isinstance(tid, str) or not tid.strip():
                        raise ValueError("Invalid params: 'taskId' must be a non-empty string.")
                    result = self.task_manager.to_mcp_task(
                        self.task_manager.get_task(tid.strip(), owner_scope=owner_scope)
                    )
                elif method == "tasks/cancel":
                    tid = params.get("taskId")
                    if not isinstance(tid, str) or not tid.strip():
                        raise ValueError("Invalid params: 'taskId' must be a non-empty string.")
                    result = self.task_manager.to_mcp_task(
                        self.task_manager.cancel_task(
                            tid.strip(), owner_scope=owner_scope
                        )
                    )
                elif method == "tasks/list":
                    cursor = params.get("cursor")
                    limit = int(params.get("limit", 50))
                    rows, next_cursor = self.task_manager.list_tasks(
                        owner_scope=owner_scope,
                        cursor=cursor if isinstance(cursor, str) else None,
                        limit=limit,
                    )
                    result = {
                        "tasks": [self.task_manager.to_mcp_task(r) for r in rows]
                    }
                    if next_cursor is not None:
                        result["nextCursor"] = next_cursor
                else:
                    tid = params.get("taskId")
                    if not isinstance(tid, str) or not tid.strip():
                        raise ValueError("Invalid params: 'taskId' must be a non-empty string.")
                    task = self._wait_for_terminal_sync(
                        tid.strip(), owner_scope=owner_scope
                    )
                    if task["status"] not in TERMINAL_STATUSES:
                        return make_error_response(
                            req_id,
                            ERR_INTERNAL_ERROR,
                            "Task did not reach a terminal state before TTL elapsed.",
                        )
                    result = self.format_task_result(task)
            elif method == "resources/list":
                result = {"resources": self.get_resources()}
            elif method == "resources/templates/list":
                result = {"resourceTemplates": self.get_resource_templates()}
            elif method == "resources/read":
                result = self.read_resource(params.get("uri"), roots_guard=eff_roots)
            elif method == "prompts/list":
                result = {"prompts": list_prompts()}
            elif method == "prompts/get":
                result = get_prompt(params.get("name"), params.get("arguments"))
            elif method == "logging/setLevel":
                eff_logger.set_level(params.get("level"))
                result = {}
            else:
                return make_error_response(
                    req_id, ERR_METHOD_NOT_FOUND, f"Method not found: {method}"
                )
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except (ResourceNotFoundError, FileNotFoundError, LookupError) as exc:
            if method == "resources/read":
                return make_error_response(req_id, ERR_RESOURCE_NOT_FOUND, str(exc))
            if method in ("tasks/get", "tasks/cancel", "tasks/result"):
                return make_error_response(req_id, ERR_INVALID_PARAMS, str(exc))
            return make_error_response(req_id, ERR_INTERNAL_ERROR, str(exc))
        except ValueError as exc:
            return make_error_response(req_id, ERR_INVALID_PARAMS, str(exc))
        except Exception as exc:
            return make_error_response(req_id, ERR_INTERNAL_ERROR, str(exc))


def main(argv: list[str] | None = None) -> None:
    """Run GoldPan MCP Server over stdio (default) or standalone Streamable HTTP."""
    parser = argparse.ArgumentParser(
        prog="goldpan-mcp",
        description="GoldPan AI Model Context Protocol (MCP) server.",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="Transport protocol: 'stdio' (default) or standalone 'http' (Streamable HTTP).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host.")
    parser.add_argument("--port", type=int, default=8765, help="HTTP bind port.")
    parser.add_argument("--path", default="/mcp", help="HTTP MCP endpoint path.")
    parser.add_argument(
        "--token",
        default=None,
        help="Bearer token for HTTP auth (prefer GOLDPAN_MCP_TOKEN env var).",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        dest="allow_origins",
        default=None,
        help="Exact allowed Origin header for HTTP requests (repeatable).",
    )
    parser.add_argument(
        "--allow-host",
        action="append",
        dest="allow_hosts",
        default=None,
        help="Allowed Host header value for HTTP requests (repeatable).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)

    if args.transport == "http":
        try:
            from .http_transport import MCPHttpConfig, run_http_server
        except ImportError:
            try:
                require_extra("starlette", "http", "Streamable HTTP MCP transport")
            except RuntimeError as exc:
                sys.stderr.write(f"Error: {exc}\n")
                raise SystemExit(2) from exc
        config = MCPHttpConfig.from_env_and_args(
            host=args.host,
            port=args.port,
            path=args.path,
            token=args.token,
            allowed_origins=args.allow_origins,
            allowed_hosts=args.allow_hosts,
        )
        run_http_server(config)
        return

    raw_stdin = sys.stdin.buffer
    raw_stdout = sys.stdout.buffer
    sys.stdout = sys.stderr  # Prevent third-party print() from corrupting JSON-RPC frames

    transport = StdioTransport(raw_stdin, raw_stdout)
    server = GoldPanMCPServer(notification_sink=transport.send_notification)

    def _fetch_client_roots() -> list[dict[str, Any]]:
        res = transport.send_request("roots/list", timeout=server.roots_guard.timeout_s)
        if not isinstance(res, dict) or not isinstance(res.get("roots"), list):
            raise ValueError("Client roots/list response must contain a 'roots' list.")
        return res["roots"]

    server.roots_guard.set_roots_fetcher(_fetch_client_roots)
    server.set_cancel_check_factory(
        lambda req_id: (lambda: transport.is_cancelled(req_id))
    )
    transport.start()

    try:
        while True:
            item = transport.next_message()
            if transport.is_eof(item):
                break
            if transport.is_parse_error(item):
                transport.write_frame(
                    make_error_response(None, ERR_PARSE_ERROR, item.message),
                    framing=item.framing,
                )
                continue

            transport.set_active_framing(item.framing)
            req_id = item.payload.get("id") if isinstance(item.payload, dict) else None
            if is_valid_request_id(req_id) and transport.is_cancelled(req_id):
                transport.clear_cancelled(req_id)
                continue

            resp = server.handle_request(item.payload)
            if is_valid_request_id(req_id) and transport.is_cancelled(req_id):
                transport.clear_cancelled(req_id)
                continue
            if resp is not None:
                transport.write_frame(resp, framing=item.framing)
    finally:
        server.close()


__all__ = [
    "GoldPanMCPServer",
    "PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "main",
]
