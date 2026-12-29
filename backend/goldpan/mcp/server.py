"""Lean GoldPanMCPServer orchestrator & stdio entrypoint (Tier 3)."""

import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import __version__
from ..core.exceptions import PromptInjectionBlockedError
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
    TOOL_NAMES,
    build_error_result,
    build_tool_result,
    get_tool_definitions,
)
from .tools import (
    handle_doctor,
    handle_extract,
    handle_kb_audit,
    handle_kb_delete,
    handle_kb_ingest,
    handle_kb_list,
    handle_kb_search,
    handle_ocr,
    handle_scan_repo,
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
        # backend/goldpan/mcp/server.py -> parents[3] == repo root
        repo_root = Path(__file__).resolve().parents[3]
        self.kb_dir = str(kb_dir) if kb_dir else str(repo_root / "KB")
        os.makedirs(self.kb_dir, exist_ok=True)

        self._persist_directory = persist_directory
        self._chroma: Any = None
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
        """Lazily initialize ChromaManager only when a KB or doctor operation executes."""
        if self._chroma is None:
            from ..kb.chroma_manager import ChromaManager

            self._chroma = ChromaManager(persist_directory=self._persist_directory)
            if self.api_key:
                self._chroma.set_api_key(self.api_key)
        return self._chroma

    @chroma.setter
    def chroma(self, value: Any) -> None:
        self._chroma = value

    def _get_chroma(self) -> Any:
        return self.chroma

    def _get_ocr_engine(self, firewall_mode: str = "sanitize") -> Any:
        mode = _validate_firewall_mode(firewall_mode)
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
    ) -> ProgressEmitter:
        progress_token = meta.get("progressToken") if isinstance(meta, dict) else None
        if self._cancel_check_factory is not None:
            ext_check = self._cancel_check_factory(req_id)

            def cancel_check() -> bool:
                return ext_check() or (
                    is_valid_request_id(req_id)
                    and req_id in self._inproc_cancelled_ids
                )
        else:

            def cancel_check() -> bool:
                return (
                    is_valid_request_id(req_id)
                    and req_id in self._inproc_cancelled_ids
                )
        return ProgressEmitter(
            progress_token=progress_token,
            sink=self._notification_sink,
            cancel_check=cancel_check,
        )

    def get_tools(self) -> list[dict[str, Any]]:
        return get_tool_definitions()

    def get_resources(self) -> list[dict[str, Any]]:
        return get_resources(self.chroma)

    def get_resource_templates(self) -> list[dict[str, Any]]:
        return get_resource_templates()

    def read_resource(self, uri: Any) -> dict[str, Any]:
        return read_resource(
            uri,
            get_chroma=self._get_chroma,
            kb_dir=self.kb_dir,
            cache=self.doc_cache,
            roots_guard=self.roots_guard,
            get_ocr_engine=self._get_ocr_engine,
            api_key=self.api_key,
        )

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        progress_callback: Any = None,
    ) -> dict[str, Any]:
        if name == "goldpan_extract":
            return handle_extract(
                arguments,
                kb_dir=self.kb_dir,
                api_key=self.api_key,
                get_chroma=self._get_chroma,
                roots_guard=self.roots_guard,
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
            return handle_kb_audit(get_chroma=self._get_chroma)
        if name == "goldpan_doctor":
            return handle_doctor(get_chroma=self._get_chroma)
        if name == "goldpan_ocr":
            return handle_ocr(
                arguments,
                get_ocr_engine=self._get_ocr_engine,
                roots_guard=self.roots_guard,
                progress_callback=progress_callback,
            )
        if name == "goldpan_scan_repo":
            return handle_scan_repo(
                arguments,
                roots_guard=self.roots_guard,
                progress_callback=progress_callback,
            )
        if name == "goldpan_inspect_outline":
            payload, meta_obj = handle_inspect_outline(
                arguments,
                cache=self.doc_cache,
                roots_guard=self.roots_guard,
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
                roots_guard=self.roots_guard,
                kb_dir=self.kb_dir,
                get_chroma=self._get_chroma,
                get_ocr_engine=self._get_ocr_engine,
                api_key=self.api_key,
                progress_callback=progress_callback,
            )
            return build_tool_result(payload, meta=meta_obj)
        raise ValueError(f"Unknown tool: {name}")

    def handle_request(self, req: Any) -> dict[str, Any] | None:
        if not isinstance(req, dict):
            return make_error_response(
                None, ERR_INVALID_REQUEST, "Invalid Request: expected JSON object."
            )

        method = req.get("method")
        req_id = req.get("id")
        raw_params = req.get("params")

        # Notifications (no id or id is None) never receive a JSON-RPC response
        if "id" not in req or req_id is None:
            if method == "notifications/initialized":
                self.initialized = True
                if self.roots_guard.client_supports_roots:
                    self.roots_guard.mark_stale()
            elif method == "notifications/roots/list_changed":
                self.roots_guard.mark_stale()
            elif method == "notifications/cancelled" and isinstance(raw_params, dict):
                target_id = raw_params.get("requestId")
                if is_valid_request_id(target_id):
                    self._inproc_cancelled_ids.add(target_id)
            return None

        params = {} if raw_params is None else raw_params
        if not isinstance(params, dict):
            return make_error_response(
                req_id, ERR_INVALID_PARAMS, "Invalid params: expected object."
            )

        try:
            if method == "initialize":
                neg_ver = negotiate_protocol_version(params.get("protocolVersion"))
                self.negotiated_protocol_version = neg_ver
                self.roots_guard.on_client_capabilities(params.get("capabilities"))
                server_info: dict[str, Any] = {
                    "name": "goldpan-mcp",
                    "version": __version__,
                }
                if version_gte(neg_ver, "2025-06-18"):
                    server_info["title"] = "GoldPan AI"
                result: dict[str, Any] = {
                    "protocolVersion": neg_ver,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                        "logging": {},
                    },
                    "serverInfo": server_info,
                }
                if version_gte(neg_ver, "2025-03-26"):
                    result["instructions"] = SERVER_INSTRUCTIONS
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.get_tools()}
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
                emitter = self._make_progress_emitter(req_id, params.get("_meta"))
                try:
                    result = self.call_tool(
                        tool_name,
                        tool_args,
                        progress_callback=emitter,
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
                except Exception as exc:
                    result = build_error_result({"error": str(exc)})
                finally:
                    if is_valid_request_id(req_id):
                        self._inproc_cancelled_ids.discard(req_id)
            elif method == "resources/list":
                result = {"resources": self.get_resources()}
            elif method == "resources/templates/list":
                result = {"resourceTemplates": self.get_resource_templates()}
            elif method == "resources/read":
                result = self.read_resource(params.get("uri"))
            elif method == "prompts/list":
                result = {"prompts": list_prompts()}
            elif method == "prompts/get":
                result = get_prompt(params.get("name"), params.get("arguments"))
            elif method == "logging/setLevel":
                self.mcp_logger.set_level(params.get("level"))
                result = {}
            else:
                return make_error_response(
                    req_id, ERR_METHOD_NOT_FOUND, f"Method not found: {method}"
                )
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except (ResourceNotFoundError, FileNotFoundError, LookupError) as exc:
            if method == "resources/read":
                return make_error_response(req_id, ERR_RESOURCE_NOT_FOUND, str(exc))
            return make_error_response(req_id, ERR_INTERNAL_ERROR, str(exc))
        except ValueError as exc:
            return make_error_response(req_id, ERR_INVALID_PARAMS, str(exc))
        except Exception as exc:
            return make_error_response(req_id, ERR_INTERNAL_ERROR, str(exc))


def main() -> None:
    """Run GoldPan MCP Server over stdio (NDJSON and Content-Length framing)."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)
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


__all__ = [
    "GoldPanMCPServer",
    "PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "main",
]
