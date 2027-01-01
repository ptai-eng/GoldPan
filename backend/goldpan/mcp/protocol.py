"""MCP protocol negotiation, JSON-RPC 2.0 transport, cancellation, logging, and progress plumbing (Tier 0)."""

import json
import os
import queue
import re
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, BinaryIO, NamedTuple

SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
LATEST_PROTOCOL_VERSION = "2025-11-25"
PROTOCOL_VERSION = LATEST_PROTOCOL_VERSION

MAX_CONTENT_LENGTH_BYTES = 64 * 1024 * 1024  # 64 MiB frame cap
MAX_CANCELLED_IDS = 256

ERR_PARSE_ERROR = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_RESOURCE_NOT_FOUND = -32002
ERR_INTERNAL_ERROR = -32603

LOG_LEVELS = (
    "debug",
    "info",
    "notice",
    "warning",
    "error",
    "critical",
    "alert",
    "emergency",
)

_RE_PROTOCOL_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

NotificationSink = Callable[[str, dict[str, Any]], None]
ProgressCallback = Callable[[float, float | None, str | None], None]


class RequestCancelledError(Exception):
    """Raised cooperatively when an in-flight MCP request is cancelled via notifications/cancelled."""


class _ParseErrorSentinel(NamedTuple):
    message: str
    framing: str


class _InboundMessage(NamedTuple):
    payload: Any
    framing: str


_EOF_SENTINEL = object()


def negotiate_protocol_version(requested: Any) -> str:
    """Echo a supported requested protocolVersion, otherwise return LATEST_PROTOCOL_VERSION."""
    if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS:
        return requested
    return LATEST_PROTOCOL_VERSION


def version_gte(version: str | None, minimum: str) -> bool:
    """Return True when an ISO-dated MCP protocol version is >= minimum."""
    if not isinstance(version, str) or not _RE_PROTOCOL_DATE.match(version):
        return False
    return version >= minimum


def make_error_response(
    req_id: Any,
    code: int,
    message: str,
    data: Any = None,
) -> dict[str, Any]:
    """Construct a standard JSON-RPC 2.0 error response."""
    err: dict[str, Any] = {"code": code, "message": str(message)}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def is_valid_request_id(value: Any) -> bool:
    """Return True if value is a JSON-RPC string or integer ID (excluding bool)."""
    return isinstance(value, (str, int)) and not isinstance(value, bool)


class MCPLogger:
    """Opt-in RFC 5424 logger emitting notifications/message only after logging/setLevel."""

    def __init__(self, sink: NotificationSink | None = None) -> None:
        self._sink = sink
        self._level_index: int | None = None
        self._lock = threading.Lock()

    def set_sink(self, sink: NotificationSink | None) -> None:
        with self._lock:
            self._sink = sink

    @property
    def level(self) -> str | None:
        with self._lock:
            if self._level_index is None:
                return None
            return LOG_LEVELS[self._level_index]

    def set_level(self, level: Any) -> str:
        if not isinstance(level, str):
            raise ValueError(
                f"Invalid log level: {level!r}. Expected one of {LOG_LEVELS}."
            )
        norm = level.strip().lower()
        if norm not in LOG_LEVELS:
            raise ValueError(
                f"Invalid log level: {level!r}. Expected one of {LOG_LEVELS}."
            )
        with self._lock:
            self._level_index = LOG_LEVELS.index(norm)
        return norm

    def log(
        self,
        level: str,
        data: Any,
        logger_name: str = "goldpan-mcp",
    ) -> None:
        norm = str(level).strip().lower()
        if norm not in LOG_LEVELS:
            return
        idx = LOG_LEVELS.index(norm)
        with self._lock:
            threshold = self._level_index
            sink = self._sink
        if threshold is None or sink is None or idx < threshold:
            return
        try:
            sink(
                "notifications/message",
                {
                    "level": norm,
                    "logger": logger_name,
                    "data": data,
                },
            )
        except Exception:
            # Never break tool execution due to notification transport errors
            return


class ProgressEmitter:
    """Opt-in strictly monotonic notifications/progress emitter with cooperative cancel polling."""

    def __init__(
        self,
        progress_token: Any = None,
        sink: NotificationSink | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        if is_valid_request_id(progress_token):
            self._token: str | int | None = progress_token
        else:
            self._token = None
        self._sink = sink
        self._cancel_check = cancel_check
        self._last_progress: float | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._token is not None and self._sink is not None

    def check_cancelled(self) -> None:
        if self._cancel_check is not None and self._cancel_check():
            raise RequestCancelledError("Request cancelled by client.")

    def __call__(
        self,
        progress: float,
        total: float | None = None,
        message: str | None = None,
    ) -> None:
        self.check_cancelled()
        with self._lock:
            if self._token is None or self._sink is None:
                return
            val = float(progress)
            if self._last_progress is not None and val <= self._last_progress:
                val = self._last_progress + 1e-6
            self._last_progress = val
            params: dict[str, Any] = {
                "progressToken": self._token,
                "progress": val,
            }
            if total is not None:
                params["total"] = float(total)
            if message is not None:
                params["message"] = str(message)
            sink = self._sink
        try:
            sink("notifications/progress", params)
        except Exception:
            return


class StdioTransport:
    """Deadlock-free JSON-RPC 2.0 stdio transport with reader-thread demux and cancellation.

    Supports both newline-delimited JSON (NDJSON) and ``Content-Length`` framing.
    Client responses to server-initiated requests (e.g., ``roots/list``) and
    ``notifications/cancelled`` are intercepted on the daemon reader thread so
    they never block behind a synchronous tool execution on the main loop.
    """

    def __init__(self, raw_stdin: BinaryIO, raw_stdout: BinaryIO) -> None:
        self._stdin = raw_stdin
        self._stdout = raw_stdout
        self._write_lock = threading.RLock()
        self._pending_lock = threading.Lock()
        self._pending_requests: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        self._srv_id_seq = 0
        self._cancel_lock = threading.Lock()
        self._cancelled_ids: OrderedDict[str | int, None] = OrderedDict()
        self._inbound_queue: queue.Queue[Any] = queue.Queue()
        self._eof_event = threading.Event()
        self._active_framing = "ndjson"
        self._reader_thread: threading.Thread | None = None
        self._win32_pipe_fd: int | None = None
        self._win32_pipe_handle: int | None = None
        self._win32_pipe_buf = bytearray()
        self._win32_pipe_eof = False
        self._init_win32_pipe()

    def _init_win32_pipe(self) -> None:
        """On Windows, detect anonymous/named pipe stdin so reads avoid blocking ReadFile IRPs.

        A synchronous ReadFile parked on fd 0 on Windows can deadlock lazy C-extension DLL loads
        (e.g. numpy/_multiarray_umath.pyd / OpenBLAS DllMain) until the next message arrives.
        """
        if sys.platform != "win32":
            return
        try:
            import ctypes
            import msvcrt

            fd = self._stdin.fileno()
            handle = msvcrt.get_osfhandle(fd)
            if ctypes.windll.kernel32.GetFileType(ctypes.c_void_p(handle)) == 3:
                self._win32_pipe_fd = fd
                self._win32_pipe_handle = handle
        except Exception:
            self._win32_pipe_fd = None
            self._win32_pipe_handle = None

    def _read_win32_pipe_chunk(self, max_bytes: int = 65536) -> bytes:
        """Poll PeekNamedPipe and read available bytes without holding a blocking ReadFile IRP."""
        import ctypes
        from ctypes import wintypes

        assert self._win32_pipe_fd is not None and self._win32_pipe_handle is not None
        kernel32 = ctypes.windll.kernel32
        avail = wintypes.DWORD(0)
        handle_arg = ctypes.c_void_p(self._win32_pipe_handle)
        while not self._eof_event.is_set():
            ok = kernel32.PeekNamedPipe(
                handle_arg, None, 0, None, ctypes.byref(avail), None
            )
            if not ok:
                self._win32_pipe_eof = True
                return b""
            if avail.value > 0:
                to_read = max(1, min(max_bytes, int(avail.value)))
                chunk = os.read(self._win32_pipe_fd, to_read)
                if not chunk:
                    self._win32_pipe_eof = True
                return chunk
            time.sleep(0.005)
        self._win32_pipe_eof = True
        return b""

    def _readline(self) -> bytes:
        if self._win32_pipe_fd is None:
            return self._stdin.readline()
        while True:
            nl = self._win32_pipe_buf.find(b"\n")
            if nl != -1:
                line = bytes(self._win32_pipe_buf[: nl + 1])
                del self._win32_pipe_buf[: nl + 1]
                return line
            if self._win32_pipe_eof:
                if self._win32_pipe_buf:
                    line = bytes(self._win32_pipe_buf)
                    self._win32_pipe_buf.clear()
                    return line
                return b""
            chunk = self._read_win32_pipe_chunk()
            if chunk:
                self._win32_pipe_buf.extend(chunk)

    @property
    def active_framing(self) -> str:
        return self._active_framing

    def set_active_framing(self, framing: str) -> None:
        if framing in ("ndjson", "content_length"):
            self._active_framing = framing

    def start(self) -> None:
        if self._reader_thread is not None:
            return
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="goldpan-mcp-stdin-reader",
            daemon=True,
        )
        self._reader_thread.start()

    def next_message(self) -> Any:
        """Block until the next inbound request, notification, _ParseErrorSentinel, or _EOF_SENTINEL."""
        return self._inbound_queue.get()

    def is_eof(self, item: Any) -> bool:
        return item is _EOF_SENTINEL

    def is_parse_error(self, item: Any) -> bool:
        return isinstance(item, _ParseErrorSentinel)

    def mark_cancelled(self, request_id: str | int) -> None:
        with self._cancel_lock:
            self._cancelled_ids[request_id] = None
            self._cancelled_ids.move_to_end(request_id)
            while len(self._cancelled_ids) > MAX_CANCELLED_IDS:
                self._cancelled_ids.popitem(last=False)

    def is_cancelled(self, request_id: Any) -> bool:
        if not is_valid_request_id(request_id):
            return False
        with self._cancel_lock:
            return request_id in self._cancelled_ids

    def clear_cancelled(self, request_id: Any) -> None:
        if not is_valid_request_id(request_id):
            return
        with self._cancel_lock:
            self._cancelled_ids.pop(request_id, None)

    def write_frame(self, payload: dict[str, Any], framing: str | None = None) -> None:
        mode = framing or self._active_framing
        out_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        with self._write_lock:
            try:
                if mode == "content_length":
                    header = f"Content-Length: {len(out_bytes)}\r\n\r\n".encode("ascii")
                    self._stdout.write(header + out_bytes)
                else:
                    self._stdout.write(out_bytes + b"\n")
                self._stdout.flush()
            except OSError:
                self._eof_event.set()

    def send_notification(
        self, method: str, params: dict[str, Any] | None = None
    ) -> None:
        frame: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            frame["params"] = params
        self.write_frame(frame)

    def send_request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = 2.0,
    ) -> Any:
        if self._eof_event.is_set():
            raise TimeoutError(
                f"stdin closed before server request '{method}' could receive a response."
            )
        with self._pending_lock:
            self._srv_id_seq += 1
            srv_id = f"goldpan-srv-{self._srv_id_seq}"
            event = threading.Event()
            holder: dict[str, Any] = {}
            self._pending_requests[srv_id] = (event, holder)

        frame: dict[str, Any] = {"jsonrpc": "2.0", "id": srv_id, "method": method}
        if params is not None:
            frame["params"] = params
        self.write_frame(frame)

        event.wait(timeout=max(0.05, float(timeout)))
        with self._pending_lock:
            self._pending_requests.pop(srv_id, None)

        if "response" not in holder:
            raise TimeoutError(
                f"Timed out waiting for client response to '{method}' after {timeout:.2f}s."
            )
        resp = holder["response"]
        if "error" in resp and resp["error"] is not None:
            raise RuntimeError(
                f"Client returned error for '{method}': {resp['error']}"
            )
        return resp.get("result")

    def _wake_all_pending(self) -> None:
        with self._pending_lock:
            for event, _ in self._pending_requests.values():
                event.set()

    def _drain_headers(self) -> None:
        while True:
            hdr = self._readline()
            if not hdr or hdr.strip() == b"":
                break

    def _reader_loop(self) -> None:
        try:
            while True:
                line = self._readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue

                framing = "ndjson"
                if stripped.lower().startswith(b"content-length:"):
                    framing = "content_length"
                    raw_len = stripped.split(b":", 1)[1].strip()
                    self._drain_headers()
                    try:
                        length = int(raw_len)
                    except ValueError:
                        self._inbound_queue.put(
                            _ParseErrorSentinel(
                                f"Invalid Content-Length header: {raw_len!r}",
                                framing,
                            )
                        )
                        break
                    if length <= 0 or length > MAX_CONTENT_LENGTH_BYTES:
                        self._inbound_queue.put(
                            _ParseErrorSentinel(
                                f"Content-Length out of allowed range (1..{MAX_CONTENT_LENGTH_BYTES}): {length}",
                                framing,
                            )
                        )
                        break
                    body = self._read_exact(length)
                    if len(body) < length:
                        self._inbound_queue.put(
                            _ParseErrorSentinel(
                                "Truncated Content-Length frame before EOF.",
                                framing,
                            )
                        )
                        break
                else:
                    body = stripped

                try:
                    msg = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._inbound_queue.put(
                        _ParseErrorSentinel(f"Parse error: {exc}", framing)
                    )
                    continue

                if isinstance(msg, dict):
                    has_method = "method" in msg
                    has_id = "id" in msg and msg["id"] is not None
                    is_response = (
                        not has_method
                        and has_id
                        and ("result" in msg or "error" in msg)
                    )
                    if is_response:
                        key = str(msg["id"])
                        with self._pending_lock:
                            entry = self._pending_requests.get(key)
                            if entry is not None:
                                ev, holder = entry
                                holder["response"] = msg
                                ev.set()
                        continue

                    if (
                        msg.get("method") == "notifications/cancelled"
                        and not has_id
                    ):
                        params = msg.get("params")
                        if isinstance(params, dict):
                            target_id = params.get("requestId")
                            if is_valid_request_id(target_id):
                                self.mark_cancelled(target_id)
                        continue

                self._inbound_queue.put(_InboundMessage(msg, framing))
        except Exception:
            pass
        finally:
            self._eof_event.set()
            self._wake_all_pending()
            self._inbound_queue.put(_EOF_SENTINEL)

    def _read_exact(self, length: int) -> bytes:
        chunks: list[bytes] = []
        remaining = length
        if self._win32_pipe_fd is not None:
            while remaining > 0:
                if self._win32_pipe_buf:
                    take = min(remaining, len(self._win32_pipe_buf))
                    chunks.append(bytes(self._win32_pipe_buf[:take]))
                    del self._win32_pipe_buf[:take]
                    remaining -= take
                    continue
                if self._win32_pipe_eof:
                    break
                chunk = self._read_win32_pipe_chunk(remaining)
                if chunk:
                    chunks.append(chunk)
                    remaining -= len(chunk)
            return b"".join(chunks)
        while remaining > 0:
            chunk = self._stdin.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)
