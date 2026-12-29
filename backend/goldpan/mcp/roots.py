"""Workspace filesystem sandbox using GOLDPAN_ROOTS_MODE, GOLDPAN_ALLOWED_ROOTS, and MCP roots (Tier 0)."""

import contextlib
import json
import os
import re
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

VALID_ROOTS_MODES = ("off", "advisory", "enforce")
DEFAULT_ROOTS_TIMEOUT_S = 2.0

_RE_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
_RE_POSIX_SPLIT = re.compile(r":(?!//)")
_RE_CTRL_CHARS = re.compile(r"[\x00-\x1f]")


class RootsAccessDeniedError(PermissionError):
    """Raised when a local path violates the active workspace roots sandbox in enforce mode."""


def _validate_windows_ads(raw_str: str) -> None:
    """Reject Windows NTFS Alternate Data Streams while allowing extended-length prefixes."""
    s = raw_str
    lower = s.lower()
    if lower.startswith(("\\\\?\\unc\\", "\\\\.\\unc\\")):
        remainder = s[8:]
        if ":" in remainder:
            raise RootsAccessDeniedError(
                f"Blocked Windows NTFS Alternate Data Stream path: {raw_str!r}"
            )
        return
    if s.startswith(("\\\\?\\", "\\\\.\\")):
        s = s[4:]
    if _RE_DRIVE_PREFIX.match(s):
        if ":" in s[2:]:
            raise RootsAccessDeniedError(
                f"Blocked Windows NTFS Alternate Data Stream path: {raw_str!r}"
            )
    elif ":" in s:
        raise RootsAccessDeniedError(
            f"Blocked Windows NTFS Alternate Data Stream path: {raw_str!r}"
        )


def parse_file_uri(uri: str) -> Path:
    """Parse a ``file://`` URI into a local OS ``Path`` with traversal & NUL validation."""
    if not isinstance(uri, str) or not uri.strip():
        raise ValueError(f"Invalid file URI: {uri!r}")
    if _RE_CTRL_CHARS.search(uri):
        raise ValueError(f"Control character in file URI: {uri!r}")

    parsed = urlsplit(uri.strip())
    if parsed.scheme.lower() != "file":
        raise ValueError(f"Unsupported URI scheme for workspace root: {uri!r}")
    if parsed.query or parsed.fragment:
        raise ValueError(f"Query or fragment not allowed in root file URI: {uri!r}")

    netloc = parsed.netloc
    if netloc and netloc.lower() != "localhost":
        if "@" in netloc:
            raise ValueError(f"Userinfo not allowed in root file URI: {uri!r}")
        if os.name == "nt":
            if _RE_DRIVE_PREFIX.fullmatch(netloc):
                local_path = f"{netloc}{url2pathname(parsed.path)}"
            elif ":" not in netloc:
                local_path = f"\\\\{netloc}{url2pathname(parsed.path)}"
            else:
                raise ValueError(f"Unsupported remote host in file URI: {uri!r}")
        else:
            raise ValueError(f"Non-local host not allowed in file URI: {uri!r}")
    else:
        local_path = url2pathname(parsed.path)

    if _RE_CTRL_CHARS.search(local_path):
        raise ValueError(f"Decoded control character in file URI: {uri!r}")
    if not local_path:
        raise ValueError(f"Empty path in file URI: {uri!r}")
    if os.name == "nt":
        _validate_windows_ads(local_path)
    return Path(local_path)


def parse_allowed_roots_env(raw: str | None) -> list[str]:
    """Parse ``GOLDPAN_ALLOWED_ROOTS`` supporting JSON arrays, `;`, and POSIX `:(?!//)` splits."""
    if not raw or not str(raw).strip():
        return []
    text = str(raw).strip()

    entries: list[str]
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
            raise ValueError("GOLDPAN_ALLOWED_ROOTS JSON value must be a list of strings.")
        entries = parsed
    elif ";" in text or os.name == "nt":
        entries = text.split(";")
    else:
        entries = _RE_POSIX_SPLIT.split(text)

    resolved: list[str] = []
    for item in entries:
        cleaned = item.strip().strip('"').strip("'")
        if not cleaned:
            continue
        if cleaned.lower().startswith("file://"):
            p = parse_file_uri(cleaned)
        else:
            if _RE_CTRL_CHARS.search(cleaned):
                raise ValueError(f"Control character in allowed root: {cleaned!r}")
            if os.name == "nt":
                _validate_windows_ads(cleaned)
            p = Path(cleaned)
        resolved.append(_normalize_real_path(os.fspath(p)))
    return resolved


def _normalize_real_path(path_str: str) -> str:
    """Resolve symlinks and strip Windows ``\\\\?\\`` prefixes for consistent commonpath checks."""
    resolved = os.path.realpath(os.path.abspath(path_str))
    if os.name == "nt":
        lower = resolved.lower()
        if lower.startswith("\\\\?\\unc\\"):
            resolved = "\\\\" + resolved[8:]
        elif resolved.startswith("\\\\?\\"):
            resolved = resolved[4:]
    return resolved


def _is_within_roots(candidate_norm: str, roots_norm: list[str]) -> bool:
    for root in roots_norm:
        try:
            if os.path.commonpath([candidate_norm, root]) == root:
                return True
        except ValueError:
            # Cross-drive paths on Windows (e.g., C: vs D:)
            continue
    return False


class WorkspaceRootsGuard:
    """Enforces or advises on local filesystem workspace boundaries.

    Modes (``GOLDPAN_ROOTS_MODE``):
    - ``off``: disable sandbox checks and never call ``roots/list``.
    - ``advisory``: default when only client ``capabilities.roots`` is present;
      logs warnings and returns ``advisory_warnings`` for ``residual_unknowns``.
    - ``enforce``: default when ``GOLDPAN_ALLOWED_ROOTS`` is set; strictly enforces
      configured roots (intersection ``in_env AND in_client`` when both are active)
      and fails closed on ``roots/list`` timeout, error, missing fetcher, or empty list.
    """

    def __init__(
        self,
        allowed_roots: Sequence[str | Path] | str | None = None,
        roots_mode: str | None = None,
        roots_fetcher: Callable[[], list[dict[str, Any]]] | None = None,
        timeout_s: float | None = None,
        logger_fn: Callable[[str, Any], None] | None = None,
        *,
        transport_supports_roots: bool = True,
    ) -> None:
        if allowed_roots is None:
            env_list = parse_allowed_roots_env(os.environ.get("GOLDPAN_ALLOWED_ROOTS"))
        elif isinstance(allowed_roots, str):
            env_list = parse_allowed_roots_env(allowed_roots)
        else:
            env_list = []
            for item in allowed_roots:
                s = os.fspath(item).strip()
                if not s:
                    continue
                if s.lower().startswith("file://"):
                    p = parse_file_uri(s)
                else:
                    if os.name == "nt":
                        _validate_windows_ads(s)
                    p = Path(s)
                env_list.append(_normalize_real_path(os.fspath(p)))

        self.env_roots: list[str] | None = env_list if env_list else None

        raw_mode = roots_mode if roots_mode is not None else os.environ.get("GOLDPAN_ROOTS_MODE")
        if raw_mode is None or not str(raw_mode).strip():
            self.mode = "enforce" if self.env_roots is not None else "advisory"
        else:
            norm_mode = str(raw_mode).strip().lower()
            if norm_mode not in VALID_ROOTS_MODES:
                raise ValueError(
                    f"Invalid GOLDPAN_ROOTS_MODE: {raw_mode!r}. Expected one of {VALID_ROOTS_MODES}."
                )
            self.mode = norm_mode

        if timeout_s is None:
            env_timeout = os.environ.get("GOLDPAN_ROOTS_TIMEOUT_S")
            try:
                self.timeout_s = (
                    float(env_timeout) if env_timeout else DEFAULT_ROOTS_TIMEOUT_S
                )
            except ValueError:
                self.timeout_s = DEFAULT_ROOTS_TIMEOUT_S
        else:
            self.timeout_s = float(timeout_s)

        self.roots_fetcher = roots_fetcher
        self._logger_fn = logger_fn
        self.transport_supports_roots = bool(transport_supports_roots)
        self._lock = threading.RLock()
        self.client_supports_roots = False
        self.client_roots_stale = False
        self.client_roots: list[str] | None = None
        self._client_fetch_error: str | None = None
        self._transport_roots_advisory: str | None = None

    def clone_for_request(
        self, *, transport_supports_roots: bool | None = None
    ) -> "WorkspaceRootsGuard":
        """Create an isolated per-request / per-task snapshot sharing policy config."""
        use_transport_roots = (
            self.transport_supports_roots
            if transport_supports_roots is None
            else bool(transport_supports_roots)
        )
        cloned = WorkspaceRootsGuard(
            allowed_roots=list(self.env_roots) if self.env_roots is not None else [],
            roots_mode=self.mode,
            roots_fetcher=self.roots_fetcher if use_transport_roots else None,
            timeout_s=self.timeout_s,
            logger_fn=self._logger_fn,
            transport_supports_roots=use_transport_roots,
        )
        if not self.env_roots:
            cloned.env_roots = None
        if use_transport_roots:
            with self._lock:
                cloned.client_supports_roots = self.client_supports_roots
                cloned.client_roots_stale = self.client_roots_stale
                cloned.client_roots = (
                    list(self.client_roots) if self.client_roots is not None else None
                )
                cloned._client_fetch_error = self._client_fetch_error
                cloned._transport_roots_advisory = self._transport_roots_advisory
        return cloned

    @property
    def is_enforced(self) -> bool:
        if self.mode != "enforce":
            return False
        return (
            self.env_roots is not None
            or self.client_supports_roots
            or not self.transport_supports_roots
        )

    def set_roots_fetcher(
        self, fetcher: Callable[[], list[dict[str, Any]]] | None
    ) -> None:
        with self._lock:
            self.roots_fetcher = fetcher

    def set_logger_fn(self, logger_fn: Callable[[str, Any], None] | None) -> None:
        with self._lock:
            self._logger_fn = logger_fn

    def _emit_warning(self, message: str) -> None:
        with self._lock:
            fn = self._logger_fn
        if fn is not None:
            with contextlib.suppress(Exception):
                fn("warning", message)

    def on_client_capabilities(self, capabilities: Any) -> None:
        caps = capabilities if isinstance(capabilities, dict) else {}
        roots_cap = caps.get("roots")
        advertised = (
            roots_cap is not None
            and isinstance(roots_cap, (dict, bool))
            and bool(roots_cap is not False)
        )
        with self._lock:
            if not self.transport_supports_roots:
                self.client_supports_roots = False
                self.client_roots_stale = False
                self.client_roots = None
                self._client_fetch_error = None
                if advertised:
                    self._transport_roots_advisory = (
                        "Client advertised capabilities.roots over a stateless transport "
                        "that does not support server-initiated roots/list; "
                        "enforcing GOLDPAN_ALLOWED_ROOTS only."
                    )
                else:
                    self._transport_roots_advisory = None
                return
            self.client_supports_roots = advertised
            if self.client_supports_roots:
                self.client_roots_stale = True
                self.client_roots = None
                self._client_fetch_error = None

    def mark_stale(self) -> None:
        with self._lock:
            if self.client_supports_roots:
                self.client_roots_stale = True

    def _refresh_client_roots(self) -> list[str]:
        warnings: list[str] = []
        with self._lock:
            self.client_roots_stale = False
            fetcher = self.roots_fetcher
        if fetcher is None:
            err = "Client advertised capabilities.roots, but no roots_fetcher transport is attached."
            with self._lock:
                self._client_fetch_error = err
                self.client_roots = None
            if self.mode == "enforce":
                raise RootsAccessDeniedError(err)
            self._emit_warning(err)
            warnings.append(f"Workspace roots advisory: {err}")
            return warnings

        try:
            raw_roots = fetcher()
            if not isinstance(raw_roots, list):
                raise ValueError("roots/list response did not provide a list of roots.")
            parsed_roots: list[str] = []
            for entry in raw_roots:
                if not isinstance(entry, dict):
                    continue
                uri = entry.get("uri")
                if not isinstance(uri, str) or not uri.strip():
                    continue
                p = parse_file_uri(uri)
                parsed_roots.append(_normalize_real_path(os.fspath(p)))
            with self._lock:
                self.client_roots = parsed_roots
                self._client_fetch_error = None
        except RootsAccessDeniedError:
            raise
        except Exception as exc:
            err = f"Failed to fetch client workspace roots via roots/list: {exc}"
            with self._lock:
                self._client_fetch_error = err
                self.client_roots = None
            if self.mode == "enforce":
                raise RootsAccessDeniedError(err) from exc
            self._emit_warning(err)
            warnings.append(f"Workspace roots advisory: {err}")
        return warnings

    def validate_path(self, raw_path: str | Path) -> tuple[Path, list[str]]:
        """Validate a local path against active workspace roots.

        Returns ``(resolved_path, advisory_warnings)``. Raises ``RootsAccessDeniedError``
        in ``enforce`` mode when out-of-root or on NTFS ADS / roots-fetch failure.
        """
        raw_str = os.fspath(raw_path)
        if not raw_str or "\x00" in raw_str:
            raise ValueError("Invalid local path: empty or contains NUL byte.")
        if self.mode == "off":
            return Path(_normalize_real_path(raw_str)), []

        if os.name == "nt":
            _validate_windows_ads(raw_str)

        advisory_warnings: list[str] = []
        if not self.transport_supports_roots:
            with self._lock:
                if self._transport_roots_advisory:
                    advisory_warnings.append(self._transport_roots_advisory)
            if self.mode == "enforce" and self.env_roots is None:
                raise RootsAccessDeniedError(
                    "Access denied: GOLDPAN_ROOTS_MODE=enforce on stateless HTTP requires GOLDPAN_ALLOWED_ROOTS."
                )

        with self._lock:
            supports_roots = self.client_supports_roots
            is_stale = self.client_roots_stale
            cached_roots = (
                list(self.client_roots) if self.client_roots is not None else None
            )
            fetch_err = self._client_fetch_error

        if supports_roots and is_stale:
            advisory_warnings.extend(self._refresh_client_roots())
            with self._lock:
                cached_roots = (
                    list(self.client_roots) if self.client_roots is not None else None
                )
        elif supports_roots and cached_roots is None and fetch_err is not None:
            if self.mode == "enforce":
                raise RootsAccessDeniedError(fetch_err)
            advisory_warnings.append(f"Workspace roots advisory: {fetch_err}")

        resolved_str = _normalize_real_path(raw_str)
        cand_norm = os.path.normcase(resolved_str)

        if self.env_roots is not None:
            env_norm = [os.path.normcase(r) for r in self.env_roots]
            if not _is_within_roots(cand_norm, env_norm):
                msg = f"Access denied: path '{resolved_str}' is outside GOLDPAN_ALLOWED_ROOTS."
                if self.mode == "enforce":
                    raise RootsAccessDeniedError(msg)
                self._emit_warning(msg)
                advisory_warnings.append(f"Workspace roots advisory: {msg}")

        if supports_roots and cached_roots is not None:
            client_norm = [os.path.normcase(r) for r in cached_roots]
            if not _is_within_roots(cand_norm, client_norm):
                msg = (
                    f"Access denied: path '{resolved_str}' is outside client workspace roots."
                    if client_norm
                    else "Access denied: client reported empty workspace roots list."
                )
                if self.mode == "enforce":
                    raise RootsAccessDeniedError(msg)
                self._emit_warning(msg)
                advisory_warnings.append(f"Workspace roots advisory: {msg}")

        return Path(resolved_str), advisory_warnings


def is_path_within_dir(candidate: str | Path, base_dir: str | Path) -> bool:
    """Return True iff candidate resolves inside base_dir using normcase + realpath + commonpath."""
    try:
        cand_norm = os.path.normcase(_normalize_real_path(os.fspath(candidate)))
        base_norm = os.path.normcase(_normalize_real_path(os.fspath(base_dir)))
        return os.path.commonpath([cand_norm, base_norm]) == base_norm
    except ValueError:
        return False
