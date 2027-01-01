"""Pure helper utilities and shared KB URI/ID security primitives for GoldPan MCP (Tier 0)."""

import inspect
import os
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote, urlsplit

from ..core.pipeline import GoldPanPipeline
from ..core.schemas import FirewallReport
from ..filters.heuristic_filter import HeuristicFilter
from ..formatters.markdown_formatter import AIFriendlyMarkdownFormatter
from ..kb.workspaces import DEFAULT_WORKSPACE, normalize_workspace

VALID_FIREWALL_MODES = ("sanitize", "audit", "strict")

_RE_KB_DOC_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_RE_CHUNK_INDEX = re.compile(r"^\d{1,6}$")
_RE_CTRL_CHARS = re.compile(r"[\x00-\x1f]")
_RESERVED_KB_DOC_IDS = frozenset({"outline", "chunk"})

ProgressCallback = Callable[[float, float | None, str | None], None]


def is_real_chroma_manager(obj: Any) -> bool:
    """Return True iff ``obj`` is a real ``ChromaManager`` instance (bare-wheel safe)."""
    try:
        from ..kb.chroma_manager import ChromaManager
    except ImportError:
        return False
    return isinstance(obj, ChromaManager)


def call_chroma_ws(
    chroma: Any,
    method_name: str,
    *args: Any,
    workspace: str = DEFAULT_WORKSPACE,
    **kwargs: Any,
) -> Any:
    """Fail-closed adapter forwarding ``workspace=`` to ``ChromaManager`` and compatible fakes.

    On real ``ChromaManager`` instances, ``workspace=`` is always passed unconditionally.
    Only for non-``ChromaManager`` test fakes whose method signature lacks ``workspace``
    is the keyword omitted when ``workspace == "default"``; non-default workspaces raise ``TypeError``.
    """
    ws = normalize_workspace(workspace)
    method = getattr(chroma, method_name)
    if is_real_chroma_manager(chroma):
        return method(*args, workspace=ws, **kwargs)
    try:
        sig = inspect.signature(method)
        accepts_ws = "workspace" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_ws = False
    if accepts_ws:
        return method(*args, workspace=ws, **kwargs)
    if ws == DEFAULT_WORKSPACE:
        return method(*args, **kwargs)
    raise TypeError(
        f"{type(chroma).__name__}.{method_name} does not accept workspace={ws!r}."
    )


class ResourceNotFoundError(LookupError):
    """Raised when a valid GoldPan resource URI cannot be located (mapped to JSON-RPC -32002)."""


def validate_kb_doc_id(raw: str) -> str:
    """Validate a KB document_id against traversal, control chars, and unsafe characters."""
    if not isinstance(raw, str):
        raise ValueError(f"Invalid KB document_id: {raw!r}")
    if _RE_CTRL_CHARS.search(raw):
        raise ValueError(f"Control character in KB document_id: {raw!r}")
    if "%" in raw:
        raise ValueError(f"Percent-encoding not allowed in KB document_id: {raw!r}")
    cleaned = raw.strip()
    if cleaned in ("", ".", "..") or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"Invalid KB document_id: {raw!r}")
    if cleaned.lower() in _RESERVED_KB_DOC_IDS:
        raise ValueError(f"Reserved KB document_id not allowed: {raw!r}")
    if not _RE_KB_DOC_ID.match(cleaned):
        raise ValueError(f"Invalid KB document_id format: {raw!r}")
    return cleaned


def parse_goldpan_uri(uri: str) -> tuple[str | None, ...]:
    """Strictly parse and validate a ``goldpan://`` resource URI before percent-decoding.

    Allowed routes (distinguishing implicit ``None`` vs explicit workspace ``str``):
    - ``("kb", ws_or_none, doc_id)``
    - ``("kb", ws_or_none, doc_id, "outline")``
    - ``("kb", ws_or_none, doc_id, "chunk", index_str)``
    - ``("doctor", "status")``
    """
    if not isinstance(uri, str) or not uri.strip():
        raise ValueError("Resource 'uri' must be a non-empty string.")
    if _RE_CTRL_CHARS.search(uri):
        raise ValueError(f"Control character in resource URI: {uri!r}")

    parsed = urlsplit(uri)
    if parsed.scheme != "goldpan":
        raise ValueError(f"Unsupported resource URI scheme: {uri!r}")
    if parsed.query or parsed.fragment:
        raise ValueError(f"Query/fragment not allowed in resource URI: {uri!r}")
    if parsed.netloc not in ("kb", "doctor"):
        raise ValueError(f"Unsupported resource namespace: {uri!r}")

    raw_path = parsed.path
    if not raw_path.startswith("/") or raw_path == "/":
        raise ValueError(f"Incomplete resource URI: {uri!r}")
    raw_segments = raw_path[1:].split("/")
    decoded_segments: list[str] = []
    for seg in raw_segments:
        if not seg or seg in (".", "..") or "\\" in seg or _RE_CTRL_CHARS.search(seg):
            raise ValueError(f"Invalid segment in resource URI: {uri!r}")
        unq = unquote(seg)
        if (
            not unq
            or unq in (".", "..")
            or "/" in unq
            or "\\" in unq
            or _RE_CTRL_CHARS.search(unq)
            or "%" in seg
        ):
            raise ValueError(f"Traversal or unsafe encoding in resource URI: {uri!r}")
        decoded_segments.append(unq)

    if parsed.netloc == "doctor":
        if decoded_segments == ["status"]:
            return ("doctor", "status")
        raise ValueError(f"Unsupported doctor resource URI: {uri!r}")

    # netloc == "kb"
    n_seg = len(decoded_segments)
    if n_seg == 1:
        return ("kb", None, validate_kb_doc_id(decoded_segments[0]))
    if n_seg == 2:
        first, second = decoded_segments
        if second == "outline":
            return ("kb", None, validate_kb_doc_id(first), "outline")
        return ("kb", normalize_workspace(first), validate_kb_doc_id(second))
    if n_seg == 3:
        first, second, third = decoded_segments
        if second == "chunk":
            if not _RE_CHUNK_INDEX.match(third):
                raise ValueError(f"Invalid chunk index in resource URI: {uri!r}")
            return ("kb", None, validate_kb_doc_id(first), "chunk", third)
        if third == "outline":
            return (
                "kb",
                normalize_workspace(first),
                validate_kb_doc_id(second),
                "outline",
            )
        raise ValueError(f"Unsupported KB resource URI: {uri!r}")
    if n_seg == 4 and decoded_segments[2] == "chunk":
        ws_raw, doc_raw, _, idx_str = decoded_segments
        if not _RE_CHUNK_INDEX.match(idx_str):
            raise ValueError(f"Invalid chunk index in resource URI: {uri!r}")
        return ("kb", normalize_workspace(ws_raw), validate_kb_doc_id(doc_raw), "chunk", idx_str)
    raise ValueError(f"Unsupported KB resource URI: {uri!r}")


def _validate_firewall_mode(mode: Any) -> str:
    normalized = str(mode if mode is not None else "sanitize").strip().lower()
    if normalized not in VALID_FIREWALL_MODES:
        raise ValueError(
            f"Invalid 'firewall_mode': {mode!r}. Expected one of {VALID_FIREWALL_MODES}."
        )
    return normalized


def _firewall_metadata_fields(report: FirewallReport) -> dict[str, Any]:
    return {
        "firewall_mode": report.mode,
        "firewall_risk_score": float(report.risk_score),
        "firewall_is_suspicious": bool(report.is_suspicious),
        "firewall_signals": ",".join(report.signals),
    }


def _firewall_report_from_metadata(
    meta: dict[str, Any] | None,
) -> tuple[FirewallReport | None, bool]:
    if not isinstance(meta, dict):
        return None, False
    keys = (
        "firewall_mode",
        "firewall_risk_score",
        "firewall_is_suspicious",
        "firewall_signals",
    )
    if not any(k in meta for k in keys):
        return None, False
    raw_signals = meta.get("firewall_signals", "")
    if isinstance(raw_signals, str):
        signals = [
            s.strip()
            for s in raw_signals.split(",")
            if s.strip() and s.strip().lower() != "none"
        ]
    elif isinstance(raw_signals, list):
        signals = [str(s) for s in raw_signals if s]
    else:
        signals = []
    return (
        FirewallReport(
            mode=str(meta.get("firewall_mode") or "sanitize"),
            risk_score=float(meta.get("firewall_risk_score") or 0.0),
            is_suspicious=bool(meta.get("firewall_is_suspicious", False)),
            signals=signals,
        ),
        True,
    )


def _aggregate_firewall_reports(
    reports: list[FirewallReport], default_mode: str = "sanitize"
) -> FirewallReport:
    if not reports:
        return FirewallReport(mode=default_mode)
    seen: set[str] = set()
    signals: list[str] = []
    for rep in reports:
        for sig in rep.signals:
            if sig and sig not in seen:
                seen.add(sig)
                signals.append(sig)
    return FirewallReport(
        mode=reports[0].mode or default_mode,
        risk_score=max(float(rep.risk_score) for rep in reports),
        is_suspicious=any(rep.is_suspicious for rep in reports),
        sanitized_count=sum(int(rep.sanitized_count) for rep in reports),
        signals=signals,
    )


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def _build_pipeline(
    source: str,
    api_key: str | None = None,
    use_playwright_fallback: bool = True,
    firewall_mode: str = "sanitize",
    enable_ocr: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> GoldPanPipeline:
    if _is_url(source):
        from ..extractors.web_extractor import HybridWebExtractor

        extractor = HybridWebExtractor(
            use_playwright_fallback=use_playwright_fallback,
            firewall_mode=firewall_mode,
            progress_callback=progress_callback,
        )
    else:
        ext = os.path.splitext(source)[1].lower()
        if ext in [".txt", ".csv", ".json", ".md", ".xml"]:
            from ..extractors.liteparse_wrapper import LiteParseExtractor

            extractor = LiteParseExtractor()
        else:
            from ..extractors.markitdown_wrapper import MarkItDownExtractor

            extractor = MarkItDownExtractor(
                api_key=api_key,
                firewall_mode=firewall_mode,
                enable_ocr=enable_ocr,
                progress_callback=progress_callback,
            )

    from ..filters.semantic_router import SemanticRouterFilter

    pipeline = GoldPanPipeline(extractor=extractor)
    pipeline.add_filter(HeuristicFilter())
    pipeline.add_filter(SemanticRouterFilter(api_key=api_key))
    pipeline.set_formatter(AIFriendlyMarkdownFormatter(firewall_mode=firewall_mode))
    return pipeline
