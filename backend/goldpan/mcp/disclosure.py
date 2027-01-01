"""Progressive document disclosure: bounded LRU handle cache, outline parser, and slicing (Tier 1)."""

import base64
import bisect
import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..core.schemas import FirewallReport
from ..extractors.liteparse_wrapper import _read_text_with_fallback
from ..filters.vn_encoding import normalize_vietnamese_text
from ..firewall.context_firewall import (
    AgentContextFirewall,
    build_provenance_meta,
    spotlight_untrusted_content,
)
from ..kb.chunker import (
    _RE_CHUONG,
    _RE_DIEU,
    _RE_MUC,
    _RE_PHAN,
    extract_legal_metadata,
)
from ..kb.workspaces import (
    DEFAULT_WORKSPACE,
    normalize_workspace,
    resolve_workspace_kb_dir,
)
from .helpers import (
    ProgressCallback,
    _aggregate_firewall_reports,
    _approx_tokens,
    _build_pipeline,
    _firewall_report_from_metadata,
    _is_url,
    _validate_firewall_mode,
    call_chroma_ws,
    is_real_chroma_manager,
    parse_goldpan_uri,
    validate_kb_doc_id,
)
from .roots import WorkspaceRootsGuard, is_path_within_dir

DEFAULT_CACHE_MAX_DOCS = 16
DEFAULT_CACHE_MAX_BYTES = 32 * 1024 * 1024  # 32 MiB
DEFAULT_URL_TTL_SECONDS = 300.0
MAX_OCR_PREVIEW_PAGES = 25
MAX_SLICE_PAGE_RANGE = 25

_RE_MD_HEADER_6 = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
_RE_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_RE_PAGE_RANGE = re.compile(r"^\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*$")


@dataclass
class PageSpan:
    page_number: int  # 1-based
    start_char: int
    end_char: int


@dataclass
class OutlineSection:
    section_id: str
    level: int
    title: str
    breadcrumb: str
    start_char: int
    end_char: int
    char_count: int
    estimated_tokens: int
    page_start: int | None = None
    page_end: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "level": self.level,
            "title": self.title,
            "breadcrumb": self.breadcrumb,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "char_count": self.char_count,
            "estimated_tokens": self.estimated_tokens,
            "page_start": self.page_start,
            "page_end": self.page_end,
        }


@dataclass
class CachedDocument:
    handle_id: str
    source: str
    source_kind: str  # "local" | "url" | "kb"
    source_type: str  # "markdown" | "text" | "pdf" | "url" | "kb" | ...
    title: str
    text: str
    firewall_mode: str
    firewall_report: FirewallReport
    legal_metadata: dict[str, str]
    sections: list[OutlineSection]
    page_spans: list[PageSpan] = field(default_factory=list)
    total_pages: int | None = None
    resolved_path: str | None = None
    is_scanned_pdf: bool = False
    enable_ocr: bool = True
    ocr_pages: dict[int, str] = field(default_factory=dict)
    ocr_page_reports: dict[int, FirewallReport] = field(default_factory=dict)
    ocr_backend: str | None = None
    stat_mtime_ns: int | None = None
    stat_size: int | None = None
    kb_doc_id: str | None = None
    kb_workspace: str | None = None
    kb_chunk_count: int | None = None
    kb_physical_mtime_ns: int | None = None
    use_playwright_fallback: bool = True
    created_at: float = 0.0
    completeness: str = "complete"
    residual_unknowns: list[str] = field(default_factory=list)
    cache_status: str = "miss"
    _lock: threading.RLock = field(
        default_factory=threading.RLock, repr=False, compare=False
    )

    def approx_bytes(self) -> int:
        with self._lock:
            ocr_bytes = sum(len(v.encode("utf-8")) for v in self.ocr_pages.values())
            return len(self.text.encode("utf-8")) + ocr_bytes


class DocumentHandleCache:
    """Thread-safe bounded in-memory LRU cache for parsed document handles (zero disk pollution)."""

    def __init__(
        self,
        max_docs: int | None = None,
        max_bytes: int | None = None,
    ) -> None:
        if max_docs is None:
            env_docs = os.environ.get("GOLDPAN_CACHE_MAX_DOCS")
            max_docs = int(env_docs) if env_docs else DEFAULT_CACHE_MAX_DOCS
        if max_bytes is None:
            env_bytes = os.environ.get("GOLDPAN_CACHE_MAX_BYTES")
            max_bytes = int(env_bytes) if env_bytes else DEFAULT_CACHE_MAX_BYTES
        self.max_docs = max(1, int(max_docs))
        self.max_bytes = max(1024, int(max_bytes))
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, tuple[CachedDocument, int]] = OrderedDict()
        self._total_bytes = 0

    def get(self, handle_id: str) -> CachedDocument | None:
        with self._lock:
            item = self._entries.get(handle_id)
            if item is None:
                return None
            self._entries.move_to_end(handle_id)
            return item[0]

    def put(self, doc: CachedDocument) -> str:
        size = doc.approx_bytes()
        if size > self.max_bytes:
            return "bypassed_too_large"
        with self._lock:
            prev = self._entries.pop(doc.handle_id, None)
            if prev is not None:
                self._total_bytes -= prev[1]
            self._entries[doc.handle_id] = (doc, size)
            self._entries.move_to_end(doc.handle_id)
            self._total_bytes += size
            self._evict_locked()
        return "cached"

    def refresh_size(self, doc: CachedDocument) -> bool:
        """Update cached byte accounting after lazy OCR page additions; returns False if oversized."""
        size = doc.approx_bytes()
        with self._lock:
            if doc.handle_id not in self._entries:
                return size <= self.max_bytes
            _, old_size = self._entries[doc.handle_id]
            if size > self.max_bytes:
                return False
            self._entries[doc.handle_id] = (doc, size)
            self._total_bytes += size - old_size
            self._evict_locked()
            return True

    def delete(self, handle_id: str) -> None:
        with self._lock:
            prev = self._entries.pop(handle_id, None)
            if prev is not None:
                self._total_bytes -= prev[1]

    def invalidate_kb(self, doc_id: str, workspace: str = DEFAULT_WORKSPACE) -> int:
        ws = normalize_workspace(workspace)
        removed = 0
        with self._lock:
            keys = [
                hid
                for hid, (entry, _) in self._entries.items()
                if entry.kb_doc_id == doc_id
                and (entry.kb_workspace or DEFAULT_WORKSPACE) == ws
            ]
            for hid in keys:
                _, sz = self._entries.pop(hid)
                self._total_bytes -= sz
                removed += 1
        return removed

    def _evict_locked(self) -> None:
        while len(self._entries) > self.max_docs or (
            self._total_bytes > self.max_bytes and len(self._entries) > 1
        ):
            _, (_, sz) = self._entries.popitem(last=False)
            self._total_bytes -= sz


def _make_handle_id(*parts: Any) -> str:
    raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return f"doc_{hashlib.sha256(raw).hexdigest()[:16]}"


def _clip(text: str, limit: int) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 1)].rstrip() + "…"


def _find_pages_for_span(
    page_spans: list[PageSpan],
    end_positions: list[int],
    start_char: int,
    end_char: int,
) -> tuple[int | None, int | None]:
    if not page_spans:
        return None, None
    idx_start = bisect.bisect_right(end_positions, start_char)
    if idx_start >= len(page_spans):
        idx_start = len(page_spans) - 1
    target_end = max(start_char, end_char - 1)
    idx_end = bisect.bisect_right(end_positions, target_end)
    if idx_end >= len(page_spans):
        idx_end = len(page_spans) - 1
    return page_spans[idx_start].page_number, page_spans[idx_end].page_number


def extract_outline_sections(
    text: str, page_spans: list[PageSpan] | None = None
) -> list[OutlineSection]:
    """Fence-aware Markdown & Vietnamese statutory outline parser with deterministic IDs & subtree spans."""
    if not text:
        return []

    spans = page_spans or []
    end_positions = [ps.end_char for ps in spans]

    # Collect headings with exact char offsets
    headings: list[tuple[int, int, str]] = []  # (start_char, level, title)
    offset = 0
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in text.splitlines(keepends=True):
        stripped_line = line.rstrip("\r\n")
        m_fence = _RE_FENCE.match(stripped_line)
        if m_fence:
            marker = m_fence.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            offset += len(line)
            continue

        if not in_fence:
            m_md = _RE_MD_HEADER_6.match(stripped_line)
            if m_md:
                level = len(m_md.group(1))
                title = _clip(m_md.group(2), 120)
                headings.append((offset, level, title))
            elif m_phan := _RE_PHAN.match(stripped_line):
                headings.append((offset, 1, _clip(m_phan.group(1), 120)))
            elif m_chuong := _RE_CHUONG.match(stripped_line):
                headings.append((offset, 2, _clip(m_chuong.group(1), 120)))
            elif m_muc := _RE_MUC.match(stripped_line):
                headings.append((offset, 3, _clip(m_muc.group(1), 120)))
            elif m_dieu := _RE_DIEU.match(stripped_line):
                headings.append((offset, 4, _clip(m_dieu.group(1), 120)))
        offset += len(line)

    total_len = len(text)
    raw_entries: list[tuple[str, int, str, str, int, int]] = []
    # Preamble before first heading (or full doc if no headings exist)
    if not headings:
        raw_entries.append(("sec_000", 0, "Preamble", "Preamble", 0, total_len))
    else:
        if headings[0][0] > 0 and text[: headings[0][0]].strip():
            raw_entries.append(
                ("sec_000", 0, "Preamble", "Preamble", 0, headings[0][0])
            )
        stack: list[tuple[int, str]] = []
        for idx, (start, level, title) in enumerate(headings, start=1):
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            breadcrumb = _clip(" > ".join(t for _, t in stack), 180)
            end = total_len
            for later_start, later_level, _ in headings[idx:]:
                if later_level <= level:
                    end = later_start
                    break
            raw_entries.append(
                (f"sec_{idx:03d}", level, title, breadcrumb, start, end)
            )

    sections: list[OutlineSection] = []
    for sec_id, level, title, breadcrumb, start, end in raw_entries:
        char_count = max(0, end - start)
        est_tok = 0 if char_count == 0 else _approx_tokens(text[start:end])
        p_start, p_end = _find_pages_for_span(spans, end_positions, start, end)
        sections.append(
            OutlineSection(
                section_id=sec_id,
                level=level,
                title=title,
                breadcrumb=breadcrumb,
                start_char=start,
                end_char=end,
                char_count=char_count,
                estimated_tokens=est_tok,
                page_start=p_start,
                page_end=p_end,
            )
        )
    return sections


def _parse_page_range(page_range: str, total_pages: int) -> tuple[list[int], str]:
    cleaned = re.sub(r"\s+", "", str(page_range or ""))
    if not cleaned or not _RE_PAGE_RANGE.match(cleaned):
        raise ValueError(
            f"Invalid 'page_range': {page_range!r}. Expected format like '1', '1-3', or '1-2,5'."
        )
    pages: set[int] = set()
    for part in cleaned.split(","):
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo <= 0 or hi <= 0 or lo > hi:
                raise ValueError(
                    f"Invalid range segment '{part}' in page_range={page_range!r}."
                )
            if hi > total_pages:
                raise ValueError(
                    f"Page {hi} out of bounds for document with {total_pages} pages."
                )
            if hi - lo + 1 > MAX_SLICE_PAGE_RANGE:
                raise ValueError(
                    f"Requested page_range exceeds maximum of {MAX_SLICE_PAGE_RANGE} pages per call."
                )
            pages.update(range(lo, hi + 1))
        else:
            p = int(part)
            if p <= 0 or p > total_pages:
                raise ValueError(
                    f"Page {p} out of bounds for document with {total_pages} pages."
                )
            pages.add(p)

    ordered = sorted(pages)
    if len(ordered) > MAX_SLICE_PAGE_RANGE:
        raise ValueError(
            f"Requested page_range selects {len(ordered)} pages (max {MAX_SLICE_PAGE_RANGE} per call)."
        )
    return ordered, cleaned


def _encode_cursor(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_cursor(token: str) -> dict[str, Any]:
    if not isinstance(token, str) or not token.strip():
        raise ValueError("Invalid 'cursor': must be a non-empty string.")
    padded = token.strip() + "=" * (-len(token.strip()) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed 'cursor': {exc}") from exc
    if not isinstance(data, dict) or data.get("v") != 1:
        raise ValueError("Invalid 'cursor' payload version.")
    return data


def _extract_kb_target(
    source: str, explicit_workspace: str | None = None
) -> tuple[str, str] | None:
    """Extract ``(workspace, doc_id)`` from ``kb:`` or ``goldpan://kb/`` sources.

    Raises ``ValueError`` when an explicit ``workspace`` argument conflicts with the URI's
    embedded workspace.
    """
    uri_ws: str | None = None
    doc_id: str | None = None
    if source.startswith("kb:"):
        rest = source[3:]
        if "/" in rest:
            ws_part, doc_part = rest.split("/", 1)
            uri_ws = normalize_workspace(ws_part)
            doc_id = validate_kb_doc_id(doc_part)
        else:
            doc_id = validate_kb_doc_id(rest)
    elif source.startswith("goldpan://"):
        route = parse_goldpan_uri(source)
        if len(route) == 3 and route[0] == "kb":
            uri_ws = route[1]
            doc_id = str(route[2])
        else:
            raise ValueError(
                f"Only canonical 'goldpan://kb/<doc_id>' or 'goldpan://kb/<workspace>/<doc_id>' URIs are accepted as document sources: {source!r}"
            )
    else:
        return None

    if uri_ws is not None and explicit_workspace is not None:
        exp_ws = normalize_workspace(explicit_workspace)
        if exp_ws != uri_ws:
            raise ValueError(
                f"Conflicting workspace: source specifies {uri_ws!r} but workspace argument is {exp_ws!r}."
            )
    eff_ws = uri_ws if uri_ws is not None else normalize_workspace(explicit_workspace)
    return eff_ws, doc_id


def _build_joined_pages(
    pages_text: list[tuple[int, str]],
) -> tuple[str, list[PageSpan]]:
    parts: list[str] = []
    spans: list[PageSpan] = []
    cursor = 0
    for idx, (page_num, page_body) in enumerate(pages_text):
        if idx > 0:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(page_body)
        cursor += len(page_body)
        spans.append(PageSpan(page_number=page_num, start_char=start, end_char=cursor))
    return "".join(parts), spans


def _collect_kb_chunks(
    chroma: Any,
    doc_id: str,
    workspace: str = DEFAULT_WORKSPACE,
) -> tuple[list[tuple[int, str, dict[str, Any]]], list[FirewallReport], bool]:
    chunks: list[tuple[int, str, dict[str, Any]]] = []
    fw_reports: list[FirewallReport] = []
    has_fw_meta = False

    if is_real_chroma_manager(chroma) or hasattr(chroma, "get_document_chunks"):
        raw_chunks = call_chroma_ws(
            chroma, "get_document_chunks", doc_id, workspace=workspace
        )
        for c_idx, body, meta in raw_chunks:
            m = dict(meta or {})
            chunks.append((int(c_idx), str(body or ""), m))
            rep, present = _firewall_report_from_metadata(m)
            if present and rep is not None:
                has_fw_meta = True
                fw_reports.append(rep)
        chunks.sort(key=lambda item: item[0])
        return chunks, fw_reports, has_fw_meta

    if workspace != DEFAULT_WORKSPACE:
        raise TypeError(
            f"{type(chroma).__name__} does not implement get_document_chunks for workspace={workspace!r}."
        )
    for col in (
        chroma.local_collection,
        chroma.gemini_collection,
        chroma.legacy_collection,
    ):
        if col is None:
            continue
        try:
            res = col.get(where={"document_id": doc_id}, include=["documents", "metadatas"])
        except Exception:
            continue
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or [{}] * len(docs)
        for cid, body, meta in zip(ids, docs, metas, strict=False):
            m = meta or {}
            raw_idx = m.get("chunk_index")
            if isinstance(raw_idx, int):
                c_idx = raw_idx
            else:
                m_idx = re.search(r"_chunk_(\d+)$", str(cid))
                c_idx = int(m_idx.group(1)) if m_idx else len(chunks)
            chunks.append((c_idx, str(body or ""), m))
            rep, present = _firewall_report_from_metadata(m)
            if present and rep is not None:
                has_fw_meta = True
                fw_reports.append(rep)
    chunks.sort(key=lambda item: item[0])
    return chunks, fw_reports, has_fw_meta


def _load_kb_document(
    doc_id: str,
    *,
    workspace: str = DEFAULT_WORKSPACE,
    kb_dir: str,
    get_chroma: Callable[[], Any],
    firewall_mode: str,
) -> CachedDocument:
    ws = normalize_workspace(workspace)
    ws_kb_dir = str(resolve_workspace_kb_dir(kb_dir, ws))
    chroma = get_chroma()
    matched_doc: dict[str, Any] | None = None
    for d in call_chroma_ws(chroma, "get_all_documents", workspace=ws):
        if d.get("id") == doc_id:
            matched_doc = d
            break
    if matched_doc is None:
        raise FileNotFoundError(
            f"Knowledge Base document not found: {doc_id} (workspace={ws})"
        )

    chunks, fw_reports, has_fw_meta = _collect_kb_chunks(chroma, doc_id, workspace=ws)
    residual_unknowns: list[str] = []
    physical_path = matched_doc.get("physical_file")
    phys_mtime_ns: int | None = None
    text = ""
    if physical_path and is_path_within_dir(physical_path, ws_kb_dir) and os.path.exists(physical_path):
        st = os.stat(physical_path)
        phys_mtime_ns = st.st_mtime_ns
        text = _read_text_with_fallback(physical_path).replace("\r\n", "\n")
    else:
        if physical_path:
            residual_unknowns.append(
                "Physical KB file missing or outside active workspace kb_dir; reconstructed from indexed chunks."
            )
        else:
            residual_unknowns.append(
                "Physical KB file not recorded; reconstructed from indexed chunks."
            )
        text = "\n\n".join(c_text for _, c_text, _ in chunks if c_text)

    if not has_fw_meta:
        residual_unknowns.append(
            "Legacy KB document lacks stored firewall metadata; provenance reflects live firewall pass."
        )
    stored_rep = _aggregate_firewall_reports(fw_reports, default_mode=firewall_mode) if has_fw_meta else None
    clean_text, fw_rep = AgentContextFirewall(mode=firewall_mode).process_text(
        text, prior_report=stored_rep
    )
    sections = extract_outline_sections(clean_text)
    handle_id = _make_handle_id("kb", ws, doc_id, phys_mtime_ns, len(chunks), firewall_mode)
    kb_source = f"kb:{doc_id}" if ws == DEFAULT_WORKSPACE else f"kb:{ws}/{doc_id}"
    return CachedDocument(
        handle_id=handle_id,
        source=kb_source,
        source_kind="kb",
        source_type="kb",
        title=str(matched_doc.get("title") or doc_id),
        text=clean_text,
        firewall_mode=firewall_mode,
        firewall_report=fw_rep,
        legal_metadata=extract_legal_metadata(clean_text),
        sections=sections,
        kb_doc_id=doc_id,
        kb_workspace=ws,
        kb_chunk_count=len(chunks),
        kb_physical_mtime_ns=phys_mtime_ns,
        created_at=time.monotonic(),
        completeness="partial" if residual_unknowns else "complete",
        residual_unknowns=residual_unknowns,
    )


def load_document(
    source: str,
    *,
    firewall_mode: str = "sanitize",
    workspace: str | None = None,
    use_playwright_fallback: bool = True,
    enable_ocr: bool = True,
    cache: DocumentHandleCache,
    roots_guard: WorkspaceRootsGuard,
    kb_dir: str,
    get_chroma: Callable[[], Any],
    get_ocr_engine: Callable[[str], Any],
    api_key: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[CachedDocument, bool, list[str]]:
    """Load (or retrieve from cache) a document handle. Returns ``(doc, cache_hit, advisory_warnings)``."""
    mode = _validate_firewall_mode(firewall_mode)
    src = str(source or "").strip()
    if not src or "\x00" in src:
        raise ValueError("Invalid 'source' parameter.")

    advisory_warnings: list[str] = []

    # 1. KB source (`kb:<doc_id>`, `kb:<ws>/<doc_id>`, or `goldpan://kb/...`)
    kb_target = _extract_kb_target(src, explicit_workspace=workspace)
    if kb_target is not None:
        kb_ws, kb_doc_id = kb_target
        doc = _load_kb_document(
            kb_doc_id,
            workspace=kb_ws,
            kb_dir=kb_dir,
            get_chroma=get_chroma,
            firewall_mode=mode,
        )
        cached = cache.get(doc.handle_id)
        if cached is not None:
            return cached, True, advisory_warnings
        doc.cache_status = cache.put(doc)
        return doc, False, advisory_warnings

    # 2. HTTP(S) URL source
    if _is_url(src):
        handle_id = _make_handle_id("url", src, mode, bool(use_playwright_fallback))
        cached = cache.get(handle_id)
        if cached is not None:
            if (time.monotonic() - cached.created_at) <= DEFAULT_URL_TTL_SECONDS:
                return cached, True, advisory_warnings
            cache.delete(handle_id)

        pipeline = _build_pipeline(
            src,
            api_key=None,
            use_playwright_fallback=use_playwright_fallback,
            firewall_mode=mode,
            enable_ocr=enable_ocr,
            progress_callback=progress_callback,
        )
        result = pipeline.process(src)
        fw_rep = result.firewall or FirewallReport(mode=mode)
        clean_text = result.text.replace("\r\n", "\n")
        residual_unknowns = [
            "SemanticRouterFilter ran in deterministic local_heuristic mode for outline/slice indexing."
        ]
        doc = CachedDocument(
            handle_id=handle_id,
            source=src,
            source_kind="url",
            source_type="url",
            title=str(result.doc_info.title or src),
            text=clean_text,
            firewall_mode=mode,
            firewall_report=fw_rep,
            legal_metadata=extract_legal_metadata(clean_text),
            sections=extract_outline_sections(clean_text),
            use_playwright_fallback=bool(use_playwright_fallback),
            created_at=time.monotonic(),
            completeness="partial",
            residual_unknowns=residual_unknowns,
        )
        doc.cache_status = cache.put(doc)
        return doc, False, advisory_warnings

    # 3. Local filesystem path
    resolved_path, advisory_warnings = roots_guard.validate_path(src)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Source file not found: {resolved_path}")
    if not resolved_path.is_file():
        raise ValueError(f"Source path is not a file: {resolved_path}")

    st = os.stat(resolved_path)
    resolved_str = str(resolved_path)
    norm_key = os.path.normcase(resolved_str)
    ext = resolved_path.suffix.lower()
    handle_id = _make_handle_id(
        "local", norm_key, st.st_mtime_ns, st.st_size, mode, bool(enable_ocr)
    )
    cached = cache.get(handle_id)
    if cached is not None:
        return cached, True, advisory_warnings

    residual_unknowns: list[str] = []
    completeness = "complete"
    page_spans: list[PageSpan] = []
    total_pages: int | None = None
    scanned_flag = False
    ocr_pages: dict[int, str] = {}
    ocr_page_reports: dict[int, FirewallReport] = {}
    ocr_backend: str | None = None
    title = resolved_path.name

    # Fast path: local .md / .txt bypasses LiteParseExtractor & SemanticRouterFilter
    if ext in (".md", ".markdown", ".txt"):
        source_type = "markdown" if ext in (".md", ".markdown") else "text"
        raw_text = _read_text_with_fallback(resolved_str).replace("\r\n", "\n")
        norm_text, _ = normalize_vietnamese_text(raw_text)
        clean_text, fw_rep = AgentContextFirewall(mode=mode).process_text(norm_text)
    elif ext == ".pdf":
        source_type = "pdf"
        firewall = AgentContextFirewall(mode=mode)
        raw_pages, stealth_rep, pdf_total = firewall.inspect_pdf_stealth_pages(
            resolved_str
        )
        from ..ocr.pdf_scanner import is_scanned_pdf

        scanned_flag, _, scanned_total = is_scanned_pdf(resolved_str)
        total_pages = max(pdf_total, scanned_total, len(raw_pages))

        if scanned_flag and not enable_ocr:
            completeness = "partial"
            residual_unknowns.append(
                f"Scanned PDF ({total_pages} pages) loaded without OCR because enable_ocr=False; only sparse embedded text retained."
            )
            page_pairs: list[tuple[int, str]] = []
            page_reports: list[FirewallReport] = [stealth_rep]
            for i, p_txt in enumerate(raw_pages, start=1):
                norm_p, _ = normalize_vietnamese_text(p_txt)
                clean_p, p_rep = firewall.process_text(norm_p)
                page_reports.append(p_rep)
                page_pairs.append((i, clean_p))
            clean_text, page_spans = _build_joined_pages(page_pairs)
            fw_rep = _aggregate_firewall_reports(page_reports, default_mode=mode)
        elif scanned_flag and enable_ocr:
            ocr_engine = get_ocr_engine(mode)
            ocr_res = ocr_engine.extract_from_pdf(
                resolved_str,
                max_pages=MAX_OCR_PREVIEW_PAGES,
                progress_callback=progress_callback,
            )
            ocr_backend = ocr_res.backend
            page_reports = [stealth_rep]
            if ocr_res.firewall_report is not None:
                page_reports.append(ocr_res.firewall_report)
            page_pairs = []
            for p_res in ocr_res.pages:
                p_num = p_res.page_index + 1
                ocr_pages[p_num] = p_res.text
                ocr_page_reports[p_num] = p_res.firewall_report
                page_reports.append(p_res.firewall_report)
                page_pairs.append(
                    (p_num, f"## Trang {p_num} *(Scan OCR)*\n\n{p_res.text}" if p_res.text else "")
                )
            page_pairs.sort(key=lambda item: item[0])
            clean_text, page_spans = _build_joined_pages(page_pairs)
            fw_rep = _aggregate_firewall_reports(page_reports, default_mode=mode)
            if total_pages > MAX_OCR_PREVIEW_PAGES:
                completeness = "partial"
                residual_unknowns.append(
                    f"Initial scanned PDF outline OCR capped at {MAX_OCR_PREVIEW_PAGES}/{total_pages} pages. "
                    "Use goldpan_read_slice(page_range=...) for lazy OCR on later pages (<= 25 pages/call)."
                )
            if ocr_backend == "builtin_glyph" or any(
                p.backend == "builtin_glyph" for p in ocr_res.pages
            ):
                completeness = "partial"
                residual_unknowns.append(
                    "Offline OCR used builtin_glyph layout-only fallback; install rapidocr_onnxruntime or pytesseract for full text recognition."
                )
        else:
            page_pairs = []
            page_reports = [stealth_rep]
            for i, p_txt in enumerate(raw_pages, start=1):
                norm_p, _ = normalize_vietnamese_text(p_txt)
                clean_p, p_rep = firewall.process_text(norm_p)
                page_reports.append(p_rep)
                page_pairs.append((i, clean_p))
            clean_text, page_spans = _build_joined_pages(page_pairs)
            fw_rep = _aggregate_firewall_reports(page_reports, default_mode=mode)
    else:
        ext_map = {
            ".docx": "docx",
            ".html": "html",
            ".htm": "html",
            ".csv": "csv",
            ".json": "json",
            ".xml": "xml",
            ".png": "image",
            ".jpg": "image",
            ".jpeg": "image",
            ".webp": "image",
        }
        source_type = ext_map.get(ext, "other")
        pipeline = _build_pipeline(
            resolved_str,
            api_key=None,
            use_playwright_fallback=use_playwright_fallback,
            firewall_mode=mode,
            enable_ocr=enable_ocr,
            progress_callback=progress_callback,
        )
        result = pipeline.process(resolved_str)
        clean_text = result.text.replace("\r\n", "\n")
        fw_rep = result.firewall or FirewallReport(mode=mode)
        title = str(result.doc_info.title or resolved_path.name)
        if result.stats.get("router_mode") == "local_heuristic":
            completeness = "partial"
            residual_unknowns.append(
                "SemanticRouterFilter ran in deterministic local_heuristic mode for outline/slice indexing."
            )

    sections = extract_outline_sections(clean_text, page_spans=page_spans)
    doc = CachedDocument(
        handle_id=handle_id,
        source=resolved_str,
        source_kind="local",
        source_type=source_type,
        title=title,
        text=clean_text,
        firewall_mode=mode,
        firewall_report=fw_rep,
        legal_metadata=extract_legal_metadata(clean_text),
        sections=sections,
        page_spans=page_spans,
        total_pages=total_pages,
        resolved_path=resolved_str,
        is_scanned_pdf=scanned_flag,
        enable_ocr=bool(enable_ocr),
        ocr_pages=ocr_pages,
        ocr_page_reports=ocr_page_reports,
        ocr_backend=ocr_backend,
        stat_mtime_ns=st.st_mtime_ns,
        stat_size=st.st_size,
        created_at=time.monotonic(),
        completeness=completeness,
        residual_unknowns=residual_unknowns,
    )
    doc.cache_status = cache.put(doc)
    return doc, False, advisory_warnings


def _resolve_handle(
    handle_id: str,
    *,
    firewall_mode: str,
    cache: DocumentHandleCache,
    roots_guard: WorkspaceRootsGuard,
) -> tuple[CachedDocument, list[str]]:
    doc = cache.get(handle_id)
    if doc is None:
        raise ValueError(
            f"Unknown or evicted handle_id: {handle_id!r}. Re-run goldpan_inspect_outline or pass source."
        )
    if firewall_mode == "audit" and doc.firewall_mode == "sanitize":
        raise ValueError(
            "Cached handle was sanitized under firewall_mode='sanitize'; pass source or re-run goldpan_inspect_outline with firewall_mode='audit'."
        )
    advisory_warnings: list[str] = []
    if doc.source_kind == "local" and doc.resolved_path:
        _, advisory_warnings = roots_guard.validate_path(doc.resolved_path)
        if not os.path.exists(doc.resolved_path):
            cache.delete(handle_id)
            raise FileNotFoundError(f"Document deleted from disk: {doc.resolved_path}")
        st = os.stat(doc.resolved_path)
        if st.st_mtime_ns != doc.stat_mtime_ns or st.st_size != doc.stat_size:
            cache.delete(handle_id)
            raise ValueError(
                "Document changed on disk; handle invalidated — re-run goldpan_inspect_outline or pass source."
            )
    elif doc.source_kind == "url" and (time.monotonic() - doc.created_at) > DEFAULT_URL_TTL_SECONDS:
        cache.delete(handle_id)
        raise ValueError(
                "URL handle expired (TTL 300s); re-run goldpan_inspect_outline or pass source."
            )
    return doc, advisory_warnings


def handle_inspect_outline(
    arguments: dict[str, Any],
    *,
    cache: DocumentHandleCache,
    roots_guard: WorkspaceRootsGuard,
    kb_dir: str,
    get_chroma: Callable[[], Any],
    get_ocr_engine: Callable[[str], Any],
    api_key: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute ``goldpan_inspect_outline`` returning ``(payload, top_level_meta)``."""
    source = str(arguments.get("source", "")).strip()
    if not source:
        raise ValueError("'source' is required.")
    firewall_mode = _validate_firewall_mode(arguments.get("firewall_mode", "sanitize"))
    use_pw = bool(arguments.get("use_playwright_fallback", True))
    enable_ocr = bool(arguments.get("enable_ocr", True))
    max_sections = max(1, min(200, int(arguments.get("max_sections", 40))))
    max_depth = max(1, min(6, int(arguments.get("max_depth", 4))))
    raw_ws = arguments.get("workspace")
    workspace = normalize_workspace(raw_ws) if raw_ws is not None else None

    doc, cache_hit, advisory_warnings = load_document(
        source,
        firewall_mode=firewall_mode,
        workspace=workspace,
        use_playwright_fallback=use_pw,
        enable_ocr=enable_ocr,
        cache=cache,
        roots_guard=roots_guard,
        kb_dir=kb_dir,
        get_chroma=get_chroma,
        get_ocr_engine=get_ocr_engine,
        api_key=api_key,
        progress_callback=progress_callback,
    )

    filtered = [s for s in doc.sections if s.level == 0 or s.level <= max_depth]
    returned = filtered[:max_sections]
    sections_truncated = len(filtered) > max_sections

    residual_unknowns = list(doc.residual_unknowns)
    residual_unknowns.extend(advisory_warnings)
    if sections_truncated:
        residual_unknowns.append(
            f"Outline truncated to {len(returned)}/{len(filtered)} sections (max_sections={max_sections}, max_depth={max_depth})."
        )
    completeness = (
        "partial"
        if (doc.completeness == "partial" or sections_truncated or advisory_warnings)
        else "complete"
    )
    meta_obj = build_provenance_meta(doc.firewall_report, source=doc.source)
    total_chars = len(doc.text)
    payload = {
        "handle_id": doc.handle_id,
        "source": doc.source,
        "source_type": doc.source_type,
        "title": doc.title,
        "total_chars": total_chars,
        "estimated_tokens": 0 if total_chars == 0 else _approx_tokens(doc.text),
        "total_pages": doc.total_pages,
        "total_sections": len(doc.sections),
        "returned_sections": len(returned),
        "sections_truncated": sections_truncated,
        "cache_hit": cache_hit,
        "legal_metadata": dict(doc.legal_metadata),
        "sections": [s.to_dict() for s in returned],
        "firewall": doc.firewall_report.model_dump(),
        "coverage": {
            "completeness": completeness,
            "cache_status": "hit" if cache_hit else doc.cache_status,
            "total_sections": len(doc.sections),
            "returned_sections": len(returned),
            "max_depth": max_depth,
            "total_pages": doc.total_pages,
        },
        "residual_unknowns": residual_unknowns,
        "_meta": meta_obj,
    }
    return payload, meta_obj


def handle_read_slice(
    arguments: dict[str, Any],
    *,
    cache: DocumentHandleCache,
    roots_guard: WorkspaceRootsGuard,
    kb_dir: str,
    get_chroma: Callable[[], Any],
    get_ocr_engine: Callable[[str], Any],
    api_key: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute ``goldpan_read_slice`` returning ``(payload, top_level_meta)``."""
    raw_handle = arguments.get("handle_id")
    raw_source = arguments.get("source")
    handle_id = str(raw_handle).strip() if raw_handle is not None else ""
    source = str(raw_source).strip() if raw_source is not None else ""
    if not handle_id and not source:
        raise ValueError("Provide at least one of 'handle_id' or 'source'.")

    firewall_mode = _validate_firewall_mode(arguments.get("firewall_mode", "sanitize"))
    spotlight = bool(arguments.get("spotlight", True))
    max_chars = int(arguments.get("max_chars", 4000))
    if max_chars < 200 or max_chars > 24000:
        raise ValueError("'max_chars' must be between 200 and 24000.")
    offset_arg = int(arguments.get("offset", 0))
    if offset_arg < 0:
        raise ValueError("'offset' must be >= 0.")

    cursor_raw = arguments.get("cursor")
    section_id_arg = arguments.get("section_id")
    page_range_arg = arguments.get("page_range")
    use_pw = bool(arguments.get("use_playwright_fallback", True))
    enable_ocr = bool(arguments.get("enable_ocr", True))
    raw_ws = arguments.get("workspace")
    workspace = normalize_workspace(raw_ws) if raw_ws is not None else None

    doc: CachedDocument | None = None
    cache_hit = False
    advisory_warnings: list[str] = []

    if handle_id:
        try:
            doc, advisory_warnings = _resolve_handle(
                handle_id,
                firewall_mode=firewall_mode,
                cache=cache,
                roots_guard=roots_guard,
            )
            if (
                workspace is not None
                and doc.source_kind == "kb"
                and (doc.kb_workspace or DEFAULT_WORKSPACE) != workspace
            ):
                raise ValueError(
                    f"Handle {handle_id!r} belongs to workspace {(doc.kb_workspace or DEFAULT_WORKSPACE)!r}, "
                    f"not {workspace!r}."
                )
            cache_hit = True
        except (ValueError, FileNotFoundError):
            if not source:
                raise
            doc = None

    if doc is None:
        doc, cache_hit, advisory_warnings = load_document(
            source,
            firewall_mode=firewall_mode,
            workspace=workspace,
            use_playwright_fallback=use_pw,
            enable_ocr=enable_ocr,
            cache=cache,
            roots_guard=roots_guard,
            kb_dir=kb_dir,
            get_chroma=get_chroma,
            get_ocr_engine=get_ocr_engine,
            api_key=api_key,
            progress_callback=progress_callback,
        )

    residual_unknowns = list(doc.residual_unknowns)
    residual_unknowns.extend(advisory_warnings)

    # Determine selector mode & window
    cursor_data: dict[str, Any] | None = None
    if cursor_raw is not None and str(cursor_raw).strip():
        cursor_data = _decode_cursor(str(cursor_raw))
        if cursor_data.get("h") != doc.handle_id:
            raise ValueError(
                "Cursor does not match the target document handle_id."
            )
        mode_sel = str(cursor_data.get("mode", "offset"))
        sel_val = cursor_data.get("sel")
        c_off = int(cursor_data.get("off", 0))
        c_end = int(cursor_data.get("end", len(doc.text)))
        if mode_sel not in ("offset", "section", "page") or c_off < 0 or c_end < c_off:
            raise ValueError("Invalid cursor window bounds.")
    else:
        if section_id_arg and page_range_arg:
            raise ValueError(
                "'section_id' and 'page_range' are mutually exclusive selectors."
            )
        if section_id_arg:
            mode_sel = "section"
            sel_val = str(section_id_arg).strip()
        elif page_range_arg:
            mode_sel = "page"
            sel_val = str(page_range_arg).strip()
        else:
            mode_sel = "offset"
            sel_val = offset_arg
        c_off = offset_arg
        c_end = len(doc.text)

    breadcrumb = ""
    page_start: int | None = None
    page_end: int | None = None
    window_text = doc.text
    win_start = 0
    win_end = len(doc.text)
    selector_label = ""
    extra_fw_reports: list[FirewallReport] = [doc.firewall_report]

    if mode_sel == "section":
        target_sec = next(
            (s for s in doc.sections if s.section_id == str(sel_val)), None
        )
        if target_sec is None:
            raise ValueError(
                f"Unknown section_id {sel_val!r} for document {doc.handle_id}."
            )
        win_start = c_off if cursor_data is not None else target_sec.start_char
        win_end = c_end if cursor_data is not None else target_sec.end_char
        win_end = min(win_end, len(doc.text))
        win_start = min(win_start, win_end)
        breadcrumb = target_sec.breadcrumb
        page_start = target_sec.page_start
        page_end = target_sec.page_end
        selector_label = f"section:{target_sec.section_id}"
    elif mode_sel == "page":
        if doc.source_type != "pdf" or not doc.total_pages:
            raise ValueError(
                f"'page_range' is only supported for PDF documents (source_type={doc.source_type!r})."
            )
        req_pages, norm_range = _parse_page_range(str(sel_val), doc.total_pages)
        page_start = req_pages[0]
        page_end = req_pages[-1]
        selector_label = f"page:{norm_range}"
        breadcrumb = f"{doc.title} > Pages {norm_range}"

        if doc.is_scanned_pdf and doc.enable_ocr and doc.resolved_path:
            from ..ocr.pdf_scanner import render_pdf_page_to_image

            ocr_engine = get_ocr_engine(firewall_mode)
            check_cancelled = getattr(progress_callback, "check_cancelled", None)
            range_parts: list[str] = []
            lazy_done = 0
            # Global Lock DAG: CachedDocument._lock -> _ocr_lock / DocumentHandleCache._lock
            with doc._lock:
                lazy_total = sum(1 for p in req_pages if p not in doc.ocr_pages)
                for p_num in req_pages:
                    if p_num not in doc.ocr_pages:
                        if callable(check_cancelled):
                            check_cancelled()
                        img = render_pdf_page_to_image(
                            doc.resolved_path, page_index=p_num - 1
                        )
                        p_res = ocr_engine.extract_from_image(img, page_index=p_num - 1)
                        doc.ocr_pages[p_num] = p_res.text
                        doc.ocr_page_reports[p_num] = p_res.firewall_report
                        lazy_done += 1
                        if progress_callback is not None and lazy_total > 0:
                            progress_callback(
                                float(lazy_done),
                                float(lazy_total),
                                f"Lazy OCR page {p_num} ({lazy_done}/{lazy_total})",
                            )
                        if not cache.refresh_size(doc):
                            doc.ocr_pages.pop(p_num, None)
                            doc.ocr_page_reports.pop(p_num, None)
                            range_parts.append(
                                f"## Trang {p_num} *(Scan OCR)*\n\n{p_res.text}"
                                if p_res.text
                                else ""
                            )
                            extra_fw_reports.append(p_res.firewall_report)
                            continue
                    rep = doc.ocr_page_reports.get(p_num)
                    if rep is not None:
                        extra_fw_reports.append(rep)
                    txt_p = doc.ocr_pages[p_num]
                    range_parts.append(
                        f"## Trang {p_num} *(Scan OCR)*\n\n{txt_p}" if txt_p else ""
                    )
            window_text = "\n\n".join(range_parts)
        else:
            span_by_page = {ps.page_number: ps for ps in doc.page_spans}
            parts = []
            for p_num in req_pages:
                sp = span_by_page.get(p_num)
                if sp is not None:
                    parts.append(doc.text[sp.start_char : sp.end_char])
            window_text = "\n\n".join(parts)

        win_start = c_off if cursor_data is not None else 0
        win_end = min(c_end, len(window_text)) if cursor_data is not None else len(window_text)
        win_start = min(win_start, win_end)
        # Store normalized page selector for next cursor
        sel_val = norm_range
    else:
        win_start = min(c_off, len(doc.text))
        win_end = len(doc.text)
        selector_label = f"offset:{win_start}"
        if doc.page_spans:
            ends = [ps.end_char for ps in doc.page_spans]
            page_start, page_end = _find_pages_for_span(
                doc.page_spans, ends, win_start, min(win_end, win_start + max_chars)
            )

    slice_end = min(win_end, win_start + max_chars)
    raw_slice = window_text[win_start:slice_end]
    has_more = slice_end < win_end
    next_cursor: str | None = None
    if has_more:
        next_cursor = _encode_cursor(
            {
                "v": 1,
                "h": doc.handle_id,
                "mode": mode_sel,
                "sel": sel_val,
                "off": slice_end,
                "end": win_end,
            }
        )

    prior_rep = _aggregate_firewall_reports(extra_fw_reports, default_mode=firewall_mode)
    clean_slice, fw_rep = AgentContextFirewall(mode=firewall_mode).process_text(
        raw_slice, prior_report=prior_rep
    )

    output_text = clean_slice
    if spotlight:
        output_text = spotlight_untrusted_content(
            output_text, source=doc.source, report=fw_rep
        )

    if has_more:
        residual_unknowns.append(
            f"Slice truncated at {slice_end}/{win_end} chars within selected window; pass next_cursor to continue reading."
        )
    completeness = (
        "partial"
        if (has_more or doc.completeness == "partial" or advisory_warnings)
        else "complete"
    )

    meta_obj = build_provenance_meta(fw_rep, source=doc.source)
    total_chars = len(window_text) if mode_sel == "page" else len(doc.text)
    returned_chars = len(output_text)
    payload = {
        "handle_id": doc.handle_id,
        "source": doc.source,
        "selector": selector_label,
        "breadcrumb": breadcrumb,
        "start_char": win_start,
        "end_char": slice_end,
        "total_chars": total_chars,
        "returned_chars": returned_chars,
        "estimated_tokens": 0 if returned_chars == 0 else _approx_tokens(output_text),
        "page_start": page_start,
        "page_end": page_end,
        "has_more": has_more,
        "next_cursor": next_cursor,
        "spotlighted": spotlight,
        "cache_hit": cache_hit,
        "text": output_text,
        "firewall": fw_rep.model_dump(),
        "coverage": {
            "completeness": completeness,
            "cache_status": "hit" if cache_hit else doc.cache_status,
            "selector": selector_label,
            "has_more": has_more,
        },
        "residual_unknowns": residual_unknowns,
        "_meta": meta_obj,
    }
    return payload, meta_obj
