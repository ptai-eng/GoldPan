"""GoldPan AI MCP Server (stdio JSON-RPC 2.0) following rea-tool-design contracts & v3.0 Context Firewall."""

import json
import logging
import os
import re
import sys
import tempfile
import uuid
from typing import Any

from . import __version__
from .core.exceptions import PromptInjectionBlockedError
from .core.pipeline import GoldPanPipeline
from .core.schemas import FirewallReport
from .extractors.liteparse_wrapper import LiteParseExtractor
from .extractors.markitdown_wrapper import MarkItDownExtractor
from .extractors.web_extractor import HybridWebExtractor
from .filters.heuristic_filter import HeuristicFilter
from .filters.semantic_router import SemanticRouterFilter
from .firewall.context_firewall import (
    AgentContextFirewall,
    build_provenance_meta,
    spotlight_untrusted_content,
)
from .formatters.markdown_formatter import AIFriendlyMarkdownFormatter
from .kb.chroma_manager import ChromaManager, compute_document_id
from .kb.onnx_embedder import collect_doctor_diagnostics

PROTOCOL_VERSION = "2024-11-05"
VALID_FIREWALL_MODES = ("sanitize", "audit", "strict")
logger = logging.getLogger(__name__)


def _validate_firewall_mode(mode: str) -> str:
    normalized = str(mode or "sanitize").strip().lower()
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
) -> GoldPanPipeline:
    if _is_url(source):
        extractor = HybridWebExtractor(
            use_playwright_fallback=use_playwright_fallback,
            firewall_mode=firewall_mode,
        )
    else:
        ext = os.path.splitext(source)[1].lower()
        if ext in [".txt", ".csv", ".json", ".md", ".xml"]:
            extractor = LiteParseExtractor()
        else:
            extractor = MarkItDownExtractor(
                api_key=api_key,
                firewall_mode=firewall_mode,
                enable_ocr=enable_ocr,
            )

    pipeline = GoldPanPipeline(extractor=extractor)
    pipeline.add_filter(HeuristicFilter())
    pipeline.add_filter(SemanticRouterFilter(api_key=api_key))
    pipeline.set_formatter(AIFriendlyMarkdownFormatter(firewall_mode=firewall_mode))
    return pipeline


class GoldPanMCPServer:
    """
    Model Context Protocol (MCP) server for GoldPan AI v3.0.
    Enforces rea-tool-design principles + Agent Context Firewall:
    1. Explicit `coverage` & `residual_unknowns`
    2. Untrusted content provenance (`_meta.provenance.untrusted_content = true` + `_meta.provenance.firewall`)
    3. Response budget & progressive detail (`detail: "summary" | "complete"`)
    4. Optional XML Data Spotlighting (`<untrusted_document_content>`)
    """

    def __init__(
        self,
        persist_directory: str | None = None,
        kb_dir: str | None = None,
        api_key: str | None = None,
    ) -> None:
        repo_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        self.kb_dir = kb_dir or os.path.join(repo_root, "KB")
        os.makedirs(self.kb_dir, exist_ok=True)
        self.chroma = ChromaManager(persist_directory=persist_directory)
        self.api_key = (
            os.getenv("GEMINI_API_KEY") if api_key is None else (api_key or None)
        )
        if self.api_key:
            self.chroma.set_api_key(self.api_key)
        self._ocr_engines: dict[str, Any] = {}

    def _get_ocr_engine(self, firewall_mode: str = "sanitize") -> Any:
        mode = _validate_firewall_mode(firewall_mode)
        if mode not in self._ocr_engines:
            from .ocr.engine import VietnameseOfflineOCR

            self._ocr_engines[mode] = VietnameseOfflineOCR(firewall_mode=mode)
        return self._ocr_engines[mode]

    def get_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "goldpan_extract",
                "description": (
                    "Extract clean, AI-ready Markdown from any URL (Web, GitHub blob, YouTube) or local file "
                    "(PDF, DOCX, CSV, JSON, XML, Image, Audio) protected by the Agent Context Firewall. "
                    "Defaults to detail='summary' with a bounded character budget; pass detail='complete' for full output."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "HTTP/HTTPS URL or local file path to extract.",
                        },
                        "detail": {
                            "type": "string",
                            "enum": ["summary", "complete"],
                            "default": "summary",
                            "description": "Response detail level: 'summary' caps output at max_chars; 'complete' returns full text.",
                        },
                        "max_chars": {
                            "type": "integer",
                            "default": 4000,
                            "minimum": 200,
                            "maximum": 200000,
                            "description": "Maximum characters returned when detail='summary'.",
                        },
                        "ingest_to_kb": {
                            "type": "boolean",
                            "default": False,
                            "description": "If true, automatically chunks and ingests the extracted Markdown into ChromaDB and KB/.",
                        },
                        "use_playwright_fallback": {
                            "type": "boolean",
                            "default": True,
                            "description": "Allow headless Playwright fallback for JS-heavy web pages.",
                        },
                        "firewall_mode": {
                            "type": "string",
                            "enum": ["sanitize", "audit", "strict"],
                            "default": "sanitize",
                            "description": "Agent Context Firewall mode: 'sanitize' (default), 'audit', or 'strict'.",
                        },
                        "enable_ocr": {
                            "type": "boolean",
                            "default": True,
                            "description": "Enable offline Vietnamese & multilingual OCR for scanned PDFs and images.",
                        },
                        "spotlight": {
                            "type": "boolean",
                            "default": False,
                            "description": "If true, wraps returned markdown in <untrusted_document_content> XML spotlight tags.",
                        },
                    },
                    "required": ["source"],
                },
            },
            {
                "name": "goldpan_kb_ingest",
                "description": (
                    "Ingest Markdown content into the local GoldPan v3 Knowledge Base (Multilingual E5 ONNX + "
                    "SQLite FTS5 + Hierarchical Breadcrumb Chunker + physical KB/*.md mirror)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "markdown": {
                            "type": "string",
                            "description": "Clean Markdown content to chunk and index.",
                        },
                        "title": {
                            "type": "string",
                            "description": "Human-readable document title.",
                        },
                        "source": {
                            "type": "string",
                            "description": "Origin URL or file path for citation tracking.",
                        },
                        "prefer_local": {
                            "type": "boolean",
                            "default": True,
                            "description": "Use 100% offline Local ONNX embeddings (intfloat/multilingual-e5-small, 384d).",
                        },
                        "firewall_mode": {
                            "type": "string",
                            "enum": ["sanitize", "audit", "strict"],
                            "default": "sanitize",
                            "description": "Agent Context Firewall mode applied before saving to KB/*.md and indexing.",
                        },
                    },
                    "required": ["markdown", "title"],
                },
            },
            {
                "name": "goldpan_kb_search",
                "description": (
                    "Run Hybrid RRF search (Multilingual E5 384d + SQLite FTS5 BM25 + Gemini 768d) across the "
                    "GoldPan Knowledge Base and return ranked passages with citations, coverage, and firewall provenance."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language search query (supports accented/unaccented Vietnamese & English).",
                        },
                        "n_results": {
                            "type": "integer",
                            "default": 4,
                            "minimum": 1,
                            "maximum": 20,
                            "description": "Maximum number of relevant chunks to retrieve.",
                        },
                        "detail": {
                            "type": "string",
                            "enum": ["summary", "complete"],
                            "default": "summary",
                            "description": "In 'summary' mode each chunk preview is capped at 800 chars; 'complete' returns full chunks.",
                        },
                        "spotlight": {
                            "type": "boolean",
                            "default": False,
                            "description": "If true, wraps each retrieved passage in <untrusted_document_content> tags.",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "goldpan_kb_list",
                "description": "List all indexed documents in the GoldPan Knowledge Base with their IDs, titles, sources, and embedding modes.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "goldpan_kb_delete",
                "description": "Delete a document by document_id from ChromaDB collections and remove its physical KB/*.md file.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "document_id": {
                            "type": "string",
                            "description": "UUID of the document to delete.",
                        },
                    },
                    "required": ["document_id"],
                },
            },
            {
                "name": "goldpan_kb_audit",
                "description": "Scan all chunks currently in the Knowledge Base for prompt injection signatures using AgentContextFirewall(mode='audit').",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "goldpan_doctor",
                "description": "Inspect hardware execution providers (Tier 1 CPU INT8, Tier 2 DirectML/CoreML/OpenVINO, Tier 3 CUDA), warmup latency, SQLite FTS5 status, and v2->v3 migration health.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "goldpan_ocr",
                "description": (
                    "Run 100% offline Vietnamese & Multilingual OCR on a scanned PDF or image file (.png, .jpg, .webp). "
                    "Performs image contrast enhancement, binarization, and Agent Context Firewall sanitization."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "Local file path to scanned PDF or image file.",
                        },
                        "dpi": {
                            "type": "integer",
                            "default": 200,
                            "description": "Rasterization DPI for PDF pages (150-300).",
                        },
                        "max_pages": {
                            "type": "integer",
                            "default": 25,
                            "minimum": 1,
                            "maximum": 200,
                            "description": "Maximum number of PDF pages to OCR.",
                        },
                        "firewall_mode": {
                            "type": "string",
                            "enum": ["sanitize", "audit", "strict"],
                            "default": "sanitize",
                            "description": "Agent Context Firewall mode: 'sanitize' (default), 'audit', or 'strict'.",
                        },
                        "spotlight": {
                            "type": "boolean",
                            "default": False,
                            "description": "Wrap OCR markdown in <untrusted_document_content> XML spotlight tags.",
                        },
                    },
                    "required": ["source"],
                },
            },
            {
                "name": "goldpan_scan_repo",
                "description": (
                    "Scan a codebase repository for indirect prompt injection, hidden Unicode steganography, "
                    "and malicious exfiltration beacons. Returns a bounded summary with provenance, coverage, "
                    "and residual unknowns to keep agent context clean."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "default": ".",
                            "description": "Directory or repository path to scan.",
                        },
                        "detail": {
                            "type": "string",
                            "enum": ["summary", "complete"],
                            "default": "summary",
                            "description": "Level of detail: 'summary' returns bounded findings (recommended for agent context); 'complete' exports full JSON report to file.",
                        },
                        "profile": {
                            "type": "string",
                            "enum": ["code", "text"],
                            "default": "code",
                            "description": "Context firewall scanning profile: 'code' (default) or 'text'.",
                        },
                        "max_file_kb": {
                            "type": "integer",
                            "default": 1024,
                            "minimum": 1,
                            "description": "Maximum individual file size in KB to scan.",
                        },
                        "include": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of glob patterns to include (e.g. ['*.py', '*.md']).",
                        },
                        "exclude": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of glob patterns to exclude.",
                        },
                        "max_tokens": {
                            "type": "integer",
                            "default": 3000,
                            "minimum": 200,
                            "maximum": 50000,
                            "description": "Maximum estimated tokens to return in summary mode.",
                        },
                    },
                },
            },
        ]

    def get_resources(self) -> list[dict[str, Any]]:
        docs = self.chroma.get_all_documents()
        resources = []
        for doc in docs:
            doc_id = doc.get("id")
            if not doc_id:
                continue
            resources.append(
                {
                    "uri": f"goldpan://kb/{doc_id}",
                    "name": doc.get("title", doc_id),
                    "description": f"Ingested Markdown document from {doc.get('source', 'local')} ({doc.get('embedding_mode', 'local_onnx')})",
                    "mimeType": "text/markdown",
                }
            )
        return resources

    def _get_document_firewall_report(
        self, doc_id: str
    ) -> tuple[FirewallReport, bool]:
        reports: list[FirewallReport] = []
        for col in (
            self.chroma.local_collection,
            self.chroma.gemini_collection,
            self.chroma.legacy_collection,
        ):
            if col is None:
                continue
            try:
                res = col.get(where={"document_id": doc_id}, include=["metadatas"])
            except Exception as exc:
                logger.warning(
                    "Failed reading firewall metadata for document %s: %s",
                    doc_id,
                    exc,
                )
                continue
            for meta in res.get("metadatas") or []:
                rep, has_meta = _firewall_report_from_metadata(meta)
                if has_meta and rep is not None:
                    reports.append(rep)
        if not reports:
            return FirewallReport(mode="sanitize"), False
        return _aggregate_firewall_reports(reports), True

    def read_resource(self, uri: str) -> dict[str, Any]:
        if not isinstance(uri, str) or not uri.startswith("goldpan://kb/"):
            raise ValueError(f"Unsupported resource URI: {uri}")
        doc_id = uri.replace("goldpan://kb/", "", 1).strip()
        if not doc_id:
            raise ValueError(f"Unsupported resource URI: {uri}")
        for doc in self.chroma.get_all_documents():
            if doc.get("id") == doc_id:
                p = doc.get("physical_file")
                if p and os.path.exists(p):
                    with open(p, "r", encoding="utf-8") as f:
                        text = f.read()
                    fw_rep, has_fw_meta = self._get_document_firewall_report(doc_id)
                    meta_obj = build_provenance_meta(
                        fw_rep, source=str(doc.get("source", p))
                    )
                    residual_unknowns: list[str] = []
                    if not has_fw_meta:
                        residual_unknowns.append(
                            "Legacy KB document lacks stored firewall metadata; provenance firewall fields reflect default sanitize telemetry."
                        )
                        meta_obj["provenance"]["residual_unknowns"] = residual_unknowns
                    out: dict[str, Any] = {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "text/markdown",
                                "text": text,
                            }
                        ],
                        "_meta": meta_obj,
                    }
                    if residual_unknowns:
                        out["residual_unknowns"] = residual_unknowns
                    return out
        raise FileNotFoundError(f"Knowledge Base document not found for URI: {uri}")

    def _save_physical_kb_file(
        self, doc_id: str, source_name: str, markdown: str
    ) -> str:
        safe_stem = (
            re.sub(r'[\\/*?:"<>|]', "", os.path.basename(source_name))[:50]
            or "document"
        )
        safe_filename = f"{safe_stem}_{doc_id[:8]}.md"
        physical_path = os.path.join(self.kb_dir, safe_filename)
        with open(physical_path, "w", encoding="utf-8") as f:
            f.write(markdown)
        return physical_path

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "goldpan_extract":
            source = str(arguments.get("source", "")).strip()
            if not source or "\x00" in source:
                raise ValueError("Invalid 'source' parameter.")
            if not _is_url(source):
                source = os.path.abspath(source)
                if not os.path.exists(source):
                    raise FileNotFoundError(f"Source file not found: {source}")

            detail = arguments.get("detail", "summary")
            max_chars = int(arguments.get("max_chars", 4000))
            ingest_to_kb = bool(arguments.get("ingest_to_kb", False))
            use_pw = bool(arguments.get("use_playwright_fallback", True))
            firewall_mode = str(arguments.get("firewall_mode", "sanitize"))
            spotlight = bool(arguments.get("spotlight", False))
            enable_ocr = bool(arguments.get("enable_ocr", True))

            pipeline = _build_pipeline(
                source,
                api_key=self.api_key,
                use_playwright_fallback=use_pw,
                firewall_mode=firewall_mode,
                enable_ocr=enable_ocr,
            )
            result = pipeline.process(source)
            full_text = result.text
            total_chars = len(full_text)
            fw_report = result.firewall or FirewallReport(mode=firewall_mode)

            residual_unknowns: list[str] = []
            router_mode = result.stats.get("router_mode", "local_heuristic")
            if router_mode == "local_heuristic":
                residual_unknowns.append(
                    "SemanticRouterFilter executed in local_heuristic mode (no GEMINI_API_KEY configured or document < 1000 chars)."
                )
            ocr_stats = result.stats.get("ocr")
            if (
                not _is_url(source)
                and os.path.splitext(source)[1].lower()
                in [".jpg", ".jpeg", ".png", ".webp"]
                and not self.api_key
            ):
                ocr_backend = (
                    ocr_stats.get("backend") if isinstance(ocr_stats, dict) else None
                )
                if not enable_ocr or not ocr_stats or ocr_backend == "builtin_glyph":
                    reason = (
                        "OCR disabled"
                        if not enable_ocr
                        else (
                            "offline OCR fell back to builtin_glyph layout-only mode"
                            if ocr_backend == "builtin_glyph"
                            else "offline OCR did not execute"
                        )
                    )
                    residual_unknowns.append(
                        f"Image processed via local Pillow EXIF/geometry inspector ({reason}); Cloud Vision OCR was not invoked."
                    )

            truncated = False
            output_text = full_text
            if detail == "summary" and total_chars > max_chars:
                output_text = full_text[:max_chars]
                truncated = True
                residual_unknowns.append(
                    f"Output truncated at {max_chars}/{total_chars} characters under detail='summary'. Pass detail='complete' or increase max_chars for full text."
                )

            if spotlight:
                output_text = spotlight_untrusted_content(
                    output_text, source=source, report=fw_report
                )

            ingested_info = None
            if ingest_to_kb:
                title = result.doc_info.title or os.path.basename(source)
                doc_id = compute_document_id(full_text, source)
                physical_path = self._save_physical_kb_file(doc_id, source, full_text)
                meta = {
                    "document_id": doc_id,
                    "title": title,
                    "source_url": result.doc_info.source_url,
                    "file_path": result.doc_info.file_path,
                    "physical_file": physical_path,
                    **_firewall_metadata_fields(fw_report),
                }
                emb_mode = self.chroma.ingest_document(
                    document_id=doc_id,
                    text=full_text,
                    metadata=meta,
                    api_key=self.api_key,
                )
                ingested_info = {
                    "document_id": doc_id,
                    "embedding_mode": emb_mode,
                    "physical_file": physical_path,
                }

            meta_obj = build_provenance_meta(fw_report, source=source)
            payload = {
                "title": result.doc_info.title,
                "source": source,
                "detail": detail,
                "truncated": truncated,
                "markdown": output_text,
                "stats": {
                    **result.stats,
                    "total_chars": total_chars,
                    "returned_chars": len(output_text),
                },
                "firewall": fw_report.model_dump(),
                "ingested": ingested_info,
                "coverage": {
                    "completeness": "partial"
                    if (truncated or router_mode == "local_heuristic")
                    else "complete",
                    "router_mode": router_mode,
                    "total_chars": total_chars,
                    "returned_chars": len(output_text),
                },
                "residual_unknowns": residual_unknowns,
                "_meta": meta_obj,
            }
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(payload, ensure_ascii=False, indent=2),
                    }
                ],
                "_meta": payload["_meta"],
            }

        elif name == "goldpan_kb_ingest":
            markdown = str(arguments.get("markdown", "")).strip()
            title = str(arguments.get("title", "Untitled Document")).strip()
            source = str(arguments.get("source", title)).strip()
            prefer_local = bool(arguments.get("prefer_local", True))
            firewall_mode = _validate_firewall_mode(
                arguments.get("firewall_mode", "sanitize")
            )
            if not markdown:
                raise ValueError("'markdown' cannot be empty.")

            clean_markdown, fw_report = AgentContextFirewall(
                mode=firewall_mode
            ).process_text(markdown)
            doc_id = compute_document_id(clean_markdown, source)
            physical_path = self._save_physical_kb_file(doc_id, source, clean_markdown)
            meta = {
                "document_id": doc_id,
                "title": title,
                "source_url": source if _is_url(source) else None,
                "file_path": None if _is_url(source) else source,
                "physical_file": physical_path,
                **_firewall_metadata_fields(fw_report),
            }
            emb_mode, chunks_count = self.chroma.ingest_document_with_count(
                document_id=doc_id,
                text=clean_markdown,
                metadata=meta,
                api_key=self.api_key,
                prefer_local=prefer_local,
            )
            meta_obj = build_provenance_meta(fw_report, source=source)

            payload = {
                "status": "success",
                "document_id": doc_id,
                "title": title,
                "embedding_mode": emb_mode,
                "chunks_indexed": chunks_count,
                "physical_file": physical_path,
                "firewall": fw_report.model_dump(),
                "coverage": {
                    "completeness": "complete",
                    "embedding_mode": emb_mode,
                    "chunks_indexed": chunks_count,
                },
                "residual_unknowns": [],
                "_meta": meta_obj,
            }
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(payload, ensure_ascii=False, indent=2),
                    }
                ],
                "_meta": meta_obj,
            }

        elif name == "goldpan_kb_search":
            query = str(arguments.get("query", "")).strip()
            if not query:
                raise ValueError("'query' is required.")
            n_results = int(arguments.get("n_results", 4))
            detail = arguments.get("detail", "summary")
            spotlight = bool(arguments.get("spotlight", False))

            hits = self.chroma.search_with_citations(
                query, n_results=n_results, api_key=self.api_key
            )
            residual_unknowns: list[str] = []
            if not self.api_key and self.chroma.gemini_collection.count() > 0:
                residual_unknowns.append(
                    "Cloud collection 'goldpan_kb_gemini' contains vectors but was skipped because GEMINI_API_KEY is not set; searched local E5 ONNX + SQLite FTS5 only."
                )
            mig = self.chroma.check_migration_status()
            if mig.get("needs_migration"):
                residual_unknowns.append(mig["warning"])

            formatted_hits = []
            hit_fw_reports: list[FirewallReport] = []
            missing_fw_meta_count = 0
            for h in hits:
                text = h["text"]
                truncated = False
                if detail == "summary" and len(text) > 800:
                    text = text[:800] + "..."
                    truncated = True
                hit_fw_rep, has_fw_meta = _firewall_report_from_metadata(
                    h.get("metadata")
                )
                if has_fw_meta and hit_fw_rep is not None:
                    hit_fw_reports.append(hit_fw_rep)
                else:
                    missing_fw_meta_count += 1
                if spotlight:
                    text = spotlight_untrusted_content(
                        text, source=str(h["source"]), report=hit_fw_rep
                    )
                formatted_hits.append(
                    {
                        "title": h["title"],
                        "source": h["source"],
                        "embedding_mode": h["embedding_mode"],
                        "distance": round(h["distance"], 4),
                        "rrf_score": h.get("rrf_score", 0.0),
                        "truncated": truncated,
                        "firewall": hit_fw_rep.model_dump() if hit_fw_rep else None,
                        "text": text,
                    }
                )

            if missing_fw_meta_count > 0:
                residual_unknowns.append(
                    f"{missing_fw_meta_count} retrieved chunk(s) lack stored firewall metadata (legacy index); run re-ingest or goldpan_kb_audit to inspect."
                )

            agg_fw_report = _aggregate_firewall_reports(hit_fw_reports)
            meta_obj = build_provenance_meta(agg_fw_report, source="goldpan_kb")
            payload = {
                "query": query,
                "detail": detail,
                "results_count": len(formatted_hits),
                "results": formatted_hits,
                "coverage": {
                    "completeness": "partial" if residual_unknowns else "complete",
                    "local_collection_chunks": self.chroma.local_collection.count(),
                    "gemini_collection_chunks": self.chroma.gemini_collection.count(),
                    "sqlite_fts5_chunks": self.chroma.fts_index.count()
                    if self.chroma.fts_index
                    else 0,
                },
                "residual_unknowns": residual_unknowns,
                "_meta": meta_obj,
            }
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(payload, ensure_ascii=False, indent=2),
                    }
                ],
                "_meta": payload["_meta"],
            }

        elif name == "goldpan_kb_list":
            docs = self.chroma.get_all_documents()
            payload = {
                "total_documents": len(docs),
                "documents": docs,
                "coverage": {
                    "completeness": "complete",
                    "local_collection_chunks": self.chroma.local_collection.count(),
                    "gemini_collection_chunks": self.chroma.gemini_collection.count(),
                },
                "residual_unknowns": [],
            }
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(payload, ensure_ascii=False, indent=2),
                    }
                ]
            }

        elif name == "goldpan_kb_delete":
            doc_id = str(arguments.get("document_id", "")).strip()
            if not doc_id:
                raise ValueError("'document_id' is required.")
            for doc in self.chroma.get_all_documents():
                if doc.get("id") == doc_id and doc.get("physical_file"):
                    p = doc["physical_file"]
                    if os.path.exists(p):
                        os.remove(p)
                    break
            self.chroma.delete_document(doc_id)
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {"status": "success", "deleted_document_id": doc_id},
                            indent=2,
                        ),
                    }
                ]
            }

        elif name == "goldpan_kb_audit":
            audit_res = self.chroma.audit_kb()
            findings = audit_res.get("findings") or []
            seen_signals: set[str] = set()
            audit_signals: list[str] = []
            max_risk = 0.0
            for item in findings:
                max_risk = max(max_risk, float(item.get("risk_score", 0.0)))
                for sig in item.get("signals") or []:
                    if sig and sig not in seen_signals:
                        seen_signals.add(sig)
                        audit_signals.append(sig)
            fw_rep = FirewallReport(
                mode="audit",
                risk_score=max_risk,
                is_suspicious=bool(findings),
                sanitized_count=0,
                signals=audit_signals,
            )
            meta_obj = build_provenance_meta(
                fw_rep, source=str(audit_res.get("collection", "goldpan_kb"))
            )
            payload = {
                **audit_res,
                "_meta": meta_obj,
            }
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(payload, ensure_ascii=False, indent=2),
                    }
                ],
                "_meta": meta_obj,
            }

        elif name == "goldpan_doctor":
            diag = collect_doctor_diagnostics(persist_dir=self.chroma.persist_directory)
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(diag, ensure_ascii=False, indent=2),
                    }
                ]
            }

        elif name == "goldpan_ocr":
            source = str(arguments.get("source", "")).strip()
            if not source or "\x00" in source:
                raise ValueError("Invalid 'source' parameter.")
            source = os.path.abspath(source)
            if not os.path.exists(source):
                raise FileNotFoundError(f"File not found: {source}")

            ext = os.path.splitext(source)[1].lower()
            dpi = int(arguments.get("dpi", 200))
            max_pages = int(arguments.get("max_pages", 25))
            if max_pages < 1 or max_pages > 200:
                raise ValueError("'max_pages' must be between 1 and 200.")
            firewall_mode = _validate_firewall_mode(
                arguments.get("firewall_mode", "sanitize")
            )
            spotlight = bool(arguments.get("spotlight", False))

            ocr_engine = self._get_ocr_engine(firewall_mode)
            residual_unknowns: list[str] = []

            if ext == ".pdf":
                res = ocr_engine.extract_from_pdf(
                    source, max_pages=max_pages, dpi=dpi
                )
                text = res.text
                fw_rep = res.firewall_report or FirewallReport(mode=firewall_mode)
                pages_processed = len(res.pages)
                total_pages = int(getattr(res, "total_pages", 0) or pages_processed)
                truncated_pages = int(
                    getattr(res, "truncated_pages", 0)
                    or max(0, total_pages - pages_processed)
                )
                used_builtin = res.backend == "builtin_glyph" or any(
                    p.backend == "builtin_glyph" for p in res.pages
                )
                meta_info = {
                    "is_scanned": res.is_scanned,
                    "avg_confidence": res.avg_confidence,
                    "backend": res.backend,
                    "pages_count": pages_processed,
                    "total_pages": total_pages,
                    "truncated_pages": truncated_pages,
                    "duration_ms": res.total_duration_ms,
                }
                if truncated_pages > 0:
                    residual_unknowns.append(
                        f"PDF OCR truncated by max_pages={max_pages}: processed {pages_processed}/{total_pages} pages ({truncated_pages} omitted). Increase max_pages for full document OCR."
                    )
                if used_builtin:
                    residual_unknowns.append(
                        "Offline OCR used builtin_glyph layout-only fallback; install rapidocr_onnxruntime or pytesseract for full text recognition."
                    )
                coverage = {
                    "completeness": "partial"
                    if (truncated_pages > 0 or used_builtin)
                    else "complete",
                    "pages_processed": pages_processed,
                    "total_pages": total_pages,
                    "truncated_pages": truncated_pages,
                }
            else:
                p_res = ocr_engine.extract_from_image(source)
                text = p_res.text
                fw_rep = p_res.firewall_report or FirewallReport(mode=firewall_mode)
                used_builtin = p_res.backend == "builtin_glyph"
                meta_info = {
                    "confidence": p_res.confidence,
                    "backend": p_res.backend,
                    "lines_count": p_res.lines_count,
                    "duration_ms": p_res.duration_ms,
                }
                if used_builtin:
                    residual_unknowns.append(
                        "Offline OCR used builtin_glyph layout-only fallback; install rapidocr_onnxruntime or pytesseract for full text recognition."
                    )
                coverage = {
                    "completeness": "partial" if used_builtin else "complete",
                    "pages_processed": 1,
                    "total_pages": 1,
                    "truncated_pages": 0,
                }

            if spotlight:
                text = spotlight_untrusted_content(text, source=source, report=fw_rep)

            meta_obj = build_provenance_meta(fw_rep, source=source)
            payload = {
                "source": source,
                "text": text,
                "ocr": meta_info,
                "firewall": fw_rep.model_dump(),
                "coverage": coverage,
                "residual_unknowns": residual_unknowns,
                "_meta": meta_obj,
            }
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(payload, ensure_ascii=False, indent=2),
                    }
                ],
                "_meta": meta_obj,
            }

        elif name == "goldpan_scan_repo":
            target_path = str(arguments.get("path", ".")).strip()
            detail = str(arguments.get("detail", "summary")).lower()
            profile = str(arguments.get("profile", "code")).lower()
            if profile not in ("code", "text"):
                raise ValueError(
                    f"Invalid 'profile': {profile!r}. Expected 'code' or 'text'."
                )
            max_file_kb = int(arguments.get("max_file_kb", 1024))
            if max_file_kb < 1:
                raise ValueError("'max_file_kb' must be >= 1.")
            raw_max_tokens = int(arguments.get("max_tokens", 3000))
            max_tokens = max(200, min(50000, raw_max_tokens))
            include = arguments.get("include")
            exclude = arguments.get("exclude")

            from .scan import CodeScanner

            scanner = CodeScanner(
                root_dir=target_path,
                mode="audit",
                profile=profile,
                include_patterns=include,
                exclude_patterns=exclude,
                max_file_kb=max_file_kb,
            )
            report = scanner.scan()

            coverage_dict = report.coverage.model_dump()
            residual_unknowns = list(coverage_dict.get("residual_unknowns") or [])

            if detail == "complete":
                export_path = os.path.join(
                    tempfile.gettempdir(),
                    f"goldpan_scan_report_{uuid.uuid4().hex[:8]}.json",
                )
                with open(export_path, "w", encoding="utf-8") as f:
                    f.write(report.to_json())
                payload = {
                    "summary": f"Complete scan exported to {export_path}",
                    "profile": profile,
                    "files_scanned": report.files_scanned,
                    "findings_count": len(report.findings),
                    "coverage": coverage_dict,
                    "export_file": export_path,
                }
            else:
                base_payload: dict[str, Any] = {
                    "root_path": report.root_path,
                    "profile": profile,
                    "files_scanned": report.files_scanned,
                    "files_skipped": report.files_skipped,
                    "is_suspicious": report.is_suspicious,
                    "highest_risk": report.highest_risk,
                    "total_findings": len(report.findings),
                    "top_findings": [],
                    "findings_truncated": False,
                    "clean_files_count": len(report.clean_files),
                    "suspicious_files_count": len(report.suspicious_files),
                    "coverage": coverage_dict,
                    "duration_ms": report.duration_ms,
                }
                approx_tokens = _approx_tokens(
                    json.dumps(base_payload, ensure_ascii=False)
                )
                top_findings: list[dict[str, Any]] = []
                findings_truncated = False
                for finding in report.findings:
                    f_dict = finding.model_dump()
                    f_tokens = _approx_tokens(json.dumps(f_dict, ensure_ascii=False))
                    if approx_tokens + f_tokens > max_tokens:
                        findings_truncated = True
                        break
                    top_findings.append(f_dict)
                    approx_tokens += f_tokens

                if findings_truncated:
                    omitted = len(report.findings) - len(top_findings)
                    residual_unknowns.append(
                        f"top_findings truncated to {len(top_findings)}/{len(report.findings)} findings "
                        f"to fit max_tokens={max_tokens} ({omitted} omitted). Pass detail='complete' or "
                        f"increase max_tokens for full findings."
                    )
                    coverage_dict["completeness"] = "partial"
                    coverage_dict["residual_unknowns"] = residual_unknowns

                base_payload["top_findings"] = top_findings
                base_payload["findings_truncated"] = findings_truncated
                base_payload["approx_tokens"] = approx_tokens
                payload = base_payload

            seen_scan_signals: set[str] = set()
            scan_signals: list[str] = []
            for f in report.findings:
                if f.signal and f.signal not in seen_scan_signals:
                    seen_scan_signals.add(f.signal)
                    scan_signals.append(f.signal)
            fw_rep = FirewallReport(
                mode="audit",
                risk_score=float(report.highest_risk),
                is_suspicious=bool(report.is_suspicious),
                sanitized_count=0,
                signals=scan_signals,
            )
            prov_meta = build_provenance_meta(fw_rep, source=report.root_path)
            prov_meta["provenance"]["tool"] = "goldpan_scan_repo"
            prov_meta["provenance"]["coverage"] = coverage_dict
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(payload, ensure_ascii=False, indent=2),
                    }
                ],
                "_meta": prov_meta,
            }

        else:
            raise ValueError(f"Unknown tool: {name}")

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        if req_id is None:
            return None

        if not isinstance(params, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32602,
                    "message": "Invalid params: expected object.",
                },
            }

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": "goldpan-mcp",
                        "version": __version__,
                    },
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.get_tools()}
            elif method == "tools/call":
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                if not isinstance(tool_args, dict):
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32602,
                            "message": "Invalid params: 'arguments' must be an object.",
                        },
                    }
                try:
                    result = self.call_tool(tool_name, tool_args)
                except PromptInjectionBlockedError as blocked:
                    result = {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "error": str(blocked),
                                        "risk_score": blocked.risk_score,
                                        "signals": blocked.signals,
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        "isError": True,
                    }
                except Exception as e:
                    result = {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps({"error": str(e)}, ensure_ascii=False),
                            }
                        ],
                        "isError": True,
                    }
            elif method == "resources/list":
                result = {"resources": self.get_resources()}
            elif method == "resources/read":
                uri = params.get("uri", "")
                result = self.read_resource(uri)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except (FileNotFoundError, LookupError) as e:
            if method == "resources/read":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32002, "message": str(e)},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(e)},
            }
        except ValueError as e:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(e)},
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(e)},
            }


def main() -> None:
    """Run GoldPan MCP Server over stdio (supports both newline-delimited and Content-Length JSON-RPC)."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)
    raw_stdin = sys.stdin.buffer
    raw_stdout = sys.stdout.buffer
    sys.stdout = sys.stderr  # Prevent any third-party print() from corrupting JSON-RPC frames

    server = GoldPanMCPServer()

    while True:
        line = raw_stdin.readline()
        if not line:
            break

        stripped = line.strip()
        if not stripped:
            continue

        use_content_length = False
        if stripped.lower().startswith(b"content-length:"):
            use_content_length = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = raw_stdin.readline()
                if not hdr or hdr.strip() == b"":
                    break
            body = raw_stdin.read(length)
        else:
            body = stripped

        try:
            req = json.loads(body.decode("utf-8"))
        except Exception:
            continue

        resp = server.handle_request(req)
        if resp is not None:
            out_bytes = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            if use_content_length:
                header = f"Content-Length: {len(out_bytes)}\r\n\r\n".encode("ascii")
                raw_stdout.write(header + out_bytes)
            else:
                raw_stdout.write(out_bytes + b"\n")
            raw_stdout.flush()


if __name__ == "__main__":
    main()
