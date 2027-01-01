"""Tool definitions, ToolAnnotations, Draft 2020-12 outputSchema, and dual-emit helpers (Tier 0)."""

import json
from typing import Any

from .protocol import version_gte

ASYNC_CAPABLE_TOOLS: frozenset[str] = frozenset(
    {"goldpan_ocr", "goldpan_scan_repo", "goldpan_kb_ingest_dir"}
)

ASYNC_TASK_HANDLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string"},
        "status": {"type": "string", "enum": ["queued", "running"]},
        "poll_tool": {"type": "string", "const": "goldpan_task_status"},
        "poll_interval_ms": {"type": "integer", "minimum": 100},
    },
    "required": ["task_id", "status", "poll_tool", "poll_interval_ms"],
    "additionalProperties": False,
}

FIREWALL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "mode": {"type": "string"},
        "risk_score": {"type": "number"},
        "is_suspicious": {"type": "boolean"},
        "sanitized_count": {"type": "integer"},
        "signals": {"type": "array", "items": {"type": "string"}},
        "untrusted_content": {"type": "boolean"},
    },
    "required": ["mode", "risk_score", "is_suspicious", "sanitized_count", "signals"],
    "additionalProperties": True,
}

PROVENANCE_META_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "provenance": {
            "type": "object",
            "properties": {
                "untrusted_content": {"type": "boolean"},
                "source": {"type": "string"},
                "firewall": FIREWALL_SCHEMA,
            },
            "required": ["untrusted_content", "source", "firewall"],
            "additionalProperties": True,
        }
    },
    "required": ["provenance"],
    "additionalProperties": True,
}

COVERAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "completeness": {"type": "string"},
    },
    "required": ["completeness"],
    "additionalProperties": True,
}


def build_tool_result(
    payload: dict[str, Any], meta: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Dual-emit structuredContent and canonical JSON text content across all MCP versions."""
    result: dict[str, Any] = {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False, indent=2),
            }
        ],
        "structuredContent": payload,
    }
    if meta is not None:
        result["_meta"] = meta
    return result


def build_error_result(error_obj: dict[str, Any]) -> dict[str, Any]:
    """Build an isError=True tool result without structuredContent."""
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(error_obj, ensure_ascii=False),
            }
        ],
        "isError": True,
    }


def _annotations(
    title: str,
    *,
    read_only: bool,
    destructive: bool,
    idempotent: bool,
    open_world: bool,
) -> dict[str, Any]:
    return {
        "title": title,
        "readOnlyHint": read_only,
        "destructiveHint": destructive,
        "idempotentHint": idempotent,
        "openWorldHint": open_world,
    }


def get_tool_definitions(
    protocol_version: str | None = None,
) -> list[dict[str, Any]]:
    """Return full MCP tool definitions for all 15 GoldPan tools."""
    include_task_execution = protocol_version is None or version_gte(
        protocol_version, "2025-11-25"
    )
    tools: list[dict[str, Any]] = [
        {
            "name": "goldpan_extract",
            "title": "Extract Document or URL",
            "description": (
                "Extract clean, AI-ready Markdown from any URL (Web, GitHub blob, YouTube) or local file "
                "(PDF, DOCX, CSV, JSON, XML, Image, Audio) protected by the Agent Context Firewall. "
                "Defaults to detail='summary' with a bounded character budget; pass detail='complete' for full output."
            ),
            "annotations": _annotations(
                "Extract Document or URL",
                read_only=False,
                destructive=False,
                idempotent=True,
                open_world=True,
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
                    "workspace": {
                        "type": "string",
                        "default": "default",
                        "description": "Target KB workspace slug when ingest_to_kb=true.",
                    },
                },
                "required": ["source"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "title": {"type": ["string", "null"]},
                    "source": {"type": "string"},
                    "detail": {"type": "string"},
                    "truncated": {"type": "boolean"},
                    "markdown": {"type": "string"},
                    "stats": {"type": "object", "additionalProperties": True},
                    "firewall": FIREWALL_SCHEMA,
                    "ingested": {"type": ["object", "null"], "additionalProperties": True},
                    "coverage": COVERAGE_SCHEMA,
                    "residual_unknowns": {"type": "array", "items": {"type": "string"}},
                    "_meta": PROVENANCE_META_SCHEMA,
                },
                "required": [
                    "source",
                    "detail",
                    "truncated",
                    "markdown",
                    "stats",
                    "firewall",
                    "coverage",
                    "residual_unknowns",
                    "_meta",
                ],
                "additionalProperties": True,
            },
        },
        {
            "name": "goldpan_kb_ingest",
            "title": "Ingest Markdown into Knowledge Base",
            "description": (
                "Ingest Markdown content into the local GoldPan v3 Knowledge Base (Multilingual E5 ONNX + "
                "SQLite FTS5 + Hierarchical Breadcrumb Chunker + physical KB/*.md mirror)."
            ),
            "annotations": _annotations(
                "Ingest Markdown into Knowledge Base",
                read_only=False,
                destructive=False,
                idempotent=True,
                open_world=False,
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
                    "workspace": {
                        "type": "string",
                        "default": "default",
                        "description": "Target KB workspace slug (default: 'default').",
                    },
                },
                "required": ["markdown", "title"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                    "document_id": {"type": "string"},
                    "title": {"type": "string"},
                    "embedding_mode": {"type": "string"},
                    "chunks_indexed": {"type": "integer"},
                    "physical_file": {"type": "string"},
                    "firewall": FIREWALL_SCHEMA,
                    "coverage": COVERAGE_SCHEMA,
                    "residual_unknowns": {"type": "array", "items": {"type": "string"}},
                    "_meta": PROVENANCE_META_SCHEMA,
                },
                "required": [
                    "status",
                    "document_id",
                    "title",
                    "embedding_mode",
                    "chunks_indexed",
                    "physical_file",
                    "firewall",
                    "coverage",
                    "residual_unknowns",
                    "_meta",
                ],
                "additionalProperties": True,
            },
        },
        {
            "name": "goldpan_kb_search",
            "title": "Hybrid Search Knowledge Base",
            "description": (
                "Run Hybrid RRF search (Multilingual E5 384d + SQLite FTS5 BM25 + Gemini 768d) across the "
                "GoldPan Knowledge Base with optional metadata filtering and firewall provenance."
            ),
            "annotations": _annotations(
                "Hybrid Search Knowledge Base",
                read_only=True,
                destructive=False,
                idempotent=True,
                open_world=False,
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
                    "document_id": {
                        "type": "string",
                        "description": "Optional exact document_id filter.",
                    },
                    "source": {
                        "type": "string",
                        "description": "Optional exact source/source_url/file_path filter.",
                    },
                    "loai_van_ban": {
                        "type": "string",
                        "description": "Optional Vietnamese legal document type filter (case-insensitive NFC).",
                    },
                    "so_hieu": {
                        "type": "string",
                        "description": "Optional official document number filter (case-insensitive NFC).",
                    },
                    "workspace": {
                        "type": "string",
                        "default": "default",
                        "description": "Target KB workspace slug (default: 'default').",
                    },
                    "rerank": {
                        "type": "boolean",
                        "default": False,
                        "description": "Opt-in Stage-2 cross-encoder reranking (gracefully falls back to Stage-1 RRF if weights are missing).",
                    },
                },
                "required": ["query"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "workspace": {"type": "string"},
                    "query": {"type": "string"},
                    "detail": {"type": "string"},
                    "results_count": {"type": "integer"},
                    "results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "rerank_score": {"type": ["number", "null"]},
                            },
                            "additionalProperties": True,
                        },
                    },
                    "filters": {"type": "object", "additionalProperties": True},
                    "coverage": COVERAGE_SCHEMA,
                    "residual_unknowns": {"type": "array", "items": {"type": "string"}},
                    "_meta": PROVENANCE_META_SCHEMA,
                },
                "required": [
                    "query",
                    "detail",
                    "results_count",
                    "results",
                    "filters",
                    "coverage",
                    "residual_unknowns",
                    "_meta",
                ],
                "additionalProperties": True,
            },
        },
        {
            "name": "goldpan_kb_list",
            "title": "List Knowledge Base Documents",
            "description": (
                "List indexed documents in the GoldPan Knowledge Base with chunk counts. "
                "Calling with {} returns all documents unpaginated; pass limit/cursor to paginate."
            ),
            "annotations": _annotations(
                "List Knowledge Base Documents",
                read_only=True,
                destructive=False,
                idempotent=True,
                open_world=False,
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Optional maximum documents per page (omit both limit and cursor to return all).",
                    },
                    "cursor": {
                        "type": "string",
                        "description": "Optional opaque pagination cursor returned by a previous call.",
                    },
                    "workspace": {
                        "type": "string",
                        "default": "default",
                        "description": "Target KB workspace slug (default: 'default').",
                    },
                },
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "workspace": {"type": "string"},
                    "available_workspaces": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "total_documents": {"type": "integer"},
                    "count": {"type": "integer"},
                    "limit": {"type": ["integer", "null"]},
                    "has_more": {"type": "boolean"},
                    "next_cursor": {"type": ["string", "null"]},
                    "documents": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "title": {"type": "string"},
                                "source": {"type": "string"},
                                "embedding_mode": {"type": "string"},
                                "chunk_count": {"type": "integer"},
                            },
                            "required": ["id", "title", "source", "embedding_mode", "chunk_count"],
                            "additionalProperties": True,
                        },
                    },
                    "coverage": COVERAGE_SCHEMA,
                    "residual_unknowns": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "total_documents",
                    "count",
                    "limit",
                    "has_more",
                    "next_cursor",
                    "documents",
                    "coverage",
                    "residual_unknowns",
                ],
                "additionalProperties": True,
            },
        },
        {
            "name": "goldpan_kb_delete",
            "title": "Delete Knowledge Base Document",
            "description": "Delete a document by document_id from ChromaDB collections, SQLite FTS5, and remove its physical KB/*.md file if inside active kb_dir.",
            "annotations": _annotations(
                "Delete Knowledge Base Document",
                read_only=False,
                destructive=True,
                idempotent=True,
                open_world=False,
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "string",
                        "description": "UUID of the document to delete.",
                    },
                    "workspace": {
                        "type": "string",
                        "default": "default",
                        "description": "Target KB workspace slug (default: 'default').",
                    },
                },
                "required": ["document_id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                    "deleted_document_id": {"type": "string"},
                    "physical_file_deleted": {"type": "boolean"},
                    "residual_unknowns": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "status",
                    "deleted_document_id",
                    "physical_file_deleted",
                    "residual_unknowns",
                ],
                "additionalProperties": True,
            },
        },
        {
            "name": "goldpan_kb_audit",
            "title": "Audit Knowledge Base for Prompt Injections",
            "description": "Scan all chunks currently in the Knowledge Base for prompt injection signatures using AgentContextFirewall(mode='audit').",
            "annotations": _annotations(
                "Audit Knowledge Base for Prompt Injections",
                read_only=True,
                destructive=False,
                idempotent=True,
                open_world=False,
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "workspace": {
                        "type": "string",
                        "default": "default",
                        "description": "Target KB workspace slug (default: 'default').",
                    },
                    "all_workspaces": {
                        "type": "boolean",
                        "default": False,
                        "description": "Scan every known workspace when true.",
                    },
                },
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "total_chunks_scanned": {"type": "integer"},
                    "suspicious_chunks_count": {"type": "integer"},
                    "status": {"type": "string"},
                    "findings": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
                    "collections_scanned": {"type": "object", "additionalProperties": True},
                    "coverage": COVERAGE_SCHEMA,
                    "residual_unknowns": {"type": "array", "items": {"type": "string"}},
                    "_meta": PROVENANCE_META_SCHEMA,
                },
                "required": [
                    "collection",
                    "total_chunks_scanned",
                    "suspicious_chunks_count",
                    "status",
                    "findings",
                    "collections_scanned",
                    "coverage",
                    "residual_unknowns",
                    "_meta",
                ],
                "additionalProperties": True,
            },
        },
        {
            "name": "goldpan_doctor",
            "title": "Inspect GoldPan Runtime & Hardware Diagnostics",
            "description": "Inspect hardware execution providers (Tier 1 CPU INT8, Tier 2 DirectML/CoreML/OpenVINO, Tier 3 CUDA), warmup latency, SQLite FTS5 status, and v2->v3 migration health.",
            "annotations": _annotations(
                "Inspect GoldPan Runtime & Hardware Diagnostics",
                read_only=True,
                destructive=False,
                idempotent=True,
                open_world=False,
            ),
            "inputSchema": {
                "type": "object",
                "properties": {},
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "os": {"type": "string"},
                    "python_version": {"type": "string"},
                    "onnxruntime_version": {"type": "string"},
                    "available_providers": {"type": "array", "items": {"type": "string"}},
                    "selected_tier": {"type": "string"},
                    "active_provider": {"type": "string"},
                    "precision": {"type": "string"},
                    "batch_size": {"type": "integer"},
                    "fallback_triggered": {"type": "boolean"},
                    "fallback_reason": {"type": ["string", "null"]},
                    "warmup_ms": {"type": "number"},
                    "sample_embed_ms": {"type": "number"},
                    "embedding_model": {"type": "string"},
                    "embedding_dimension": {"type": "integer"},
                    "embedding_backend": {"type": "string"},
                    "embedding_variant": {"type": ["string", "null"]},
                    "embedding_model_path": {"type": ["string", "null"]},
                    "models_dir": {"type": "string"},
                    "legacy_model_cache_warning": {"type": ["string", "null"]},
                    "tokenizers_installed": {"type": "boolean"},
                    "reranker_backend": {"type": "string"},
                    "reranker_model": {"type": ["string", "null"]},
                    "index_backend_mismatch": {"type": "boolean"},
                    "index_backend_mismatch_warning": {"type": ["string", "null"]},
                    "workspaces": {"type": "array", "items": {"type": "string"}},
                    "persist_dir": {"type": "string"},
                    "sqlite_fts5_db": {"type": "string"},
                    "sqlite_fts5_exists": {"type": "boolean"},
                    "collections": {"type": "array", "items": {"type": "string"}},
                    "v2_legacy_chunks": {"type": "integer"},
                    "v3_e5_chunks": {"type": "integer"},
                    "migration_recommended": {"type": "boolean"},
                },
                "required": [
                    "os",
                    "python_version",
                    "onnxruntime_version",
                    "available_providers",
                    "selected_tier",
                    "active_provider",
                    "precision",
                    "batch_size",
                    "fallback_triggered",
                    "fallback_reason",
                    "warmup_ms",
                    "sample_embed_ms",
                    "embedding_model",
                    "embedding_dimension",
                    "persist_dir",
                    "sqlite_fts5_db",
                    "sqlite_fts5_exists",
                    "collections",
                    "v2_legacy_chunks",
                    "v3_e5_chunks",
                    "migration_recommended",
                ],
                "additionalProperties": True,
            },
        },
        {
            "name": "goldpan_ocr",
            "title": "Offline Vietnamese & Multilingual OCR",
            "description": (
                "Run 100% offline Vietnamese & Multilingual OCR on a scanned PDF or image file (.png, .jpg, .webp). "
                "Performs image contrast enhancement, binarization, and Agent Context Firewall sanitization."
            ),
            "annotations": _annotations(
                "Offline Vietnamese & Multilingual OCR",
                read_only=True,
                destructive=False,
                idempotent=True,
                open_world=False,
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
                    "async_mode": {
                        "type": "boolean",
                        "default": False,
                        "description": "Run asynchronously and return a pollable task handle instead of waiting.",
                    },
                },
                "required": ["source"],
            },
            "outputSchema": {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {
                            "source": {"type": "string"},
                            "text": {"type": "string"},
                            "ocr": {
                                "type": "object",
                                "properties": {
                                    "backend": {"type": "string"},
                                    "duration_ms": {"type": "number"},
                                    "is_scanned": {"type": "boolean"},
                                    "avg_confidence": {"type": "number"},
                                    "pages_count": {"type": "integer"},
                                    "total_pages": {"type": "integer"},
                                    "truncated_pages": {"type": "integer"},
                                    "confidence": {"type": "number"},
                                    "lines_count": {"type": "integer"},
                                },
                                "required": ["backend", "duration_ms"],
                                "additionalProperties": True,
                            },
                            "firewall": FIREWALL_SCHEMA,
                            "coverage": COVERAGE_SCHEMA,
                            "residual_unknowns": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "_meta": PROVENANCE_META_SCHEMA,
                        },
                        "required": [
                            "source",
                            "text",
                            "ocr",
                            "firewall",
                            "coverage",
                            "residual_unknowns",
                            "_meta",
                        ],
                        "additionalProperties": True,
                    },
                    ASYNC_TASK_HANDLE_SCHEMA,
                ]
            },
        },
        {
            "name": "goldpan_scan_repo",
            "title": "Scan Repository for Prompt Injection",
            "description": (
                "Scan a codebase repository for indirect prompt injection, hidden Unicode steganography, "
                "and malicious exfiltration beacons. Returns a bounded summary with provenance, coverage, "
                "and residual unknowns to keep agent context clean."
            ),
            "annotations": _annotations(
                "Scan Repository for Prompt Injection",
                read_only=True,
                destructive=False,
                idempotent=True,
                open_world=False,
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
                        "description": "Level of detail: 'summary' returns bounded findings; 'complete' exports full JSON report to temp file.",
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
                    "async_mode": {
                        "type": "boolean",
                        "default": False,
                        "description": "Run asynchronously and return a pollable task handle instead of waiting.",
                    },
                },
            },
            "outputSchema": {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {
                            "detail": {"type": "string", "enum": ["summary", "complete"]},
                            "profile": {"type": "string"},
                            "files_scanned": {"type": "integer"},
                            "is_suspicious": {"type": "boolean"},
                            "coverage": COVERAGE_SCHEMA,
                            "export_file": {"type": "string"},
                            "summary": {"type": "string"},
                            "findings_count": {"type": "integer"},
                        },
                        "required": [
                            "detail",
                            "profile",
                            "files_scanned",
                            "is_suspicious",
                            "coverage",
                        ],
                        "additionalProperties": True,
                    },
                    ASYNC_TASK_HANDLE_SCHEMA,
                ]
            },
        },
        {
            "name": "goldpan_inspect_outline",
            "title": "Inspect Document Structure & Outline",
            "description": (
                "Parse a local file, URL, or KB document (`kb:<doc_id>` / `goldpan://kb/<doc_id>`) into "
                "a compact structural outline with deterministic section_id values, breadcrumbs, page spans, "
                "firewall telemetry, and a reusable in-memory handle_id for targeted slicing."
            ),
            "annotations": _annotations(
                "Inspect Document Structure & Outline",
                read_only=True,
                destructive=False,
                idempotent=True,
                open_world=True,
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Local path, HTTP(S) URL, 'kb:<doc_id>', or 'goldpan://kb/<doc_id>'.",
                    },
                    "firewall_mode": {
                        "type": "string",
                        "enum": ["sanitize", "audit", "strict"],
                        "default": "sanitize",
                    },
                    "use_playwright_fallback": {"type": "boolean", "default": True},
                    "enable_ocr": {"type": "boolean", "default": True},
                    "max_sections": {
                        "type": "integer",
                        "default": 40,
                        "minimum": 1,
                        "maximum": 200,
                    },
                    "max_depth": {
                        "type": "integer",
                        "default": 4,
                        "minimum": 1,
                        "maximum": 6,
                    },
                    "workspace": {
                        "type": "string",
                        "default": "default",
                        "description": "KB workspace slug when source is a KB reference (kb:<doc_id>).",
                    },
                },
                "required": ["source"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "handle_id": {"type": "string"},
                    "source": {"type": "string"},
                    "source_type": {"type": "string"},
                    "title": {"type": "string"},
                    "total_chars": {"type": "integer"},
                    "estimated_tokens": {"type": "integer"},
                    "total_pages": {"type": ["integer", "null"]},
                    "total_sections": {"type": "integer"},
                    "returned_sections": {"type": "integer"},
                    "sections_truncated": {"type": "boolean"},
                    "cache_hit": {"type": "boolean"},
                    "legal_metadata": {"type": "object", "additionalProperties": True},
                    "sections": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
                    "firewall": FIREWALL_SCHEMA,
                    "coverage": COVERAGE_SCHEMA,
                    "residual_unknowns": {"type": "array", "items": {"type": "string"}},
                    "_meta": PROVENANCE_META_SCHEMA,
                },
                "required": [
                    "handle_id",
                    "source",
                    "source_type",
                    "title",
                    "total_chars",
                    "estimated_tokens",
                    "total_pages",
                    "total_sections",
                    "returned_sections",
                    "sections_truncated",
                    "cache_hit",
                    "legal_metadata",
                    "sections",
                    "firewall",
                    "coverage",
                    "residual_unknowns",
                    "_meta",
                ],
                "additionalProperties": True,
            },
        },
        {
            "name": "goldpan_read_slice",
            "title": "Read Targeted Document Slice",
            "description": (
                "Read a bounded slice of a document by section_id, page_range, offset+max_chars, or pagination cursor "
                "using a cached handle_id or direct source. Enables XML Data Spotlighting by default (spotlight=true)."
            ),
            "annotations": _annotations(
                "Read Targeted Document Slice",
                read_only=True,
                destructive=False,
                idempotent=True,
                open_world=True,
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "handle_id": {"type": "string"},
                    "source": {"type": "string"},
                    "section_id": {"type": "string"},
                    "page_range": {"type": "string"},
                    "offset": {"type": "integer", "default": 0, "minimum": 0},
                    "max_chars": {
                        "type": "integer",
                        "default": 4000,
                        "minimum": 200,
                        "maximum": 24000,
                    },
                    "cursor": {"type": "string"},
                    "firewall_mode": {
                        "type": "string",
                        "enum": ["sanitize", "audit", "strict"],
                        "default": "sanitize",
                    },
                    "spotlight": {"type": "boolean", "default": True},
                    "use_playwright_fallback": {"type": "boolean", "default": True},
                    "enable_ocr": {"type": "boolean", "default": True},
                    "workspace": {
                        "type": "string",
                        "default": "default",
                        "description": "KB workspace slug when reading a KB reference.",
                    },
                },
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "handle_id": {"type": "string"},
                    "source": {"type": "string"},
                    "selector": {"type": "string"},
                    "breadcrumb": {"type": "string"},
                    "start_char": {"type": "integer"},
                    "end_char": {"type": "integer"},
                    "total_chars": {"type": "integer"},
                    "returned_chars": {"type": "integer"},
                    "estimated_tokens": {"type": "integer"},
                    "page_start": {"type": ["integer", "null"]},
                    "page_end": {"type": ["integer", "null"]},
                    "has_more": {"type": "boolean"},
                    "next_cursor": {"type": ["string", "null"]},
                    "spotlighted": {"type": "boolean"},
                    "cache_hit": {"type": "boolean"},
                    "text": {"type": "string"},
                    "firewall": FIREWALL_SCHEMA,
                    "coverage": COVERAGE_SCHEMA,
                    "residual_unknowns": {"type": "array", "items": {"type": "string"}},
                    "_meta": PROVENANCE_META_SCHEMA,
                },
                "required": [
                    "handle_id",
                    "source",
                    "selector",
                    "breadcrumb",
                    "start_char",
                    "end_char",
                    "total_chars",
                    "returned_chars",
                    "estimated_tokens",
                    "page_start",
                    "page_end",
                    "has_more",
                    "next_cursor",
                    "spotlighted",
                    "cache_hit",
                    "text",
                    "firewall",
                    "coverage",
                    "residual_unknowns",
                    "_meta",
                ],
                "additionalProperties": True,
            },
        },
        {
            "name": "goldpan_task_status",
            "title": "Check Async Task Status",
            "description": (
                "Inspect progress, status, error, and (when completed) result payload "
                "of a background async task created by async_mode=True or params.task."
            ),
            "annotations": _annotations(
                "Check Async Task Status",
                read_only=True,
                destructive=False,
                idempotent=True,
                open_world=False,
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string", "description": "Async task identifier."},
                    "include_result": {
                        "type": "boolean",
                        "default": True,
                        "description": "Include full task result payload when status is 'completed'.",
                    },
                },
                "required": ["task_id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "tool_name": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": [
                            "queued",
                            "running",
                            "completed",
                            "failed",
                            "cancelled",
                        ],
                    },
                    "progress": {"type": "number"},
                    "total": {"type": ["number", "null"]},
                    "status_message": {"type": ["string", "null"]},
                    "created_at": {"type": "string"},
                    "updated_at": {"type": "string"},
                    "ttl_ms": {"type": "integer"},
                    "cancel_requested": {"type": "boolean"},
                    "result_truncated": {"type": "boolean"},
                    "error": {"type": ["object", "null"]},
                    "result": {"type": ["object", "null"]},
                },
                "required": [
                    "task_id",
                    "tool_name",
                    "status",
                    "progress",
                    "created_at",
                    "updated_at",
                    "ttl_ms",
                    "cancel_requested",
                    "result_truncated",
                ],
                "additionalProperties": True,
            },
        },
        {
            "name": "goldpan_task_cancel",
            "title": "Cancel Async Task",
            "description": "Request cooperative cancellation of a queued or running async task.",
            "annotations": _annotations(
                "Cancel Async Task",
                read_only=False,
                destructive=False,
                idempotent=True,
                open_world=False,
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string", "description": "Async task identifier."},
                },
                "required": ["task_id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "tool_name": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": [
                            "queued",
                            "running",
                            "completed",
                            "failed",
                            "cancelled",
                        ],
                    },
                    "cancel_requested": {"type": "boolean"},
                    "updated_at": {"type": "string"},
                },
                "required": [
                    "task_id",
                    "tool_name",
                    "status",
                    "cancel_requested",
                    "updated_at",
                ],
                "additionalProperties": True,
            },
        },
        {
            "name": "goldpan_kb_ingest_dir",
            "title": "Bulk Ingest Directory into Knowledge Base",
            "description": (
                "Walk a local directory (respecting .gitignore, WorkspaceRootsGuard, size and file caps), "
                "sanitize each file via AgentContextFirewall, and ingest into the Knowledge Base. "
                "Accepts .pdf and .docx by default (enable_ocr=False skips image-only PDFs with NO_TEXT_LAYER; "
                "set enable_ocr=True to OCR scanned PDFs and images)."
            ),
            "annotations": _annotations(
                "Bulk Ingest Directory into Knowledge Base",
                read_only=False,
                destructive=False,
                idempotent=True,
                open_world=False,
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Local directory path to walk and ingest.",
                    },
                    "include": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional include glob patterns.",
                    },
                    "exclude": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional exclude glob patterns.",
                    },
                    "max_file_kb": {
                        "type": "integer",
                        "default": 2048,
                        "minimum": 1,
                        "description": "Max individual file size in KB.",
                    },
                    "max_files": {
                        "type": "integer",
                        "default": 200,
                        "minimum": 1,
                        "maximum": 2000,
                        "description": "Max number of files to process.",
                    },
                    "firewall_mode": {
                        "type": "string",
                        "enum": ["sanitize", "audit", "strict"],
                        "default": "sanitize",
                        "description": "Firewall mode applied per file.",
                    },
                    "enable_ocr": {
                        "type": "boolean",
                        "default": False,
                        "description": "Enable OCR for scanned PDFs and include raster images.",
                    },
                    "prefer_local": {
                        "type": "boolean",
                        "default": True,
                        "description": "Use local ONNX embeddings (default True).",
                    },
                    "workspace": {
                        "type": "string",
                        "default": "default",
                        "description": "Target KB workspace slug (default: 'default').",
                    },
                    "incremental": {
                        "type": "boolean",
                        "default": True,
                        "description": "Skip unchanged files using SHA-256 + options hash manifest diffing.",
                    },
                    "prune_orphans": {
                        "type": "boolean",
                        "default": True,
                        "description": "Prune previously synced orphans deleted from disk (subject to safety guards).",
                    },
                    "async_mode": {
                        "type": "boolean",
                        "default": False,
                        "description": "Run asynchronously and return a pollable task handle instead of waiting.",
                    },
                },
                "required": ["path"],
            },
            "outputSchema": {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {
                            "workspace": {"type": "string"},
                            "incremental": {"type": "boolean"},
                            "path": {"type": "string"},
                            "files_ingested": {"type": "integer"},
                            "files_added": {"type": "integer"},
                            "files_updated": {"type": "integer"},
                            "files_unchanged": {"type": "integer"},
                            "files_pruned": {"type": "integer"},
                            "pruned_files": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "chunks_indexed": {"type": "integer"},
                            "skipped_files": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "path": {"type": "string"},
                                        "reason": {"type": "string"},
                                    },
                                    "required": ["path", "reason"],
                                },
                            },
                            "failed_files": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "path": {"type": "string"},
                                        "error": {"type": "string"},
                                    },
                                    "required": ["path", "error"],
                                },
                            },
                            "firewall": FIREWALL_SCHEMA,
                            "coverage": COVERAGE_SCHEMA,
                            "residual_unknowns": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "_meta": PROVENANCE_META_SCHEMA,
                        },
                        "required": [
                            "path",
                            "files_ingested",
                            "chunks_indexed",
                            "skipped_files",
                            "failed_files",
                            "firewall",
                            "coverage",
                            "residual_unknowns",
                            "_meta",
                        ],
                        "additionalProperties": True,
                    },
                    ASYNC_TASK_HANDLE_SCHEMA,
                ]
            },
        },
        {
            "name": "goldpan_models_status",
            "title": "Inspect Local ONNX Model Hub Status",
            "description": (
                "Read-only, offline-only, zero-ORT-session inspection of managed local ONNX models "
                "(E5 embedder and cross-encoder rerankers), checksums, and recommended variant for "
                "the active hardware provider. Safe on bare wheels without [kb]."
            ),
            "annotations": _annotations(
                "Inspect Local ONNX Model Hub Status",
                read_only=True,
                destructive=False,
                idempotent=True,
                open_world=False,
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "verify_checksums": {
                        "type": "boolean",
                        "default": False,
                        "description": "Recompute streaming SHA-256 across installed files when true.",
                    },
                    "model_id": {
                        "type": "string",
                        "description": "Optional catalog model ID filter.",
                    },
                },
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "models_dir": {"type": "string"},
                    "offline_mode": {"type": "boolean"},
                    "active_provider": {"type": "string"},
                    "recommended_variant": {"type": "string"},
                    "embedding_backend": {"type": "string"},
                    "reranker_backend": {"type": "string"},
                    "reranker_available": {"type": "boolean"},
                    "session_loaded": {"type": "boolean"},
                    "onnxruntime_package_conflict": {"type": "boolean"},
                    "tokenizers_installed": {"type": "boolean"},
                    "models": {"type": "array", "items": {"type": "object"}},
                    "coverage": {
                        "type": "object",
                        "properties": {
                            "completeness": {"type": "string"},
                            "checksum_mode": {"type": "string"},
                            "models_checked": {"type": "integer"},
                        },
                        "required": [
                            "completeness",
                            "checksum_mode",
                            "models_checked",
                        ],
                        "additionalProperties": True,
                    },
                    "residual_unknowns": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "_meta": PROVENANCE_META_SCHEMA,
                },
                "required": [
                    "models_dir",
                    "offline_mode",
                    "active_provider",
                    "recommended_variant",
                    "embedding_backend",
                    "reranker_backend",
                    "reranker_available",
                    "session_loaded",
                    "onnxruntime_package_conflict",
                    "tokenizers_installed",
                    "models",
                    "coverage",
                    "residual_unknowns",
                    "_meta",
                ],
                "additionalProperties": True,
            },
        },
    ]

    if include_task_execution:
        for tool in tools:
            if tool["name"] in ASYNC_CAPABLE_TOOLS:
                tool["execution"] = {"taskSupport": "optional"}
    return tools


TOOL_NAMES: frozenset[str] = frozenset(t["name"] for t in get_tool_definitions())
