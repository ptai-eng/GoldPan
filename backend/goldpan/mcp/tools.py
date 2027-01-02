"""Migrated handlers for the 9 legacy GoldPan MCP tools with dual-emit & roots integration (Tier 2)."""

import base64
import contextlib
import hashlib
import json
import os
import re
import tempfile
import unicodedata
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.exceptions import PromptInjectionBlockedError
from ..core.schemas import FirewallReport
from ..firewall.context_firewall import (
    AgentContextFirewall,
    build_provenance_meta,
    spotlight_untrusted_content,
)
from ..kb.workspaces import (
    DEFAULT_WORKSPACE,
    normalize_workspace,
    resolve_workspace_kb_dir,
)
from .disclosure import DocumentHandleCache
from .helpers import (
    ProgressCallback,
    _aggregate_firewall_reports,
    _approx_tokens,
    _build_pipeline,
    _firewall_metadata_fields,
    _firewall_report_from_metadata,
    _is_url,
    _validate_firewall_mode,
    call_chroma_ws,
    is_real_chroma_manager,
)
from .protocol import RequestCancelledError
from .roots import WorkspaceRootsGuard, is_path_within_dir
from .schemas import build_tool_result


def _save_physical_kb_file(
    kb_dir: str, doc_id: str, source_name: str, markdown: str
) -> str:
    safe_stem = (
        re.sub(r'[\\/*?:"<>|]', "", os.path.basename(source_name))[:50] or "document"
    )
    safe_filename = f"{safe_stem}_{doc_id[:8]}.md"
    physical_path = os.path.join(kb_dir, safe_filename)
    os.makedirs(kb_dir, exist_ok=True)
    with open(physical_path, "w", encoding="utf-8") as f:
        f.write(markdown)
    return physical_path


def _encode_kb_cursor(offset: int) -> str:
    raw = json.dumps({"v": 1, "off": offset}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_kb_cursor(token: str) -> int:
    if not isinstance(token, str) or not token.strip():
        raise ValueError("Invalid 'cursor': must be a non-empty string.")
    padded = token.strip() + "=" * (-len(token.strip()) % 4)
    try:
        data = json.loads(
            base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        )
    except Exception as exc:
        raise ValueError(f"Malformed KB list cursor: {exc}") from exc
    if not isinstance(data, dict) or data.get("v") != 1:
        raise ValueError("Invalid KB list cursor version.")
    off = data.get("off")
    if not isinstance(off, int) or isinstance(off, bool) or off < 0:
        raise ValueError("Invalid KB list cursor offset.")
    return off


def handle_extract(
    arguments: dict[str, Any],
    *,
    kb_dir: str,
    api_key: str | None,
    get_chroma: Callable[[], Any],
    roots_guard: WorkspaceRootsGuard,
    doc_cache: DocumentHandleCache,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    source = str(arguments.get("source", "")).strip()
    if not source or "\x00" in source:
        raise ValueError("Invalid 'source' parameter.")

    advisory_warnings: list[str] = []
    if not _is_url(source):
        resolved_path, advisory_warnings = roots_guard.validate_path(source)
        source = str(resolved_path)
        if not os.path.exists(source):
            raise FileNotFoundError(f"Source file not found: {source}")

    detail = arguments.get("detail", "summary")
    max_chars = int(arguments.get("max_chars", 4000))
    ingest_to_kb = bool(arguments.get("ingest_to_kb", False))
    use_pw = bool(arguments.get("use_playwright_fallback", True))
    firewall_mode = _validate_firewall_mode(arguments.get("firewall_mode", "sanitize"))
    spotlight = bool(arguments.get("spotlight", False))
    enable_ocr = bool(arguments.get("enable_ocr", True))

    pipeline = _build_pipeline(
        source,
        api_key=api_key,
        use_playwright_fallback=use_pw,
        firewall_mode=firewall_mode,
        enable_ocr=enable_ocr,
        progress_callback=progress_callback,
    )
    result = pipeline.process(source)
    full_text = result.text
    total_chars = len(full_text)
    fw_report = result.firewall or FirewallReport(mode=firewall_mode)

    residual_unknowns: list[str] = list(advisory_warnings)
    router_mode = result.stats.get("router_mode", "local_heuristic")
    if router_mode == "local_heuristic":
        residual_unknowns.append(
            "SemanticRouterFilter executed in local_heuristic mode (no GEMINI_API_KEY configured or document < 1000 chars)."
        )
    ocr_stats = result.stats.get("ocr")
    if (
        not _is_url(source)
        and os.path.splitext(source)[1].lower() in [".jpg", ".jpeg", ".png", ".webp"]
        and not api_key
    ):
        ocr_backend = ocr_stats.get("backend") if isinstance(ocr_stats, dict) else None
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
        from ..kb.ids import compute_document_id

        workspace = normalize_workspace(arguments.get("workspace"))
        ws_kb_dir = str(resolve_workspace_kb_dir(kb_dir, workspace))
        chroma = get_chroma()
        title = result.doc_info.title or os.path.basename(source)
        doc_id = compute_document_id(full_text, source)
        physical_path = _save_physical_kb_file(ws_kb_dir, doc_id, source, full_text)
        meta = {
            "document_id": doc_id,
            "title": title,
            "source_url": result.doc_info.source_url,
            "file_path": result.doc_info.file_path,
            "physical_file": physical_path,
            **_firewall_metadata_fields(fw_report),
        }
        emb_mode = call_chroma_ws(
            chroma,
            "ingest_document",
            document_id=doc_id,
            text=full_text,
            metadata=meta,
            api_key=api_key,
            workspace=workspace,
        )
        doc_cache.invalidate_kb(doc_id, workspace=workspace)
        ingested_info = {
            "document_id": doc_id,
            "workspace": workspace,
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
            if (truncated or router_mode == "local_heuristic" or advisory_warnings)
            else "complete",
            "router_mode": router_mode,
            "total_chars": total_chars,
            "returned_chars": len(output_text),
        },
        "residual_unknowns": residual_unknowns,
        "_meta": meta_obj,
    }
    return build_tool_result(payload, meta=meta_obj)


def handle_kb_ingest(
    arguments: dict[str, Any],
    *,
    kb_dir: str,
    api_key: str | None,
    get_chroma: Callable[[], Any],
    doc_cache: DocumentHandleCache,
) -> dict[str, Any]:
    markdown = str(arguments.get("markdown", "")).strip()
    title = str(arguments.get("title", "Untitled Document")).strip()
    source = str(arguments.get("source", title)).strip()
    prefer_local = bool(arguments.get("prefer_local", True))
    firewall_mode = _validate_firewall_mode(arguments.get("firewall_mode", "sanitize"))
    workspace = normalize_workspace(arguments.get("workspace"))
    if not markdown:
        raise ValueError("'markdown' cannot be empty.")

    clean_markdown, fw_report = AgentContextFirewall(mode=firewall_mode).process_text(
        markdown
    )
    from ..kb.ids import compute_document_id

    ws_kb_dir = str(resolve_workspace_kb_dir(kb_dir, workspace))
    doc_id = compute_document_id(clean_markdown, source)
    physical_path = _save_physical_kb_file(ws_kb_dir, doc_id, source, clean_markdown)
    meta = {
        "document_id": doc_id,
        "title": title,
        "source_url": source if _is_url(source) else None,
        "file_path": None if _is_url(source) else source,
        "physical_file": physical_path,
        **_firewall_metadata_fields(fw_report),
    }
    chroma = get_chroma()
    emb_mode, chunks_count = call_chroma_ws(
        chroma,
        "ingest_document_with_count",
        document_id=doc_id,
        text=clean_markdown,
        metadata=meta,
        api_key=api_key,
        prefer_local=prefer_local,
        workspace=workspace,
    )
    doc_cache.invalidate_kb(doc_id, workspace=workspace)
    meta_obj = build_provenance_meta(fw_report, source=source)

    payload = {
        "status": "success",
        "workspace": workspace,
        "document_id": doc_id,
        "title": title,
        "embedding_mode": emb_mode,
        "chunks_indexed": chunks_count,
        "physical_file": physical_path,
        "firewall": fw_report.model_dump(),
        "coverage": {
            "completeness": "complete",
            "workspace": workspace,
            "embedding_mode": emb_mode,
            "chunks_indexed": chunks_count,
        },
        "residual_unknowns": [],
        "_meta": meta_obj,
    }
    return build_tool_result(payload, meta=meta_obj)


def _get_collection_counts_safe(chroma: Any, workspace: str) -> dict[str, int]:
    if is_real_chroma_manager(chroma) or hasattr(chroma, "get_collection_counts"):
        return dict(
            call_chroma_ws(chroma, "get_collection_counts", workspace=workspace)
        )
    if workspace != DEFAULT_WORKSPACE:
        raise TypeError(
            f"{type(chroma).__name__} does not implement get_collection_counts for workspace={workspace!r}."
        )
    return {
        "local_chunks": chroma.local_collection.count()
        if getattr(chroma, "local_collection", None) is not None
        else 0,
        "gemini_chunks": chroma.gemini_collection.count()
        if getattr(chroma, "gemini_collection", None) is not None
        else 0,
        "fts5_chunks": chroma.fts_index.count()
        if getattr(chroma, "fts_index", None) is not None
        else 0,
    }


def _list_workspaces_safe(chroma: Any) -> list[str]:
    if is_real_chroma_manager(chroma):
        return list(chroma.list_workspaces())
    fn = getattr(chroma, "list_workspaces", None)
    if callable(fn):
        return list(fn())
    return [DEFAULT_WORKSPACE]


def handle_kb_search(
    arguments: dict[str, Any],
    *,
    api_key: str | None,
    get_chroma: Callable[[], Any],
) -> dict[str, Any]:
    query = str(arguments.get("query", "")).strip()
    if not query:
        raise ValueError("'query' is required.")
    n_results = int(arguments.get("n_results", 4))
    detail = arguments.get("detail", "summary")
    spotlight = bool(arguments.get("spotlight", False))
    workspace = normalize_workspace(arguments.get("workspace"))
    rerank = bool(arguments.get("rerank", False))

    filters_raw: dict[str, str] = {}
    for key in ("document_id", "source", "loai_van_ban", "so_hieu"):
        val = arguments.get(key)
        if val is not None and str(val).strip():
            filters_raw[key] = str(val).strip()

    chroma = get_chroma()
    is_real = is_real_chroma_manager(chroma)
    diagnostics: dict[str, Any] = {}
    if is_real or hasattr(chroma, "search_with_diagnostics"):
        hits, diagnostics = call_chroma_ws(
            chroma,
            "search_with_diagnostics",
            query,
            n_results=n_results,
            api_key=api_key,
            filters=filters_raw or None,
            workspace=workspace,
            rerank=rerank,
            rerank_top_n=20,
        )
    else:
        search_kwargs: dict[str, Any] = {
            "n_results": n_results,
            "api_key": api_key,
            "filters": filters_raw or None,
        }
        hits = call_chroma_ws(
            chroma, "search_with_citations", query, workspace=workspace, **search_kwargs
        )

    counts = diagnostics.get("collection_counts") or _get_collection_counts_safe(
        chroma, workspace
    )
    residual_unknowns: list[str] = []
    if not api_key and int(counts.get("gemini_chunks", 0)) > 0:
        residual_unknowns.append(
            f"Cloud collection for workspace '{workspace}' contains Gemini vectors but was skipped because GEMINI_API_KEY is not set; searched local E5 ONNX + SQLite FTS5 only."
        )
    if workspace == DEFAULT_WORKSPACE and hasattr(chroma, "check_migration_status"):
        mig = chroma.check_migration_status()
        if mig.get("needs_migration"):
            residual_unknowns.append(mig["warning"])

    emb_backend = str(
        diagnostics.get("embedding_backend")
        or getattr(chroma, "local_embedding_backend", "deterministic_fallback")
    )
    if emb_backend == "deterministic_fallback" and is_real:
        residual_unknowns.append(
            "Local embedder is using deterministic_fallback instead of ONNX weights; run `goldpan models pull` for full semantic search."
        )

    mismatch = bool(diagnostics.get("index_backend_mismatch", False))
    mismatch_warn = diagnostics.get("index_backend_mismatch_warning")
    if is_real and "index_backend_mismatch" not in diagnostics:
        mismatch, mismatch_warn = chroma.detect_index_backend_mismatch(
            workspace=workspace, force_scan=False
        )
    if mismatch and mismatch_warn:
        residual_unknowns.append(str(mismatch_warn))

    reranker_applied = bool(diagnostics.get("reranker_applied", False))
    reranker_backend = str(diagnostics.get("reranker_backend") or "not_installed")
    if rerank and not reranker_applied:
        rerank_warn = diagnostics.get("reranker_warning") or (
            f"Reranker requested (rerank=True) but not applied (reranker_backend={reranker_backend}); returned Stage-1 RRF order."
        )
        residual_unknowns.append(str(rerank_warn))

    formatted_hits = []
    hit_fw_reports: list[FirewallReport] = []
    missing_fw_meta_count = 0
    for h in hits:
        text = h["text"]
        truncated = False
        if detail == "summary" and len(text) > 800:
            text = text[:800] + "..."
            truncated = True
        hit_meta = h.get("metadata") or {}
        hit_fw_rep, has_fw_meta = _firewall_report_from_metadata(hit_meta)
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
                "document_id": h.get("document_id") or hit_meta.get("document_id"),
                "chunk_index": h.get("chunk_index", hit_meta.get("chunk_index")),
                "breadcrumb": h.get("breadcrumb", hit_meta.get("breadcrumb")),
                "loai_van_ban": h.get("loai_van_ban", hit_meta.get("loai_van_ban")),
                "so_hieu": h.get("so_hieu", hit_meta.get("so_hieu")),
                "title": h["title"],
                "source": h["source"],
                "embedding_mode": h["embedding_mode"],
                "distance": round(h["distance"], 4),
                "rrf_score": h.get("rrf_score", 0.0),
                "rerank_score": h.get("rerank_score"),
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
        "workspace": workspace,
        "query": query,
        "detail": detail,
        "results_count": len(formatted_hits),
        "results": formatted_hits,
        "filters": dict(filters_raw),
        "coverage": {
            "completeness": "partial" if residual_unknowns else "complete",
            "workspace": workspace,
            "local_collection_chunks": int(counts.get("local_chunks", 0)),
            "gemini_collection_chunks": int(counts.get("gemini_chunks", 0)),
            "sqlite_fts5_chunks": int(counts.get("fts5_chunks", 0)),
            "embedding_backend": emb_backend,
            "embedding_provider": diagnostics.get("embedding_provider"),
            "embedding_variant": diagnostics.get("embedding_variant"),
            "reranker_applied": reranker_applied,
            "reranker_backend": reranker_backend,
            "filters_applied": dict(filters_raw),
        },
        "residual_unknowns": residual_unknowns,
        "_meta": meta_obj,
    }
    return build_tool_result(payload, meta=meta_obj)


def handle_kb_list(
    arguments: dict[str, Any],
    *,
    get_chroma: Callable[[], Any],
) -> dict[str, Any]:
    workspace = normalize_workspace(arguments.get("workspace"))
    chroma = get_chroma()
    docs = call_chroma_ws(chroma, "get_all_documents", workspace=workspace)
    available_workspaces = _list_workspaces_safe(chroma)
    counts = _get_collection_counts_safe(chroma, workspace)
    total_docs = len(docs)

    raw_limit = arguments.get("limit")
    raw_cursor = arguments.get("cursor")
    paginate = raw_limit is not None or raw_cursor is not None

    residual_unknowns: list[str] = []
    if not paginate:
        page_docs = docs
        eff_limit: int | None = None
        has_more = False
        next_cursor: str | None = None
    else:
        eff_limit = 20 if raw_limit is None else int(raw_limit)
        if eff_limit < 1 or eff_limit > 100:
            raise ValueError("'limit' must be between 1 and 100.")
        offset = 0 if raw_cursor is None else _decode_kb_cursor(str(raw_cursor))
        if offset >= total_docs:
            page_docs = []
            has_more = False
            next_cursor = None
        else:
            page_docs = docs[offset : offset + eff_limit]
            has_more = (offset + len(page_docs)) < total_docs
            next_cursor = (
                _encode_kb_cursor(offset + len(page_docs)) if has_more else None
            )
        if has_more:
            residual_unknowns.append(
                f"Returning {len(page_docs)}/{total_docs} KB documents; pass next_cursor to fetch remaining pages."
            )

    payload = {
        "workspace": workspace,
        "available_workspaces": available_workspaces,
        "total_documents": total_docs,
        "count": len(page_docs),
        "limit": eff_limit,
        "has_more": has_more,
        "next_cursor": next_cursor,
        "documents": page_docs,
        "coverage": {
            "completeness": "partial" if has_more else "complete",
            "workspace": workspace,
            "local_collection_chunks": int(counts.get("local_chunks", 0)),
            "gemini_collection_chunks": int(counts.get("gemini_chunks", 0)),
        },
        "residual_unknowns": residual_unknowns,
    }
    return build_tool_result(payload)


def handle_kb_delete(
    arguments: dict[str, Any],
    *,
    kb_dir: str,
    get_chroma: Callable[[], Any],
    doc_cache: DocumentHandleCache,
) -> dict[str, Any]:
    doc_id = str(arguments.get("document_id", "")).strip()
    if not doc_id:
        raise ValueError("'document_id' is required.")
    workspace = normalize_workspace(arguments.get("workspace"))
    ws_kb_dir = str(resolve_workspace_kb_dir(kb_dir, workspace))

    chroma = get_chroma()
    physical_file_deleted = False
    residual_unknowns: list[str] = []

    for doc in call_chroma_ws(chroma, "get_all_documents", workspace=workspace):
        if doc.get("id") == doc_id and doc.get("physical_file"):
            p = doc["physical_file"]
            if not is_path_within_dir(p, ws_kb_dir):
                residual_unknowns.append(
                    f"Skipped deleting physical_file outside active kb_dir for workspace '{workspace}'."
                )
            elif os.path.exists(p):
                os.remove(p)
                physical_file_deleted = True
            break

    call_chroma_ws(chroma, "delete_document", doc_id, workspace=workspace)
    doc_cache.invalidate_kb(doc_id, workspace=workspace)

    payload = {
        "status": "success",
        "workspace": workspace,
        "deleted_document_id": doc_id,
        "physical_file_deleted": physical_file_deleted,
        "residual_unknowns": residual_unknowns,
    }
    return build_tool_result(payload)


def handle_kb_audit(
    arguments: dict[str, Any] | None = None,
    *,
    get_chroma: Callable[[], Any],
) -> dict[str, Any]:
    args = arguments or {}
    workspace = normalize_workspace(args.get("workspace"))
    all_workspaces = bool(args.get("all_workspaces", False))
    chroma = get_chroma()
    if is_real_chroma_manager(chroma):
        audit_res = chroma.audit_kb(workspace=workspace, all_workspaces=all_workspaces)
    else:
        audit_res = call_chroma_ws(
            chroma, "audit_kb", workspace=workspace, all_workspaces=all_workspaces
        )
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
    return build_tool_result(payload, meta=meta_obj)


def handle_doctor(
    *,
    persist_directory: str | None = None,
    get_chroma: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Return runtime/hardware diagnostics without forcing ChromaDB initialization."""
    del get_chroma  # Intentionally unused: doctor must succeed on bare wheels without [kb].
    from ..kb.onnx_embedder import collect_doctor_diagnostics

    diag = collect_doctor_diagnostics(persist_dir=persist_directory)
    return build_tool_result(diag)


def handle_models_status(
    arguments: dict[str, Any],
    *,
    get_loaded_chroma: Callable[[], Any | None] = lambda: None,
) -> dict[str, Any]:
    """Read-only, offline-only, zero-ORT-session model hub status probe (<50 ms typical)."""
    from ..kb import model_hub
    from ..kb.onnx_embedder import (
        _detect_onnxruntime_package_conflicts,
        _probe_reranker_status,
        _tokenizers_installed,
        ort,
        select_onnx_providers,
    )

    verify_checksums = bool(arguments.get("verify_checksums", False))
    raw_model_id = arguments.get("model_id")
    model_id: str | None = None
    if raw_model_id is not None:
        if not isinstance(raw_model_id, str) or not raw_model_id.strip():
            raise ValueError("Invalid 'model_id': must be a non-empty string.")
        model_id = raw_model_id.strip()

    status = model_hub.list_models_status(
        model_id=model_id,
        verify_checksums=verify_checksums,
    )
    tok_installed = _tokenizers_installed()
    _ort_pkgs, ort_conflict, ort_conflict_warn = _detect_onnxruntime_package_conflicts()
    loaded_chroma = get_loaded_chroma()

    # Probe active provider without creating any InferenceSession.
    selection = select_onnx_providers()
    active_provider = selection.active_provider
    recommended_variant = model_hub.recommended_variant_for_provider(
        model_hub.DEFAULT_EMBEDDER_MODEL_ID, active_provider
    )
    residual_unknowns: list[str] = []
    if ort_conflict_warn:
        residual_unknowns.append(ort_conflict_warn)
    if status.get("legacy_model_cache_env"):
        residual_unknowns.append(
            "GOLDPAN_MODEL_CACHE is deprecated; migrate to GOLDPAN_MODELS_DIR."
        )

    session_loaded = False
    if loaded_chroma is not None:
        local_ef = getattr(loaded_chroma, "local_ef", None)
        if local_ef is not None:
            session_loaded = getattr(local_ef, "_ort_session", None) is not None
        emb_backend = str(
            getattr(
                loaded_chroma,
                "local_embedding_backend",
                getattr(local_ef, "embedding_backend", "deterministic_fallback"),
            )
        )
        rr = getattr(loaded_chroma, "reranker", None)
        if rr is not None and getattr(rr, "_ort_session", None) is not None:
            rr_backend = str(getattr(rr, "reranker_backend", "onnx_reranker"))
            session_loaded = True
        else:
            from pathlib import Path

            rr_backend, _rr_model, _rr_var = _probe_reranker_status(
                active_provider, Path(status["models_dir"])
            )
    else:
        from pathlib import Path

        models_path = Path(status["models_dir"])
        if ort is None:
            emb_backend = "deterministic_fallback"
            residual_unknowns.append(
                "onnxruntime is not installed; install goldpan-ai[kb] for real ONNX inference."
            )
        elif not tok_installed:
            emb_backend = "deterministic_fallback"
            residual_unknowns.append(
                "tokenizers is not installed; install goldpan-ai[kb] for real ONNX inference."
            )
        else:
            preferred = model_hub.recommended_variants_for_provider(
                model_hub.DEFAULT_EMBEDDER_MODEL_ID, active_provider
            )
            var, _files, reason = model_hub.resolve_verified_model_files(
                model_hub.DEFAULT_EMBEDDER_MODEL_ID,
                preferred,
                models_dir=models_path,
                verify_sha256=verify_checksums,
            )
            emb_backend = "onnx_model" if (var is not None and reason == "ok") else "deterministic_fallback"
            if emb_backend != "onnx_model":
                residual_unknowns.append(
                    f"Embedder weights unavailable ({reason}); run `goldpan models pull`."
                )
        rr_backend, _rr_model, _rr_var = _probe_reranker_status(
            active_provider, models_path
        )

    reranker_available = rr_backend == "onnx_reranker"
    if not reranker_available:
        residual_unknowns.append(
            "Stage-2 cross-encoder reranker not ready; run `goldpan models pull --rerank` to enable."
        )

    if not verify_checksums:
        residual_unknowns.append(
            "Lightweight manifest/size check performed; pass verify_checksums=true for full SHA-256 verification."
        )
    completeness = "partial" if residual_unknowns else "complete"

    fw_rep = FirewallReport(
        mode="audit",
        risk_score=0.0,
        is_suspicious=False,
        sanitized_count=0,
        signals=[],
    )
    meta_obj = build_provenance_meta(fw_rep, source="goldpan://models")
    payload = {
        "models_dir": status["models_dir"],
        "offline_mode": bool(status["offline_mode"]),
        "active_provider": active_provider,
        "recommended_variant": recommended_variant,
        "embedding_backend": emb_backend,
        "reranker_backend": rr_backend,
        "reranker_available": reranker_available,
        "session_loaded": session_loaded,
        "onnxruntime_package_conflict": bool(ort_conflict),
        "tokenizers_installed": tok_installed,
        "models": status["models"],
        "coverage": {
            "completeness": completeness,
            "checksum_mode": status["checksum_mode"],
            "models_checked": len(status["models"]),
        },
        "residual_unknowns": residual_unknowns,
        "_meta": meta_obj,
    }
    return build_tool_result(payload, meta=meta_obj)


def handle_ocr(
    arguments: dict[str, Any],
    *,
    get_ocr_engine: Callable[[str], Any],
    roots_guard: WorkspaceRootsGuard,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    source = str(arguments.get("source", "")).strip()
    if not source or "\x00" in source:
        raise ValueError("Invalid 'source' parameter.")

    resolved_path, advisory_warnings = roots_guard.validate_path(source)
    source = str(resolved_path)
    if not os.path.exists(source):
        raise FileNotFoundError(f"File not found: {source}")

    ext = os.path.splitext(source)[1].lower()
    dpi = int(arguments.get("dpi", 200))
    max_pages = int(arguments.get("max_pages", 25))
    if max_pages < 1 or max_pages > 200:
        raise ValueError("'max_pages' must be between 1 and 200.")
    firewall_mode = _validate_firewall_mode(arguments.get("firewall_mode", "sanitize"))
    spotlight = bool(arguments.get("spotlight", False))

    ocr_engine = get_ocr_engine(firewall_mode)
    residual_unknowns: list[str] = list(advisory_warnings)

    if ext == ".pdf":
        res = ocr_engine.extract_from_pdf(
            source,
            max_pages=max_pages,
            dpi=dpi,
            progress_callback=progress_callback,
        )
        text = res.text
        fw_rep = res.firewall_report or FirewallReport(mode=firewall_mode)
        pages_processed = len(res.pages)
        total_pages = int(getattr(res, "total_pages", 0) or pages_processed)
        truncated_pages = int(
            getattr(res, "truncated_pages", 0) or max(0, total_pages - pages_processed)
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
            if (truncated_pages > 0 or used_builtin or advisory_warnings)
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
            "completeness": "partial"
            if (used_builtin or advisory_warnings)
            else "complete",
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
    return build_tool_result(payload, meta=meta_obj)


def handle_scan_repo(
    arguments: dict[str, Any],
    *,
    roots_guard: WorkspaceRootsGuard,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    raw_target = str(arguments.get("path", ".")).strip()
    resolved_target, advisory_warnings = roots_guard.validate_path(raw_target)
    target_path = str(resolved_target)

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

    from ..scan import CodeScanner

    scanner = CodeScanner(
        root_dir=target_path,
        mode="audit",
        profile=profile,
        include_patterns=include,
        exclude_patterns=exclude,
        max_file_kb=max_file_kb,
    )
    report = scanner.scan(progress_callback=progress_callback)

    coverage_dict = report.coverage.model_dump()
    residual_unknowns = list(coverage_dict.get("residual_unknowns") or [])
    if advisory_warnings:
        residual_unknowns.extend(advisory_warnings)
        coverage_dict["completeness"] = "partial"
        coverage_dict["residual_unknowns"] = residual_unknowns

    if detail == "complete":
        export_path = os.path.join(
            tempfile.gettempdir(),
            f"goldpan_scan_report_{uuid.uuid4().hex[:8]}.json",
        )
        with open(export_path, "w", encoding="utf-8") as f:
            f.write(report.to_json())
        payload: dict[str, Any] = {
            "detail": "complete",
            "summary": f"Complete scan exported to {export_path}",
            "profile": profile,
            "files_scanned": report.files_scanned,
            "is_suspicious": bool(report.is_suspicious),
            "findings_count": len(report.findings),
            "coverage": coverage_dict,
            "export_file": export_path,
        }
    else:
        base_payload: dict[str, Any] = {
            "detail": "summary",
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
        approx_tokens = _approx_tokens(json.dumps(base_payload, ensure_ascii=False))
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
    return build_tool_result(payload, meta=prov_meta)


def prevalidate_tool_roots(
    tool_name: str,
    arguments: dict[str, Any],
    roots_guard: WorkspaceRootsGuard,
) -> None:
    """Synchronously validate workspace roots before enqueueing async execution."""
    if tool_name == "goldpan_ocr":
        source = str(arguments.get("source", "")).strip()
        if not source or "\x00" in source:
            raise ValueError("Invalid 'source' parameter.")
        roots_guard.validate_path(source)
    elif tool_name == "goldpan_scan_repo":
        target = str(arguments.get("path", ".")).strip()
        roots_guard.validate_path(target)
    elif tool_name == "goldpan_kb_ingest_dir":
        target = str(arguments.get("path", "")).strip()
        if not target or "\x00" in target:
            raise ValueError("Invalid 'path' parameter.")
        roots_guard.validate_path(target)


def handle_task_status(
    arguments: dict[str, Any],
    *,
    task_manager: Any,
    owner_scope: str = "default",
) -> dict[str, Any]:
    task_id = str(arguments.get("task_id", "")).strip()
    if not task_id:
        raise ValueError("'task_id' is required.")
    include_result = bool(arguments.get("include_result", True))
    task = task_manager.get_task(task_id, owner_scope=owner_scope)
    return build_tool_result(
        task_manager.to_status_payload(task, include_result=include_result)
    )


def handle_task_cancel(
    arguments: dict[str, Any],
    *,
    task_manager: Any,
    owner_scope: str = "default",
) -> dict[str, Any]:
    task_id = str(arguments.get("task_id", "")).strip()
    if not task_id:
        raise ValueError("'task_id' is required.")
    task = task_manager.cancel_task(task_id, owner_scope=owner_scope)
    return build_tool_result(
        {
            "task_id": task["task_id"],
            "tool_name": task["tool_name"],
            "status": task["status"],
            "cancel_requested": task["cancel_requested"],
            "updated_at": task["updated_at"],
        }
    )


_DEFAULT_INGEST_BINARY_EXTS = frozenset({".pdf", ".docx"})
_OCR_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_MAX_FAILED_FILES_REPORTED = 50
_MAX_SKIPPED_FILES_REPORTED = 200
_MAX_PRUNED_FILES_REPORTED = 200


def _canonical_sync_root(path: Path) -> tuple[str, str]:
    real = os.path.realpath(str(path))
    norm = unicodedata.normalize("NFC", os.path.normcase(real)).replace("\\", "/")
    norm = norm.rstrip("/")
    if not norm:
        norm = "/"
    elif len(norm) == 2 and norm[1] == ":":
        norm = f"{norm}/"
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]
    return norm, digest


def _normalize_rel_key(rel_posix: str) -> str:
    nfc = unicodedata.normalize("NFC", rel_posix)
    return nfc.lower() if os.name == "nt" else nfc


def _stream_file_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _atomic_delete_unreferenced(
    chroma: Any, document_id: str, workspace: str
) -> tuple[bool, list[str]]:
    if is_real_chroma_manager(chroma) or hasattr(
        chroma, "delete_document_if_unreferenced"
    ):
        deleted, phys = call_chroma_ws(
            chroma,
            "delete_document_if_unreferenced",
            document_id,
            workspace=workspace,
        )
        return bool(deleted), list(phys or [])
    return False, []


def _unlink_safe_physical_files(
    paths: list[str],
    ws_kb_dir: str,
    *,
    exclude_path: str | None = None,
) -> None:
    exclude_real = os.path.realpath(exclude_path) if exclude_path else None
    for p in paths:
        if not p:
            continue
        if exclude_real and os.path.realpath(p) == exclude_real:
            continue
        if is_path_within_dir(p, ws_kb_dir) and os.path.exists(p):
            with contextlib.suppress(OSError):
                os.remove(p)


def handle_kb_ingest_dir(
    arguments: dict[str, Any],
    *,
    kb_dir: str,
    api_key: str | None,
    get_chroma: Callable[[], Any],
    doc_cache: DocumentHandleCache,
    roots_guard: WorkspaceRootsGuard,
    get_ocr_engine: Callable[[str], Any],
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Walk a local directory, sanitize via firewall, incrementally hash-diff sync, and prune safe orphans."""
    del get_ocr_engine  # OCR runs through MarkItDownExtractor when enable_ocr=True.
    raw_path = str(arguments.get("path", "")).strip()
    if not raw_path or "\x00" in raw_path:
        raise ValueError("Invalid 'path' parameter.")

    workspace = normalize_workspace(arguments.get("workspace"))
    incremental = bool(arguments.get("incremental", True))
    prune_orphans = bool(arguments.get("prune_orphans", True))
    ws_kb_dir = str(resolve_workspace_kb_dir(kb_dir, workspace))

    resolved_dir, advisory_warnings = roots_guard.validate_path(raw_path)
    if not resolved_dir.exists() or not resolved_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {resolved_dir}")

    include = arguments.get("include")
    exclude = arguments.get("exclude")
    max_file_kb = int(arguments.get("max_file_kb", 2048))
    if max_file_kb < 1:
        raise ValueError("'max_file_kb' must be >= 1.")
    max_files = int(arguments.get("max_files", 200))
    if max_files < 1 or max_files > 2000:
        raise ValueError("'max_files' must be between 1 and 2000.")
    firewall_mode = _validate_firewall_mode(arguments.get("firewall_mode", "sanitize"))
    enable_ocr = bool(arguments.get("enable_ocr", False))
    prefer_local = bool(arguments.get("prefer_local", True))

    allowed_binary = (
        _DEFAULT_INGEST_BINARY_EXTS | _OCR_IMAGE_EXTS
        if enable_ocr
        else _DEFAULT_INGEST_BINARY_EXTS
    )
    from ..kb.ids import compute_document_id
    from ..scan.walker import RepoWalker, is_binary_file

    walker = RepoWalker(
        root_dir=resolved_dir,
        include_patterns=include,
        exclude_patterns=exclude,
        max_file_kb=max_file_kb,
        allowed_binary_extensions=allowed_binary,
    )
    check_cancelled = getattr(progress_callback, "check_cancelled", None)

    # Initialize Chroma BEFORE walking so empty directories can prune orphans and acquire sync lock.
    chroma = get_chroma()
    is_real = is_real_chroma_manager(chroma)
    _, sync_root_hash = _canonical_sync_root(resolved_dir)

    if is_real:
        sync_lock_cm: Any = chroma.acquire_sync_lock(
            workspace, sync_root_hash, check_cancelled=check_cancelled
        )
    else:
        lock_fn = getattr(chroma, "acquire_sync_lock", None)
        sync_lock_cm = (
            lock_fn(workspace, sync_root_hash, check_cancelled=check_cancelled)
            if callable(lock_fn)
            else contextlib.nullcontext()
        )

    files_ingested = 0
    files_added = 0
    files_updated = 0
    files_unchanged = 0
    files_pruned = 0
    pruned_files: list[str] = []
    chunks_indexed = 0
    skipped_files: list[dict[str, str]] = []
    skipped_total = 0
    failed_files: list[dict[str, str]] = []
    failed_total = 0
    fw_reports: list[FirewallReport] = []
    residual_unknowns: list[str] = list(advisory_warnings)
    walker_skipped = 0
    walker_unknowns: list[str] = []
    cap_hit = False
    cancelled = False
    processed_count = 0
    seen_keys: set[str] = set()

    def _record_skip(rel_posix: str, reason: str) -> None:
        nonlocal skipped_total
        skipped_total += 1
        if len(skipped_files) < _MAX_SKIPPED_FILES_REPORTED:
            skipped_files.append({"path": rel_posix, "reason": reason})

    def _record_fail(rel_posix: str, err: str) -> None:
        nonlocal failed_total
        failed_total += 1
        if len(failed_files) < _MAX_FAILED_FILES_REPORTED:
            failed_files.append({"path": rel_posix, "error": err})

    with sync_lock_cm:
        fts_index = getattr(chroma, "fts_index", None)
        manifest_supported = fts_index is not None and hasattr(
            fts_index, "get_sync_manifest"
        )
        manifest_map: dict[str, dict[str, Any]] = (
            fts_index.get_sync_manifest(workspace, sync_root_hash)
            if manifest_supported
            else {}
        )
        if is_real or hasattr(chroma, "get_all_documents"):
            existing_doc_ids: set[str] = {
                str(d["id"])
                for d in call_chroma_ws(
                    chroma, "get_all_documents", workspace=workspace
                )
                if d.get("id")
            }
        else:
            existing_doc_ids = set()

        embedding_backend = str(
            getattr(chroma, "local_embedding_backend", "deterministic_fallback")
        )
        sync_options = f"{firewall_mode}|{int(enable_ocr)}|{int(prefer_local)}"
        desired_target = (
            "gemini_api"
            if (api_key and not prefer_local)
            else f"local_onnx:{embedding_backend}"
        )
        desired_options_hash = hashlib.sha256(
            f"{sync_options}|{desired_target}".encode()
        ).hexdigest()[:16]

        gen = walker.walk()
        while True:
            try:
                full_path, rel_posix = next(gen)
            except StopIteration as stop:
                if stop.value:
                    walker_skipped, walker_unknowns = stop.value
                break

            try:
                if callable(check_cancelled):
                    check_cancelled()
            except RequestCancelledError:
                cancelled = True
                residual_unknowns.append(
                    "Sync cancelled mid-run; committed files retained and orphan pruning skipped."
                )
                raise

            if processed_count >= max_files:
                cap_hit = True
                residual_unknowns.append(
                    f"Stopped after max_files={max_files}; remaining files were not ingested and orphan pruning was skipped."
                )
                break
            processed_count += 1

            rel_key = _normalize_rel_key(rel_posix)
            prev_entry = manifest_map.get(rel_key)
            try:
                if not is_path_within_dir(full_path, resolved_dir):
                    _record_skip(rel_posix, "OUTSIDE_ROOT_DIR")
                    if prev_entry is not None:
                        seen_keys.add(rel_key)
                    continue
                validated_file, file_adv = roots_guard.validate_path(full_path)
                if file_adv:
                    residual_unknowns.extend(file_adv)
                file_str = str(validated_file)
                ext = os.path.splitext(file_str)[1].lower()
                content_sha256 = _stream_file_sha256(file_str)

                if (
                    incremental
                    and prev_entry is not None
                    and prev_entry.get("content_sha256") == content_sha256
                    and prev_entry.get("options_hash") == desired_options_hash
                    and str(prev_entry.get("document_id")) in existing_doc_ids
                ):
                    files_unchanged += 1
                    seen_keys.add(rel_key)
                    continue

                pipeline = _build_pipeline(
                    file_str,
                    api_key=api_key,
                    use_playwright_fallback=False,
                    firewall_mode=firewall_mode,
                    enable_ocr=enable_ocr,
                    progress_callback=None,
                )
                # Check raw extracted text BEFORE formatter adds '# <filename>' headings.
                if ext == ".pdf" and not enable_ocr:
                    raw_check = pipeline.extractor.extract(file_str)
                    if not (raw_check.text or "").strip():
                        if prev_entry is not None and manifest_supported:
                            old_doc_id = str(prev_entry["document_id"])
                            fts_index.delete_sync_entries(
                                workspace, sync_root_hash, [rel_key]
                            )
                            deleted, old_phys = _atomic_delete_unreferenced(
                                chroma, old_doc_id, workspace
                            )
                            if deleted:
                                _unlink_safe_physical_files(old_phys, ws_kb_dir)
                                existing_doc_ids.discard(old_doc_id)
                                doc_cache.invalidate_kb(old_doc_id, workspace=workspace)
                        seen_keys.add(rel_key)
                        _record_skip(rel_posix, "NO_TEXT_LAYER")
                        continue
                result = pipeline.process(file_str)
                full_text = result.text or ""
                if not full_text.strip():
                    if prev_entry is not None and manifest_supported:
                        old_doc_id = str(prev_entry["document_id"])
                        fts_index.delete_sync_entries(
                            workspace, sync_root_hash, [rel_key]
                        )
                        deleted, old_phys = _atomic_delete_unreferenced(
                            chroma, old_doc_id, workspace
                        )
                        if deleted:
                            _unlink_safe_physical_files(old_phys, ws_kb_dir)
                            existing_doc_ids.discard(old_doc_id)
                            doc_cache.invalidate_kb(old_doc_id, workspace=workspace)
                    seen_keys.add(rel_key)
                    if ext == ".pdf" and not enable_ocr:
                        _record_skip(rel_posix, "NO_TEXT_LAYER")
                    else:
                        _record_skip(rel_posix, "EMPTY_CONTENT")
                    continue

                fw_rep = result.firewall or FirewallReport(mode=firewall_mode)
                fw_reports.append(fw_rep)

                title = result.doc_info.title or os.path.basename(file_str)
                new_doc_id = compute_document_id(full_text, file_str)
                physical_path = _save_physical_kb_file(
                    ws_kb_dir, new_doc_id, file_str, full_text
                )
                meta = {
                    "document_id": new_doc_id,
                    "title": title,
                    "source_url": None,
                    "file_path": file_str,
                    "relative_path": rel_posix,
                    "physical_file": physical_path,
                    **_firewall_metadata_fields(fw_rep),
                }
                # Step 1: Ingest-before-delete for rollback safety.
                actual_mode, added_chunks = call_chroma_ws(
                    chroma,
                    "ingest_document_with_count",
                    document_id=new_doc_id,
                    text=full_text,
                    metadata=meta,
                    api_key=api_key,
                    prefer_local=prefer_local,
                    workspace=workspace,
                )
                doc_cache.invalidate_kb(new_doc_id, workspace=workspace)
                existing_doc_ids.add(new_doc_id)

                # Step 2: Store actual_mode hash so Gemini-fallback auto-retries next sync.
                actual_target = (
                    "gemini_api"
                    if actual_mode == "gemini_api"
                    else f"local_onnx:{embedding_backend}"
                )
                stored_options_hash = hashlib.sha256(
                    f"{sync_options}|{actual_target}".encode()
                ).hexdigest()[:16]
                if manifest_supported:
                    fts_index.upsert_sync_entry(
                        workspace=workspace,
                        sync_root_hash=sync_root_hash,
                        sync_root_path=str(resolved_dir),
                        rel_key=rel_key,
                        rel_posix=rel_posix,
                        content_sha256=content_sha256,
                        sync_options=sync_options,
                        options_hash=stored_options_hash,
                        document_id=new_doc_id,
                        physical_file=physical_path,
                        chunk_count=int(added_chunks),
                        updated_at=datetime.now(UTC).isoformat(),
                    )

                # Step 3: Clean up previous doc_id atomically only after new commit succeeded.
                if prev_entry is not None:
                    files_updated += 1
                    old_doc_id = str(prev_entry["document_id"])
                    if old_doc_id != new_doc_id:
                        deleted, old_phys = _atomic_delete_unreferenced(
                            chroma, old_doc_id, workspace
                        )
                        if deleted:
                            _unlink_safe_physical_files(
                                old_phys,
                                ws_kb_dir,
                                exclude_path=physical_path,
                            )
                            existing_doc_ids.discard(old_doc_id)
                            doc_cache.invalidate_kb(old_doc_id, workspace=workspace)
                else:
                    files_added += 1

                seen_keys.add(rel_key)
                files_ingested += 1
                chunks_indexed += int(added_chunks)
            except PromptInjectionBlockedError as blocked:
                if prev_entry is not None:
                    seen_keys.add(rel_key)
                _record_fail(rel_posix, f"PROMPT_INJECTION_BLOCKED: {blocked}")
            except Exception as exc:
                if prev_entry is not None:
                    seen_keys.add(rel_key)
                _record_fail(rel_posix, str(exc))

            if progress_callback is not None:
                progress_callback(
                    float(processed_count),
                    float(max_files) if cap_hit else None,
                    f"Processed {processed_count} file(s): {rel_posix}",
                )

        # Global + per-entry orphan pruning guards
        walk_errors = int(getattr(walker, "walk_errors", 0))
        has_walk_err_msg = any(
            u.startswith(("Unreadable", "Permission", "Walk error"))
            for u in walker_unknowns
        )
        unreadable_walk = (
            walk_errors > 0
            or has_walk_err_msg
            or (not hasattr(walker, "walk_errors") and walker_skipped > 0)
        )
        if manifest_supported and manifest_map:
            if not prune_orphans or cap_hit or cancelled:
                pass
            elif unreadable_walk:
                residual_unknowns.append(
                    "Orphan pruning skipped because directory walk encountered unreadable entries or errors."
                )
            elif failed_files:
                residual_unknowns.append(
                    f"Orphan pruning skipped because {len(failed_files)} file(s) failed to ingest."
                )
            elif not resolved_dir.exists():
                residual_unknowns.append(
                    "Orphan pruning skipped because sync root directory is missing or unmounted."
                )
            else:
                for rk, entry in list(manifest_map.items()):
                    if rk in seen_keys:
                        continue
                    entry_rel = str(entry.get("rel_posix") or rk)
                    if walker.user_include_spec and not walker.user_include_spec.match_file(
                        entry_rel
                    ):
                        residual_unknowns.append(
                            f"Preserved indexed file not matching include filter: {entry_rel}"
                        )
                        continue
                    if walker.user_exclude_spec and walker.user_exclude_spec.match_file(
                        entry_rel
                    ):
                        residual_unknowns.append(
                            f"Preserved indexed file matching exclude filter: {entry_rel}"
                        )
                        continue

                    candidate_path = resolved_dir / entry_rel
                    if not is_path_within_dir(candidate_path, resolved_dir):
                        residual_unknowns.append(
                            f"Preserved indexed file outside sync root: {entry_rel}"
                        )
                        continue
                    if candidate_path.exists():
                        ext_c = candidate_path.suffix.lower()
                        try:
                            st_size = candidate_path.stat().st_size
                        except OSError:
                            residual_unknowns.append(
                                f"Preserved indexed file with unreadable stat: {entry_rel}"
                            )
                            continue
                        if st_size > max_file_kb * 1024:
                            residual_unknowns.append(
                                f"Preserved indexed file exceeding max_file_kb={max_file_kb}: {entry_rel}"
                            )
                            continue
                        if not enable_ocr and ext_c in _OCR_IMAGE_EXTS:
                            residual_unknowns.append(
                                f"Preserved indexed image while enable_ocr=False: {entry_rel}"
                            )
                            continue
                        if ext_c not in allowed_binary and is_binary_file(candidate_path):
                            residual_unknowns.append(
                                f"Preserved indexed binary file skipped under current filter: {entry_rel}"
                            )
                            continue

                    fts_index.delete_sync_entries(workspace, sync_root_hash, [rk])
                    orphan_doc_id = str(entry["document_id"])
                    deleted, orphan_phys = _atomic_delete_unreferenced(
                        chroma, orphan_doc_id, workspace
                    )
                    if deleted:
                        _unlink_safe_physical_files(orphan_phys, ws_kb_dir)
                        existing_doc_ids.discard(orphan_doc_id)
                        doc_cache.invalidate_kb(orphan_doc_id, workspace=workspace)
                    files_pruned += 1
                    if len(pruned_files) < _MAX_PRUNED_FILES_REPORTED:
                        pruned_files.append(entry_rel)

    if walker_unknowns:
        residual_unknowns.extend(walker_unknowns[:20])
    if failed_total > _MAX_FAILED_FILES_REPORTED:
        residual_unknowns.append(
            f"failed_files truncated to {_MAX_FAILED_FILES_REPORTED}/{failed_total} entries."
        )
    if skipped_total > _MAX_SKIPPED_FILES_REPORTED:
        residual_unknowns.append(
            f"skipped_files truncated to {_MAX_SKIPPED_FILES_REPORTED}/{skipped_total} entries."
        )

    agg_fw = _aggregate_firewall_reports(fw_reports, default_mode=firewall_mode)
    meta_obj = build_provenance_meta(agg_fw, source=str(resolved_dir))
    meta_obj["provenance"]["tool"] = "goldpan_kb_ingest_dir"
    completeness = (
        "partial"
        if (
            residual_unknowns
            or failed_total > 0
            or walker_skipped > 0
            or cap_hit
            or any(s["reason"] == "NO_TEXT_LAYER" for s in skipped_files)
        )
        else "complete"
    )
    payload = {
        "workspace": workspace,
        "incremental": incremental,
        "path": str(resolved_dir),
        "files_ingested": files_ingested,
        "files_added": files_added,
        "files_updated": files_updated,
        "files_unchanged": files_unchanged,
        "files_pruned": files_pruned,
        "pruned_files": pruned_files,
        "chunks_indexed": chunks_indexed,
        "skipped_files": skipped_files,
        "failed_files": failed_files,
        "firewall": agg_fw.model_dump(),
        "coverage": {
            "completeness": completeness,
            "workspace": workspace,
            "incremental": incremental,
            "files_ingested": files_ingested,
            "files_added": files_added,
            "files_updated": files_updated,
            "files_unchanged": files_unchanged,
            "files_pruned": files_pruned,
            "files_skipped": skipped_total,
            "files_failed": failed_total,
            "walker_skipped": walker_skipped,
            "chunks_indexed": chunks_indexed,
        },
        "residual_unknowns": residual_unknowns,
        "_meta": meta_obj,
    }
    return build_tool_result(payload, meta=meta_obj)
