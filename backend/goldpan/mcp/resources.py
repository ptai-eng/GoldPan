"""MCP resources and RFC 6570 resource templates with strict traversal defense (Tier 2)."""

import json
import os
import re
from collections.abc import Callable
from typing import Any

from ..core.schemas import FirewallReport
from ..firewall.context_firewall import AgentContextFirewall, build_provenance_meta
from ..kb.workspaces import DEFAULT_WORKSPACE, resolve_workspace_kb_dir
from .disclosure import DocumentHandleCache, _collect_kb_chunks, load_document
from .helpers import (
    ResourceNotFoundError,
    _aggregate_firewall_reports,
    _firewall_report_from_metadata,
    call_chroma_ws,
    is_real_chroma_manager,
    parse_goldpan_uri,
)
from .roots import WorkspaceRootsGuard, is_path_within_dir

RESOURCE_TEMPLATES: list[dict[str, Any]] = [
    {
        "uriTemplate": "goldpan://kb/{doc_id}",
        "name": "Knowledge Base Document",
        "description": "Full cleaned Markdown content of an indexed Knowledge Base document (default workspace) with firewall provenance.",
        "mimeType": "text/markdown",
    },
    {
        "uriTemplate": "goldpan://kb/{doc_id}/outline",
        "name": "Knowledge Base Document Outline",
        "description": "Cached structural outline, section_ids, legal metadata, and chunk count for a default-workspace KB document.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "goldpan://kb/{doc_id}/chunk/{index}",
        "name": "Knowledge Base Chunk",
        "description": "O(1) lookup of a single indexed chunk by 0-based index (default workspace) with breadcrumb and firewall provenance.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "goldpan://kb/{workspace}/{doc_id}",
        "name": "Workspace Knowledge Base Document",
        "description": "Full cleaned Markdown content of an indexed KB document scoped to a named workspace.",
        "mimeType": "text/markdown",
    },
    {
        "uriTemplate": "goldpan://kb/{workspace}/{doc_id}/outline",
        "name": "Workspace Knowledge Base Document Outline",
        "description": "Cached structural outline, section_ids, legal metadata, and chunk count for a workspace-scoped KB document.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "goldpan://kb/{workspace}/{doc_id}/chunk/{index}",
        "name": "Workspace Knowledge Base Chunk",
        "description": "O(1) lookup of a single indexed chunk by 0-based index within a named workspace.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "goldpan://doctor/status",
        "name": "GoldPan Doctor Status",
        "description": "Hardware execution provider diagnostics, SQLite FTS5 status, and ChromaDB collection health.",
        "mimeType": "application/json",
    },
]


def get_resource_templates() -> list[dict[str, Any]]:
    """Return RFC 6570 Level 1 resource template descriptors."""
    return [dict(t) for t in RESOURCE_TEMPLATES]


def get_resources(chroma: Any) -> list[dict[str, Any]]:
    """List concrete resources: indexed KB documents across workspaces plus goldpan://doctor/status."""
    if is_real_chroma_manager(chroma):
        workspaces = chroma.list_workspaces()
    else:
        list_ws = getattr(chroma, "list_workspaces", None)
        workspaces = list(list_ws()) if callable(list_ws) else [DEFAULT_WORKSPACE]
    if DEFAULT_WORKSPACE not in workspaces:
        workspaces = [DEFAULT_WORKSPACE, *workspaces]

    resources: list[dict[str, Any]] = []
    for ws in workspaces:
        docs = call_chroma_ws(chroma, "get_all_documents", workspace=ws)
        for doc in docs:
            doc_id = doc.get("id")
            if not doc_id:
                continue
            uri = (
                f"goldpan://kb/{doc_id}"
                if ws == DEFAULT_WORKSPACE
                else f"goldpan://kb/{ws}/{doc_id}"
            )
            resources.append(
                {
                    "uri": uri,
                    "name": doc.get("title", doc_id),
                    "description": (
                        f"Ingested Markdown document from {doc.get('source', 'local')} "
                        f"({doc.get('embedding_mode', 'local_onnx')}, workspace={ws})"
                    ),
                    "mimeType": "text/markdown",
                }
            )
    resources.append(
        {
            "uri": "goldpan://doctor/status",
            "name": "GoldPan Runtime & Hardware Diagnostics",
            "description": "Live ONNX Runtime provider tier, warmup latency, SQLite FTS5, and v2/v3 collection status.",
            "mimeType": "application/json",
        }
    )
    return resources


def _find_kb_doc(
    chroma: Any, doc_id: str, workspace: str = DEFAULT_WORKSPACE
) -> dict[str, Any]:
    for doc in call_chroma_ws(chroma, "get_all_documents", workspace=workspace):
        if doc.get("id") == doc_id:
            return doc
    raise ResourceNotFoundError(
        f"Knowledge Base document not found: {doc_id} (workspace={workspace})"
    )


def _lookup_chunk_by_index(
    chroma: Any,
    doc_id: str,
    chunk_index: int,
    workspace: str = DEFAULT_WORKSPACE,
) -> tuple[str | None, str, dict[str, Any], int]:
    """Thread-safe O(1) lookup of ``{doc_id}_chunk_{chunk_index}`` with metadata fallback."""
    if is_real_chroma_manager(chroma) or hasattr(chroma, "get_chunk_by_index"):
        return call_chroma_ws(
            chroma,
            "get_chunk_by_index",
            doc_id,
            chunk_index,
            workspace=workspace,
        )
    if workspace != DEFAULT_WORKSPACE:
        raise TypeError(
            f"{type(chroma).__name__} does not implement get_chunk_by_index for workspace={workspace!r}."
        )
    target_id = f"{doc_id}_chunk_{chunk_index}"
    found_id: str | None = None
    found_text = ""
    found_meta: dict[str, Any] = {}
    total_chunks = 0

    for col in (
        chroma.local_collection,
        chroma.gemini_collection,
        chroma.legacy_collection,
    ):
        if col is None:
            continue
        if found_id is None:
            try:
                exact = col.get(ids=[target_id], include=["documents", "metadatas"])
                e_ids = exact.get("ids") or []
                if e_ids:
                    found_id = str(e_ids[0])
                    found_text = str((exact.get("documents") or [""])[0] or "")
                    found_meta = dict((exact.get("metadatas") or [{}])[0] or {})
            except Exception:
                pass
        try:
            all_doc = col.get(where={"document_id": doc_id}, include=["metadatas"])
            d_ids = all_doc.get("ids") or []
            total_chunks = max(total_chunks, len(d_ids))
            if found_id is None and d_ids:
                all_docs = col.get(
                    where={"document_id": doc_id}, include=["documents", "metadatas"]
                )
                for cid, body, meta in zip(
                    all_docs.get("ids") or [],
                    all_docs.get("documents") or [],
                    all_docs.get("metadatas") or [],
                    strict=False,
                ):
                    m = meta or {}
                    idx_val = m.get("chunk_index")
                    if not isinstance(idx_val, int):
                        m_idx = re.search(r"_chunk_(\d+)$", str(cid))
                        idx_val = int(m_idx.group(1)) if m_idx else -1
                    if idx_val == chunk_index:
                        found_id = str(cid)
                        found_text = str(body or "")
                        found_meta = dict(m)
                        break
        except Exception:
            continue

    return found_id, found_text, found_meta, total_chunks


def read_resource(
    uri: Any,
    *,
    get_chroma: Callable[[], Any],
    kb_dir: str,
    cache: DocumentHandleCache,
    roots_guard: WorkspaceRootsGuard,
    get_ocr_engine: Callable[[str], Any],
    api_key: str | None = None,
    persist_directory: str | None = None,
) -> dict[str, Any]:
    """Read a validated GoldPan resource URI.

    Raises ``ValueError`` (JSON-RPC ``-32602``) when ``uri`` is missing, empty, or non-string;
    raises ``ResourceNotFoundError`` (JSON-RPC ``-32002``) for unknown namespaces, invalid/traversal
    paths, or missing KB documents/chunks.
    """
    if not isinstance(uri, str) or not uri.strip():
        raise ValueError("Invalid params: 'uri' must be a non-empty string.")
    try:
        route = parse_goldpan_uri(uri)
    except ValueError as exc:
        raise ResourceNotFoundError(str(exc)) from exc

    # 1. goldpan://doctor/status (never call get_chroma() so bare wheels succeed cleanly)
    if route == ("doctor", "status"):
        from ..kb.onnx_embedder import collect_doctor_diagnostics

        diag = collect_doctor_diagnostics(persist_dir=persist_directory)
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(diag, ensure_ascii=False, indent=2),
                }
            ],
            "_meta": {
                "provenance": {
                    "untrusted_content": False,
                    "source": "goldpan_doctor",
                }
            },
        }

    chroma = get_chroma()
    workspace = str(route[1] or DEFAULT_WORKSPACE)
    doc_id = str(route[2])
    ws_kb_dir = str(resolve_workspace_kb_dir(kb_dir, workspace))

    # 2. goldpan://kb/{doc_id} or goldpan://kb/{workspace}/{doc_id}
    if len(route) == 3:
        doc = _find_kb_doc(chroma, doc_id, workspace=workspace)
        chunks, fw_reports, has_fw_meta = _collect_kb_chunks(
            chroma, doc_id, workspace=workspace
        )
        residual_unknowns: list[str] = []
        p = doc.get("physical_file")
        if p and is_path_within_dir(p, ws_kb_dir) and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                text = f.read()
        elif chunks:
            if p:
                residual_unknowns.append(
                    "Physical KB file missing or outside active workspace kb_dir; reconstructed from indexed chunks."
                )
            else:
                residual_unknowns.append(
                    "Physical KB file not recorded; reconstructed from indexed chunks."
                )
            text = "\n\n".join(body for _, body, _ in chunks if body)
        else:
            raise ResourceNotFoundError(
                f"Knowledge Base document content unavailable for URI: {uri}"
            )

        fw_rep = (
            _aggregate_firewall_reports(fw_reports)
            if has_fw_meta
            else FirewallReport(mode="sanitize")
        )
        meta_obj = build_provenance_meta(fw_rep, source=str(doc.get("source", p or doc_id)))
        if not has_fw_meta:
            residual_unknowns.append(
                "Legacy KB document lacks stored firewall metadata; provenance firewall fields reflect default sanitize telemetry."
            )
        if residual_unknowns:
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

    # 3. goldpan://kb/{doc_id}/outline or goldpan://kb/{workspace}/{doc_id}/outline
    if len(route) == 4 and route[3] == "outline":
        kb_ref = (
            f"kb:{doc_id}"
            if workspace == DEFAULT_WORKSPACE
            else f"kb:{workspace}/{doc_id}"
        )
        try:
            loaded, cache_hit, _ = load_document(
                kb_ref,
                firewall_mode="audit",
                workspace=workspace,
                cache=cache,
                roots_guard=roots_guard,
                kb_dir=kb_dir,
                get_chroma=get_chroma,
                get_ocr_engine=get_ocr_engine,
                api_key=api_key,
            )
        except FileNotFoundError as exc:
            raise ResourceNotFoundError(
                f"Knowledge Base document not found for URI: {uri}"
            ) from exc
        outline_obj = {
            "workspace": workspace,
            "document_id": doc_id,
            "handle_id": loaded.handle_id,
            "title": loaded.title,
            "source": loaded.source,
            "chunk_count": loaded.kb_chunk_count or 0,
            "total_chars": len(loaded.text),
            "estimated_tokens": 0
            if not loaded.text
            else max(1, (len(loaded.text) + 3) // 4),
            "cache_hit": cache_hit,
            "legal_metadata": dict(loaded.legal_metadata),
            "sections": [s.to_dict() for s in loaded.sections],
            "firewall": loaded.firewall_report.model_dump(),
            "coverage": {
                "completeness": loaded.completeness,
                "total_sections": len(loaded.sections),
            },
            "residual_unknowns": list(loaded.residual_unknowns),
        }
        meta_obj = build_provenance_meta(loaded.firewall_report, source=uri)
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(outline_obj, ensure_ascii=False, indent=2),
                }
            ],
            "_meta": meta_obj,
        }

    # 4. goldpan://kb/{doc_id}/chunk/{index} or goldpan://kb/{workspace}/{doc_id}/chunk/{index}
    chunk_index = int(route[4])
    doc = _find_kb_doc(chroma, doc_id, workspace=workspace)
    chunk_id, chunk_text, chunk_meta, total_chunks = _lookup_chunk_by_index(
        chroma, doc_id, chunk_index, workspace=workspace
    )
    if chunk_id is None:
        raise ResourceNotFoundError(
            f"Chunk {chunk_index} not found for KB document '{doc_id}' (workspace={workspace})."
        )

    residual_unknowns = []
    fw_rep, has_fw_meta = _firewall_report_from_metadata(chunk_meta)
    if not has_fw_meta or fw_rep is None:
        _, fw_rep = AgentContextFirewall(mode="audit").process_text(chunk_text)
        residual_unknowns.append(
            "Legacy chunk lacked stored firewall metadata; ran live AgentContextFirewall(mode='audit')."
        )

    chunk_payload = {
        "workspace": workspace,
        "document_id": doc_id,
        "chunk_id": chunk_id,
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "title": str(chunk_meta.get("title") or doc.get("title") or doc_id),
        "source": str(
            chunk_meta.get("source_url")
            or chunk_meta.get("file_path")
            or chunk_meta.get("source")
            or doc.get("source")
            or "Local KB"
        ),
        "breadcrumb": str(chunk_meta.get("breadcrumb") or ""),
        "metadata": chunk_meta,
        "text": chunk_text,
        "firewall": fw_rep.model_dump(),
        "coverage": {
            "completeness": "partial" if residual_unknowns else "complete",
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
        },
        "residual_unknowns": residual_unknowns,
    }
    meta_obj = build_provenance_meta(fw_rep, source=chunk_payload["source"])
    return {
        "contents": [
            {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(chunk_payload, ensure_ascii=False, indent=2),
            }
        ],
        "_meta": meta_obj,
    }
