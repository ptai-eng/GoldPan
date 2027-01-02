"""GoldPan AI v3.0 Command-Line Interface (CLI) powered by Typer & Rich."""

import json
import os
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .core.paths import DIST_NAME, MCP_SERVER_NAME

app = typer.Typer(
    name="goldpan",
    help=f"GoldPan AI v{__version__} — Privacy-First Multimodal Data Refinery, Playwright Tier-2 Firewall, Offline Vietnamese OCR, Multilingual E5 ONNX RAG & MCP Engine.",
    add_completion=False,
)
console = Console()


@app.command("extract")
def extract_cmd(
    source: str = typer.Argument(
        ..., help="URL (Web, YouTube, GitHub blob) or local file path to extract."
    ),
    output: str | None = typer.Option(
        None, "--output", "-o", help="Write extracted Markdown to a file."
    ),
    detail: str = typer.Option(
        "summary", "--detail", "-d", help="Detail level: 'summary' or 'complete'."
    ),
    max_chars: int = typer.Option(
        4000, "--max-chars", help="Character cap when detail='summary'."
    ),
    ingest: bool = typer.Option(
        False,
        "--ingest",
        "-i",
        help="Also ingest extracted Markdown into the Knowledge Base.",
    ),
    no_playwright: bool = typer.Option(
        False, "--no-playwright", help="Disable headless Playwright fallback for URLs."
    ),
    firewall_mode: str = typer.Option(
        "sanitize",
        "--firewall-mode",
        help="Firewall mode: 'sanitize', 'audit', or 'strict'.",
    ),
    ocr: bool = typer.Option(
        True,
        "--ocr/--no-ocr",
        help="Enable offline OCR for scanned PDFs and image files.",
    ),
    spotlight: bool = typer.Option(
        False, "--spotlight", help="Wrap output in <untrusted_document_content> tags."
    ),
    workspace: str = typer.Option(
        "default", "--workspace", "-w", help="Target KB workspace slug when --ingest is set."
    ),
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Emit structured JSON envelope with coverage & provenance.",
    ),
) -> None:
    """Extract clean AI-ready Markdown from any file or URL with Agent Context Firewall protection."""
    from .mcp_server import GoldPanMCPServer

    server = GoldPanMCPServer()
    res = server.call_tool(
        "goldpan_extract",
        {
            "source": source,
            "detail": "complete" if output else detail,
            "max_chars": max_chars,
            "ingest_to_kb": ingest,
            "use_playwright_fallback": not no_playwright,
            "firewall_mode": firewall_mode,
            "enable_ocr": ocr,
            "spotlight": spotlight,
            "workspace": workspace,
        },
    )
    payload = json.loads(res["content"][0]["text"])

    if output:
        out_path = os.path.abspath(output)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(payload["markdown"])

    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    stats = payload.get("stats", {})
    fw = payload.get("firewall", {})
    table = Table(
        title=f"GoldPan Refinery Telemetry — {payload.get('title') or source}",
        show_header=True,
    )
    table.add_column("Metric", style="bold yellow")
    table.add_column("Value", style="white")
    table.add_row("Router Mode", str(stats.get("router_mode", "local_heuristic")))
    table.add_row(
        "Detected Encoding", str(stats.get("detected_encoding", "unicode_nfc"))
    )
    table.add_row(
        "Heuristic Noise Stripped",
        f"{stats.get('heuristic_noise_removed_bytes', 0)} bytes",
    )
    table.add_row(
        "Semantic Noise Stripped",
        f"{stats.get('semantic_noise_removed_bytes', 0)} bytes",
    )
    table.add_row(
        "Context Firewall",
        f"mode={fw.get('mode', 'sanitize')} | risk={fw.get('risk_score', 0.0)} | signals={fw.get('signals', [])}",
    )
    table.add_row("Total Clean Characters", str(stats.get("total_chars", 0)))
    table.add_row(
        "Completeness", payload.get("coverage", {}).get("completeness", "complete")
    )
    if payload.get("ingested"):
        ing = payload["ingested"]
        table.add_row(
            "KB Ingested ID", f"{ing['document_id']} ({ing['embedding_mode']})"
        )
    if output:
        table.add_row("Saved To", os.path.abspath(output))

    console.print(table)
    if not output:
        console.print(
            Panel(
                payload["markdown"],
                title="Refined Markdown Output",
                border_style="yellow",
            )
        )


@app.command("ingest")
def ingest_cmd(
    source: str = typer.Argument(
        ..., help="File path or URL to extract and ingest into the Knowledge Base."
    ),
    local: bool = typer.Option(
        True,
        "--local/--cloud",
        help="Use 100% offline Local E5 ONNX embeddings or Gemini Cloud.",
    ),
    firewall_mode: str = typer.Option(
        "sanitize",
        "--firewall-mode",
        help="Firewall mode: 'sanitize', 'audit', or 'strict'.",
    ),
    workspace: str = typer.Option(
        "default", "--workspace", "-w", help="Target KB workspace slug."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Extract and ingest a document or URL directly into the Dual-Mode Knowledge Base."""
    from .mcp_server import GoldPanMCPServer

    server = GoldPanMCPServer()
    server.chroma.prefer_local = local
    res = server.call_tool(
        "goldpan_extract",
        {
            "source": source,
            "detail": "summary",
            "max_chars": 500,
            "ingest_to_kb": True,
            "firewall_mode": firewall_mode,
            "workspace": workspace,
        },
    )
    payload = json.loads(res["content"][0]["text"])
    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    ing = payload.get("ingested") or {}
    console.print(
        f"[bold green]✔ Ingested[/bold green] [yellow]{payload.get('title')}[/yellow] "
        f"(ID: [cyan]{ing.get('document_id')}[/cyan], Mode: [magenta]{ing.get('embedding_mode')}[/magenta])"
    )
    console.print(f"  Physical Mirror: {ing.get('physical_file')}")


@app.command("ingest-dir")
def ingest_dir_cmd(
    path: str = typer.Argument(
        ..., help="Local directory path to walk and incrementally sync into the KB."
    ),
    workspace: str = typer.Option(
        "default", "--workspace", "-w", help="Target KB workspace slug."
    ),
    incremental: bool = typer.Option(
        True,
        "--incremental/--no-incremental",
        help="Skip unchanged files using SHA-256 + options hash manifest diffing.",
    ),
    prune: bool = typer.Option(
        True,
        "--prune/--no-prune",
        help="Prune previously synced orphans deleted from disk (with safety guards).",
    ),
    include: list[str] | None = typer.Option(
        None, "--include", "-i", help="Optional include glob patterns."
    ),
    exclude: list[str] | None = typer.Option(
        None, "--exclude", "-e", help="Optional exclude glob patterns."
    ),
    enable_ocr: bool = typer.Option(
        False, "--enable-ocr", help="Enable OCR for scanned PDFs and raster images."
    ),
    firewall_mode: str = typer.Option(
        "sanitize",
        "--firewall-mode",
        help="Firewall mode: 'sanitize', 'audit', or 'strict'.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Incrementally sync a local directory into a GoldPan Knowledge Base workspace."""
    from .mcp_server import GoldPanMCPServer

    server = GoldPanMCPServer()
    res = server.call_tool(
        "goldpan_kb_ingest_dir",
        {
            "path": path,
            "workspace": workspace,
            "incremental": incremental,
            "prune_orphans": prune,
            "include": include,
            "exclude": exclude,
            "enable_ocr": enable_ocr,
            "firewall_mode": firewall_mode,
        },
    )
    if res.get("isError"):
        typer.echo(res["content"][0]["text"], err=True)
        raise typer.Exit(code=1)
    payload = json.loads(res["content"][0]["text"])
    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    console.print(
        f"[bold green]✔ Synced workspace[/bold green] [cyan]{payload.get('workspace')}[/cyan]: "
        f"added={payload.get('files_added', 0)}, updated={payload.get('files_updated', 0)}, "
        f"unchanged={payload.get('files_unchanged', 0)}, pruned={payload.get('files_pruned', 0)}, "
        f"chunks={payload.get('chunks_indexed', 0)}"
    )


@app.command("kb-workspaces")
def kb_workspaces_cmd(
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List all discovered Knowledge Base workspaces."""
    from .kb.chroma_manager import ChromaManager

    kb = ChromaManager()
    workspaces = kb.list_workspaces()
    if as_json:
        typer.echo(json.dumps({"workspaces": workspaces}, ensure_ascii=False, indent=2))
        return
    for ws in workspaces:
        console.print(f"• [cyan]{ws}[/cyan]")


@app.command("search")
def search_cmd(
    query: str = typer.Argument(
        ..., help="Multilingual/Vietnamese hybrid search query."
    ),
    top_k: int = typer.Option(
        4, "--top-k", "-k", help="Number of top passages to retrieve."
    ),
    detail: str = typer.Option(
        "summary", "--detail", "-d", help="'summary' or 'complete'."
    ),
    workspace: str = typer.Option(
        "default", "--workspace", "-w", help="Target KB workspace slug."
    ),
    rerank: bool = typer.Option(
        False,
        "--rerank/--no-rerank",
        help="Opt-in Stage-2 cross-encoder reranking.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Search the local Knowledge Base using Hybrid RRF (Multilingual E5 ONNX + SQLite FTS5)."""
    from .mcp_server import GoldPanMCPServer

    server = GoldPanMCPServer()
    res = server.call_tool(
        "goldpan_kb_search",
        {
            "query": query,
            "n_results": top_k,
            "detail": detail,
            "workspace": workspace,
            "rerank": rerank,
        },
    )
    if res.get("isError"):
        typer.echo(res["content"][0]["text"], err=True)
        raise typer.Exit(code=1)
    payload = json.loads(res["content"][0]["text"])
    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    hits = payload.get("results", [])
    if not hits:
        console.print("[yellow]No matching passages found in Knowledge Base.[/yellow]")
        return

    for idx, h in enumerate(hits, 1):
        rr_part = (
            f" · rerank={h['rerank_score']}"
            if h.get("rerank_score") is not None
            else ""
        )
        title = f"[{idx}] {h['title']} ({h['source']}) · mode={h['embedding_mode']} · rrf={h.get('rrf_score', 0)}{rr_part}"
        console.print(Panel(h["text"], title=title, border_style="yellow"))


@app.command("kb-list")
def kb_list_cmd(
    workspace: str = typer.Option(
        "default", "--workspace", "-w", help="Target KB workspace slug."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List all documents currently indexed in the Knowledge Base."""
    from .mcp_server import GoldPanMCPServer

    server = GoldPanMCPServer()
    res = server.call_tool("goldpan_kb_list", {"workspace": workspace})
    if res.get("isError"):
        typer.echo(res["content"][0]["text"], err=True)
        raise typer.Exit(code=1)
    payload = json.loads(res["content"][0]["text"])
    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    docs = payload.get("documents", [])
    table = Table(
        title=f"GoldPan Knowledge Base [{workspace}] ({len(docs)} documents)",
        show_header=True,
    )
    table.add_column("Document ID", style="cyan")
    table.add_column("Title", style="bold white")
    table.add_column("Source", style="dim")
    table.add_column("Chunks", style="magenta", justify="right")
    table.add_column("Embedding Mode", style="yellow")
    for d in docs:
        table.add_row(
            str(d.get("id")),
            str(d.get("title")),
            str(d.get("source")),
            str(d.get("chunk_count", 0)),
            str(d.get("embedding_mode")),
        )
    console.print(table)


@app.command("kb-delete")
def kb_delete_cmd(
    document_id: str = typer.Argument(
        ..., help="Document UUID to delete from the Knowledge Base."
    ),
    workspace: str = typer.Option(
        "default", "--workspace", "-w", help="Target KB workspace slug."
    ),
) -> None:
    """Delete a document from ChromaDB and remove its physical KB/*.md mirror."""
    from .mcp_server import GoldPanMCPServer

    server = GoldPanMCPServer()
    res = server.call_tool(
        "goldpan_kb_delete", {"document_id": document_id, "workspace": workspace}
    )
    if res.get("isError"):
        typer.echo(res["content"][0]["text"], err=True)
        raise typer.Exit(code=1)
    console.print(
        f"[bold green]✔ Deleted document[/bold green] [cyan]{document_id}[/cyan] (workspace={workspace})"
    )


@app.command("reindex")
def reindex_cmd(
    kb_dir: str | None = typer.Option(
        None, "--kb-dir", help="Optional path to KB markdown directory."
    ),
    workspace: str = typer.Option(
        "default", "--workspace", "-w", help="Target KB workspace slug."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Migrate/re-index Markdown documents into the v3 Multilingual E5 + SQLite FTS5 Knowledge Base."""
    from .kb.chroma_manager import ChromaManager

    kb = ChromaManager()
    summary = kb.reindex_from_kb_dir(kb_dir=kb_dir, workspace=workspace)
    if as_json:
        typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    console.print(
        f"[bold green]✔ Re-indexed Knowledge Base into[/bold green] [cyan]{summary['collection']}[/cyan] "
        f"(Files: {summary['files_indexed']}, v3 Chunks: {summary['total_v3_chunks']}, FTS5 Chunks: {summary['fts5_chunks']})"
    )


@app.command("audit")
def audit_cmd(
    workspace: str = typer.Option(
        "default", "--workspace", "-w", help="Target KB workspace slug."
    ),
    all_workspaces: bool = typer.Option(
        False, "--all-workspaces", help="Audit every known workspace."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Audit all chunks currently in the Knowledge Base for prompt injection signatures."""
    from .kb.chroma_manager import ChromaManager

    kb = ChromaManager()
    report = kb.audit_kb(workspace=workspace, all_workspaces=all_workspaces)
    if as_json:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
        return

    table = Table(
        title=f"GoldPan KB Security Audit — {report['collection']} ({report['total_chunks_scanned']} chunks scanned)",
        show_header=True,
    )
    table.add_column("Chunk ID", style="cyan")
    table.add_column("Source", style="white")
    table.add_column("Risk Score", style="bold red")
    table.add_column("Signals", style="yellow")

    if not report["findings"]:
        console.print(
            f"[bold green]✔ Knowledge Base Clean[/bold green] ({report['total_chunks_scanned']} chunks scanned, 0 suspicious)."
        )
        return

    for f in report["findings"]:
        table.add_row(
            str(f["chunk_id"]),
            str(f["source"]),
            str(f["risk_score"]),
            ", ".join(f["signals"]),
        )
    console.print(table)


@app.command("scan")
def scan_cmd(
    targets: list[str] | None = typer.Argument(
        None,
        help="Directory, file, or multiple file paths to scan for prompt injection payloads (default: '.').",
    ),
    mode: str = typer.Option(
        "audit", "--mode", "-m", help="Firewall mode ('audit' or 'sanitize')."
    ),
    profile: str = typer.Option(
        "code", "--profile", "-p", help="Firewall profile ('code' or 'text')."
    ),
    out_dir: str | None = typer.Option(
        None,
        "--out-dir",
        help="Output directory for sanitized files when mode='sanitize'.",
    ),
    include: list[str] | None = typer.Option(
        None, "--include", "-i", help="Include glob patterns (e.g. '*.py')."
    ),
    exclude: list[str] | None = typer.Option(
        None, "--exclude", "-e", help="Exclude glob patterns (e.g. 'tests/*')."
    ),
    max_file_kb: int = typer.Option(
        1024, "--max-file-kb", help="Max file size in KB to inspect before skipping."
    ),
    fmt: str = typer.Option(
        "markdown",
        "--format",
        "-f",
        help="Output format: 'markdown', 'json', or 'sarif'.",
    ),
    list_clean: bool = typer.Option(
        False,
        "--list-clean",
        help="Print only newline-separated clean file paths (for piping to repomix --include).",
    ),
    fail_on_risk: float | None = typer.Option(
        None,
        "--fail-on-risk",
        help="Exit with code 1 if any file reaches or exceeds this risk threshold (0.0-1.0; 0.0 fails on any suspicious or non-zero risk).",
    ),
    output_file: str | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Write report or clean list to file instead of stdout.",
    ),
) -> None:
    """Scan a repository/directory with GoldPan Repo Context Firewall for prompt injection & stealth payloads."""
    if mode == "sanitize" and not out_dir:
        console.print(
            "[bold red]Error:[/bold red] When running with `--mode sanitize`, you must provide `--out-dir` to avoid in-place code mutation."
        )
        raise typer.Exit(code=2)

    if fail_on_risk is not None and not (0.0 <= fail_on_risk <= 1.0):
        console.print(
            "[bold red]Error:[/bold red] `--fail-on-risk` must be between 0.0 and 1.0."
        )
        raise typer.Exit(code=2)

    from .scan import CodeScanner

    eff_targets = targets if targets else ["."]
    if len(eff_targets) == 1 and Path(eff_targets[0]).is_dir():
        scanner = CodeScanner(
            root_dir=eff_targets[0],
            mode=mode,
            profile=profile,
            out_dir=out_dir,
            include_patterns=include,
            exclude_patterns=exclude,
            max_file_kb=max_file_kb,
        )
        report = scanner.scan()
    else:
        scanner = CodeScanner(
            root_dir=Path.cwd(),
            mode=mode,
            profile=profile,
            out_dir=out_dir,
            include_patterns=include,
            exclude_patterns=exclude,
            max_file_kb=max_file_kb,
        )
        report = scanner.scan_paths(eff_targets)

    if list_clean:
        output_text = "\n".join(report.clean_files)
    elif fmt == "json":
        output_text = report.to_json()
    elif fmt == "sarif":
        output_text = json.dumps(report.to_sarif(), ensure_ascii=False, indent=2)
    else:
        output_text = report.to_markdown()

    if output_file:
        Path(output_file).write_text(output_text, encoding="utf-8")
        console.print(f"[green]Report written to [bold]{output_file}[/bold][/green]")
    else:
        try:
            sys.stdout.buffer.write(output_text.encode("utf-8"))
            sys.stdout.buffer.write(b"\n")
            sys.stdout.buffer.flush()
        except Exception:
            typer.echo(output_text)

    if fail_on_risk is not None:
        if fail_on_risk == 0.0:
            if report.is_suspicious or report.highest_risk > 0.0:
                raise typer.Exit(code=1)
        elif report.highest_risk >= fail_on_risk:
            raise typer.Exit(code=1)


@app.command("doctor")
def doctor_cmd(
    device: str | None = typer.Option(
        None,
        "--device",
        help="Override device selection ('auto', 'cpu', 'directml', 'coreml', 'openvino', 'cuda').",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Run hardware, ONNX Runtime Execution Provider, Model Hub, SQLite FTS5, and workspace diagnostics."""
    from .kb.onnx_embedder import collect_doctor_diagnostics

    diag = collect_doctor_diagnostics(device_override=device)
    if as_json:
        typer.echo(json.dumps(diag, ensure_ascii=False, indent=2))
        return

    table = Table(
        title=f"GoldPan AI v{__version__} — System & Hardware Doctor", show_header=True
    )
    table.add_column("Diagnostic Check", style="bold cyan")
    table.add_column("Status / Value", style="white")
    table.add_row("Operating System", str(diag["os"]))
    table.add_row(
        "Python / ONNX Runtime",
        f"Python {diag['python_version']} | ORT {diag['onnxruntime_version']} | tokenizers={diag.get('tokenizers_installed')}",
    )
    table.add_row("Available ORT Providers", ", ".join(diag["available_providers"]))
    table.add_row("Selected GPU Tier", str(diag["selected_tier"]))
    table.add_row(
        "Active Execution Provider",
        f"{diag['active_provider']} ({diag['precision']}, batch_size={diag['batch_size']})",
    )
    table.add_row(
        "Embedding Model / Backend",
        f"{diag['embedding_model']} ({diag['embedding_dimension']}d) | backend={diag.get('embedding_backend')} variant={diag.get('embedding_variant')}",
    )
    table.add_row(
        "Reranker Backend",
        f"{diag.get('reranker_backend')} ({diag.get('reranker_model')})",
    )
    table.add_row("Models Directory", str(diag.get("models_dir")))
    table.add_row(
        "Workspaces", ", ".join(diag.get("workspaces") or ["default"])
    )
    table.add_row(
        "Warmup / Sample Embed Latency",
        f"{diag['warmup_ms']} ms / {diag['sample_embed_ms']} ms",
    )
    table.add_row(
        "SQLite FTS5 Index",
        f"{diag['sqlite_fts5_db']} (exists={diag['sqlite_fts5_exists']})",
    )
    table.add_row(
        "Chroma Collections",
        f"v3={diag['v3_e5_chunks']} chunks | v2_legacy={diag['v2_legacy_chunks']} chunks",
    )
    if diag.get("onnxruntime_conflict_warning"):
        table.add_row(
            "ORT Package Conflict",
            f"[bold red]{diag['onnxruntime_conflict_warning']}[/bold red]",
        )
    if diag.get("legacy_model_cache_warning"):
        table.add_row(
            "Legacy Cache Env",
            f"[yellow]{diag['legacy_model_cache_warning']}[/yellow]",
        )
    if diag.get("index_backend_mismatch_warning"):
        table.add_row(
            "Index Backend Mismatch",
            f"[bold yellow]{diag['index_backend_mismatch_warning']}[/bold yellow]",
        )
    if diag.get("fallback_triggered"):
        table.add_row("Fallback Notice", f"[yellow]{diag['fallback_reason']}[/yellow]")
    if diag.get("migration_recommended"):
        table.add_row(
            "Migration Advisory",
            "[bold yellow]Run `goldpan reindex` to migrate v2 chunks to v3 E5.[/bold yellow]",
        )

    console.print(table)


@app.command("ocr")
def ocr_cmd(
    source: str = typer.Argument(
        ..., help="Path to scanned PDF or image file (.png, .jpg, .webp)."
    ),
    output: str | None = typer.Option(
        None, "--output", "-o", help="Write OCR text to a file."
    ),
    dpi: int = typer.Option(200, "--dpi", help="PDF page rasterization DPI (150-300)."),
    spotlight: bool = typer.Option(
        False, "--spotlight", help="Wrap output in <untrusted_document_content> tags."
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit structured JSON with telemetry."
    ),
) -> None:
    """Run offline Vietnamese and multilingual OCR on scanned PDFs or image files."""
    from .mcp_server import GoldPanMCPServer

    server = GoldPanMCPServer()
    res = server.call_tool(
        "goldpan_ocr", {"source": source, "dpi": dpi, "spotlight": spotlight}
    )
    payload = json.loads(res["content"][0]["text"])

    if output:
        out_path = os.path.abspath(output)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(payload["text"])

    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    ocr_meta = payload.get("ocr", {})
    table = Table(title=f"GoldPan Offline OCR — {source}", show_header=True)
    table.add_column("Property", style="bold cyan")
    table.add_column("Value", style="white")
    table.add_row("OCR Backend", str(ocr_meta.get("backend", "none")))
    conf_val = (
        ocr_meta.get("avg_confidence")
        if ocr_meta.get("avg_confidence") is not None
        else ocr_meta.get("confidence", 0.0)
    )
    table.add_row("Confidence", f"{float(conf_val):.2f}")
    if "is_scanned" in ocr_meta:
        table.add_row("Scanned Document", str(ocr_meta.get("is_scanned")))
    if "pages_count" in ocr_meta:
        table.add_row("Pages Processed", str(ocr_meta.get("pages_count")))
    table.add_row("Duration", f"{ocr_meta.get('duration_ms', 0):.2f} ms")
    if output:
        table.add_row("Saved To", os.path.abspath(output))

    console.print(table)
    if not output:
        console.print(
            Panel(
                payload["text"], title="Extracted OCR Markdown", border_style="yellow"
            )
        )


@app.command("bench")
def bench_cmd(
    device: str | None = typer.Option(
        None, "--device", help="Device override ('auto', 'cpu', 'directml')."
    ),
    profile: str = typer.Option(
        "ci-deterministic",
        "--profile",
        help="Benchmark profile: 'ci-deterministic' (default, offline) or 'real-onnx' (verified weights).",
    ),
    no_rerank: bool = typer.Option(
        False,
        "--no-rerank",
        help="Skip Stage-2 cross-encoder reranking during 'real-onnx' benchmark.",
    ),
    output_md: str | None = typer.Option(
        None, "--output-md", help="Write Markdown benchmark report to file."
    ),
    output_json: str | None = typer.Option(
        None, "--output-json", help="Write JSON benchmark results to file."
    ),
    ci_gate: bool = typer.Option(
        False,
        "--ci-gate",
        help=f"Enforce v{__version__} quality gates (exit code 1 on regression, 2 on missing real-onnx weights).",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit raw JSON results to stdout."
    ),
) -> None:
    """Run GoldPan Bench (Firewall, Legacy Track B, Track B v3.6, Repo Firewall, MCP Ergonomics)."""
    from .bench.runner import BenchPrerequisiteError, GoldPanBenchRunner

    runner = GoldPanBenchRunner()
    try:
        results = runner.run_all(
            device_override=device, profile=profile, no_rerank=no_rerank
        )
    except BenchPrerequisiteError as exc:
        console.print(f"[bold yellow]⚠ Prerequisite Missing:[/bold yellow] {exc}")
        raise typer.Exit(code=2) from exc
    except ValueError as exc:
        console.print(f"[bold red]✘ Invalid Benchmark Config:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    md_report = runner.format_markdown_report(results)

    if output_md:
        Path(output_md).write_text(md_report, encoding="utf-8")
    if output_json:
        Path(output_json).write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if as_json:
        typer.echo(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        console.print(
            Panel(
                md_report,
                title=f"GoldPan Bench v{__version__} Evaluation Report ({profile})",
                border_style="green",
            )
        )

    if ci_gate:
        failures = runner.evaluate_ci_gates(results, profile=profile)
        if failures:
            for msg in failures:
                console.print(f"[bold red]✘ CI Gate Failure:[/bold red] {msg}")
            raise typer.Exit(code=1)


mcp_app = typer.Typer(
    name="mcp",
    help="Run the GoldPan Model Context Protocol (MCP) server or install it into client configs.",
    invoke_without_command=True,
)
app.add_typer(mcp_app, name="mcp")


@mcp_app.callback()
def mcp_callback(
    ctx: typer.Context,
    transport: str = typer.Option(
        "stdio",
        "--transport",
        help="Transport protocol: 'stdio' (default) or standalone 'http' (Streamable HTTP).",
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="HTTP bind host."),
    port: int = typer.Option(8765, "--port", help="HTTP bind port."),
    path: str = typer.Option("/mcp", "--path", help="HTTP MCP endpoint path."),
    token: str | None = typer.Option(
        None,
        "--token",
        help="Bearer token for HTTP auth (prefer GOLDPAN_MCP_TOKEN env var).",
    ),
    allow_origin: list[str] | None = typer.Option(
        None,
        "--allow-origin",
        help="Exact allowed Origin header for HTTP requests (repeatable).",
    ),
    allow_host: list[str] | None = typer.Option(
        None,
        "--allow-host",
        help="Allowed Host header value for HTTP requests (repeatable).",
    ),
) -> None:
    """Start the GoldPan MCP server over stdio (default) or standalone Streamable HTTP."""
    transport_params = (
        "transport",
        "host",
        "port",
        "path",
        "token",
        "allow_origin",
        "allow_host",
    )
    if ctx.invoked_subcommand is not None:
        explicit = [
            p
            for p in transport_params
            if (src := ctx.get_parameter_source(p)) is not None
            and getattr(src, "name", None) != "DEFAULT"
        ]
        if explicit:
            console.print(
                f"[bold red]Error:[/bold red] Do not combine transport options ({', '.join(explicit)}) with subcommand '{ctx.invoked_subcommand}'."
            )
            raise typer.Exit(code=2)
        return

    norm_transport = transport.strip().lower()
    if norm_transport not in ("stdio", "http"):
        console.print(
            f"[bold red]Error:[/bold red] Invalid --transport {transport!r}. Expected 'stdio' or 'http'."
        )
        raise typer.Exit(code=2)

    from .mcp.server import main as run_mcp

    argv: list[str] = ["--transport", norm_transport]
    if norm_transport == "http":
        argv.extend(["--host", host, "--port", str(port), "--path", path])
        if token is not None:
            argv.extend(["--token", token])
        for origin in allow_origin or []:
            argv.extend(["--allow-origin", origin])
        for allowed_h in allow_host or []:
            argv.extend(["--allow-host", allowed_h])
    run_mcp(argv)


@mcp_app.command("install")
def mcp_install_cmd(
    client: str = typer.Argument(
        ...,
        help="Target client: claude-desktop, claude-code, cursor, antigravity, vscode, windsurf.",
    ),
    scope: str = typer.Option("user", "--scope", help="Config scope: 'user' or 'project'."),
    runner: str = typer.Option(
        "auto", "--runner", help="Runner mode: 'auto', 'uvx', 'venv', or 'http'."
    ),
    url: str | None = typer.Option(
        None, "--url", help="MCP HTTP endpoint URL when --runner http."
    ),
    allowed_root: list[str] | None = typer.Option(
        None,
        "--allowed-root",
        help="Workspace root to enforce via GOLDPAN_ALLOWED_ROOTS (repeatable).",
    ),
    roots_mode: str | None = typer.Option(
        None,
        "--roots-mode",
        help="Optional roots mode ('off', 'advisory', or 'enforce'; defaults to 'enforce' when --allowed-root is set).",
    ),
    name: str = typer.Option(MCP_SERVER_NAME, "--name", help="Server entry name in client config."),
    config_path: str | None = typer.Option(
        None, "--config-path", help="Explicit config file path override."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Preview changes without writing to disk."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Install GoldPan MCP server entry into an IDE or desktop client configuration."""
    from .mcp.installer import install_mcp_client

    try:
        res = install_mcp_client(
            client,
            scope=scope,
            runner=runner,
            url=url,
            allowed_roots=allowed_root,
            roots_mode=roots_mode,
            name=name,
            config_path=config_path,
            dry_run=dry_run,
        )
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    if as_json:
        typer.echo(json.dumps(res, ensure_ascii=False, indent=2))
        return
    verb = "Would install" if dry_run else "Installed"
    console.print(
        f"[bold green]✔ {verb}[/bold green] [cyan]{res['name']}[/cyan] for [yellow]{res['client']}[/yellow] -> {res['config_path']}"
    )
    if res.get("backup_path"):
        console.print(f"  Backup: {res['backup_path']}")


@mcp_app.command("uninstall")
def mcp_uninstall_cmd(
    client: str = typer.Argument(
        ...,
        help="Target client: claude-desktop, claude-code, cursor, antigravity, vscode, windsurf.",
    ),
    scope: str = typer.Option("user", "--scope", help="Config scope: 'user' or 'project'."),
    name: str = typer.Option(MCP_SERVER_NAME, "--name", help="Server entry name to remove."),
    config_path: str | None = typer.Option(
        None, "--config-path", help="Explicit config file path override."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Preview removal without writing to disk."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Remove GoldPan MCP server entry from an IDE or desktop client configuration."""
    from .mcp.installer import uninstall_mcp_client

    try:
        res = uninstall_mcp_client(
            client,
            scope=scope,
            name=name,
            config_path=config_path,
            dry_run=dry_run,
        )
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    if as_json:
        typer.echo(json.dumps(res, ensure_ascii=False, indent=2))
        return
    if not res["removed"]:
        console.print(f"[yellow]Entry '{res['name']}' not found in {res['config_path']}.[/yellow]")
        return
    verb = "Would remove" if dry_run else "Removed"
    console.print(
        f"[bold green]✔ {verb}[/bold green] [cyan]{res['name']}[/cyan] from {res['config_path']}"
    )
    if res.get("backup_path"):
        console.print(f"  Backup: {res['backup_path']}")


models_app = typer.Typer(
    name="models",
    help="Manage local SHA-256-verified ONNX embedding and cross-encoder reranker weights.",
)
app.add_typer(models_app, name="models")


@models_app.command("pull")
def models_pull_cmd(
    model_id: str | None = typer.Argument(
        None,
        help="Optional catalog model ID (defaults to multilingual-e5-small).",
    ),
    variant: str = typer.Option(
        "auto",
        "--variant",
        help="Precision/quantization variant: 'auto', 'int8', 'fp16', or 'fp32'.",
    ),
    rerank: bool = typer.Option(
        False,
        "--rerank",
        help="Also download the default cross-encoder reranker (mmarco-minilm-v2).",
    ),
    pull_all: bool = typer.Option(
        False,
        "--all",
        help="Download both the default E5 embedder and default cross-encoder reranker.",
    ),
    force: bool = typer.Option(
        False, "--force", help="Re-download and overwrite existing verified files."
    ),
    no_resume: bool = typer.Option(
        False, "--no-resume", help="Disable HTTP Range resume for partial downloads."
    ),
    offline: bool = typer.Option(
        False, "--offline", help="Refuse network downloads (exit non-zero)."
    ),
    models_dir: str | None = typer.Option(
        None, "--models-dir", help="Override local model storage directory."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Download pinned ONNX model weights with SHA-256 verification."""
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        TextColumn,
        TransferSpeedColumn,
    )

    from .kb import model_hub
    from .kb.onnx_embedder import (
        _detect_onnxruntime_package_conflicts,
        select_onnx_providers,
    )

    selection = select_onnx_providers()
    _ort_pkgs, ort_conflict, ort_conflict_warn = _detect_onnxruntime_package_conflicts()
    warnings: list[str] = []
    if ort_conflict_warn:
        warnings.append(ort_conflict_warn)
    requested_dev = os.environ.get("GOLDPAN_DEVICE", "").strip().lower()
    if (
        requested_dev == "directml"
        and "DmlExecutionProvider" not in selection.available_providers
    ):
        warnings.append(
            "GOLDPAN_DEVICE=directml requested, but DmlExecutionProvider is unavailable. "
            f'Install: pip install "{DIST_NAME}[directml]" (remove plain onnxruntime first).'
        )

    targets: list[str] = []
    if model_id is not None:
        targets.append(model_id.strip())
    elif pull_all:
        targets.extend(
            [model_hub.DEFAULT_EMBEDDER_MODEL_ID, model_hub.DEFAULT_RERANKER_MODEL_ID]
        )
    else:
        targets.append(model_hub.DEFAULT_EMBEDDER_MODEL_ID)
        if rerank:
            targets.append(model_hub.DEFAULT_RERANKER_MODEL_ID)

    # Deduplicate while preserving order
    targets = list(dict.fromkeys(targets))

    if not as_json:
        for w in warnings:
            console.print(f"[bold yellow]Warning:[/bold yellow] {w}")

    results: list[dict] = []
    try:
        if as_json:
            for tid in targets:
                results.append(
                    model_hub.pull_model(
                        tid,
                        variant=variant,
                        active_provider=selection.active_provider,
                        models_dir=models_dir,
                        force=force,
                        resume=not no_resume,
                        offline=offline,
                    )
                )
        else:
            with Progress(
                TextColumn("[bold cyan]{task.description}"),
                BarColumn(),
                DownloadColumn(),
                TransferSpeedColumn(),
                console=console,
            ) as progress:
                for tid in targets:
                    task_ids: dict[str, object] = {}

                    def _on_progress(fname: str, done: int, total: int, _t=task_ids, _m=tid) -> None:
                        key = f"{_m}/{fname}"
                        if key not in _t:
                            _t[key] = progress.add_task(key, total=total)
                        progress.update(_t[key], completed=done, total=total)  # type: ignore[arg-type]

                    res = model_hub.pull_model(
                        tid,
                        variant=variant,
                        active_provider=selection.active_provider,
                        models_dir=models_dir,
                        force=force,
                        resume=not no_resume,
                        offline=offline,
                        progress_cb=_on_progress,
                    )
                    results.append(res)
    except (ValueError, RuntimeError) as exc:
        if as_json:
            typer.echo(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(
            json.dumps(
                {
                    "ok": True,
                    "active_provider": selection.active_provider,
                    "onnxruntime_package_conflict": ort_conflict,
                    "warnings": warnings,
                    "pulled": results,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    for res in results:
        console.print(
            f"[bold green]✔ Ready:[/bold green] [cyan]{res['model_id']}[/cyan] "
            f"({res['variant']}, {res['license']}) -> {res['models_dir']}"
        )


@models_app.command("list")
def models_list_cmd(
    models_dir: str | None = typer.Option(
        None, "--models-dir", help="Override local model storage directory."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List catalog ONNX models and local installation status (100% offline)."""
    from .kb import model_hub

    status = model_hub.list_models_status(models_dir=models_dir, verify_checksums=False)
    if as_json:
        typer.echo(json.dumps(status, ensure_ascii=False, indent=2))
        return

    table = Table(title=f"GoldPan ONNX Model Hub ({status['models_dir']})")
    table.add_column("Model ID", style="bold cyan")
    table.add_column("Role")
    table.add_column("License")
    table.add_column("Installed Variants")
    table.add_column("Valid Variants")
    for m in status["models"]:
        table.add_row(
            m["model_id"],
            m["role"],
            m["license"],
            ", ".join(m["installed_variants"]) or "-",
            ", ".join(m["valid_variants"]) or "-",
        )
    console.print(table)


@models_app.command("verify")
def models_verify_cmd(
    model_id: str | None = typer.Argument(None, help="Optional catalog model ID."),
    full: bool = typer.Option(
        True,
        "--full/--fast",
        help="Recompute full streaming SHA-256 (--full, default) or manifest/size check (--fast).",
    ),
    models_dir: str | None = typer.Option(
        None, "--models-dir", help="Override local model storage directory."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Verify integrity of locally installed ONNX models (exits 1 on mismatch)."""
    from .kb import model_hub

    try:
        res = model_hub.verify_models(model_id=model_id, models_dir=models_dir, full=full)
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    if as_json:
        typer.echo(json.dumps(res, ensure_ascii=False, indent=2))
    elif res["ok"]:
        console.print(
            f"[bold green]✔ Verification passed[/bold green] "
            f"({res['checked_variants']} variant(s), mode={res['checksum_mode']})."
        )
    else:
        for fail in res["failures"]:
            console.print(f"[bold red]✖ {fail}[/bold red]")
    if not res["ok"]:
        raise typer.Exit(code=1)


@models_app.command("remove")
def models_remove_cmd(
    model_id: str = typer.Argument(..., help="Catalog model ID to remove."),
    variant: str | None = typer.Option(
        None, "--variant", help="Remove only a specific variant ('int8', 'fp16', 'fp32')."
    ),
    remove_all: bool = typer.Option(
        False, "--all", help="Remove all installed variants for this model."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
    models_dir: str | None = typer.Option(
        None, "--models-dir", help="Override local model storage directory."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Remove locally installed ONNX model weights."""
    from .kb import model_hub

    if not yes and not as_json:
        confirmed = typer.confirm(
            f"Remove model '{model_id}' ({'all variants' if (remove_all or variant is None) else variant})?"
        )
        if not confirmed:
            raise typer.Abort()
    try:
        res = model_hub.remove_model(
            model_id,
            variant=variant,
            all_variants=remove_all,
            models_dir=models_dir,
        )
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    if as_json:
        typer.echo(json.dumps(res, ensure_ascii=False, indent=2))
        return
    if res["removed"]:
        console.print(f"[bold green]✔ Removed[/bold green] {', '.join(res['removed_paths'])}")
    else:
        console.print(f"[yellow]No installed files found for '{model_id}'.[/yellow]")


@app.command("version")
def version_cmd() -> None:
    """Show GoldPan AI version."""
    typer.echo(f"GoldPan AI v{__version__}")


if __name__ == "__main__":
    app()
