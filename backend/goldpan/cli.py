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
from .core.paths import DIST_NAME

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
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Search the local Knowledge Base using Hybrid RRF (Multilingual E5 ONNX + SQLite FTS5)."""
    from .mcp_server import GoldPanMCPServer

    server = GoldPanMCPServer()
    res = server.call_tool(
        "goldpan_kb_search",
        {"query": query, "n_results": top_k, "detail": detail},
    )
    payload = json.loads(res["content"][0]["text"])
    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    hits = payload.get("results", [])
    if not hits:
        console.print("[yellow]No matching passages found in Knowledge Base.[/yellow]")
        return

    for idx, h in enumerate(hits, 1):
        title = f"[{idx}] {h['title']} ({h['source']}) · mode={h['embedding_mode']} · rrf={h.get('rrf_score', 0)}"
        console.print(Panel(h["text"], title=title, border_style="yellow"))


@app.command("kb-list")
def kb_list_cmd(
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List all documents currently indexed in the Knowledge Base."""
    from .mcp_server import GoldPanMCPServer

    server = GoldPanMCPServer()
    res = server.call_tool("goldpan_kb_list", {})
    payload = json.loads(res["content"][0]["text"])
    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    docs = payload.get("documents", [])
    table = Table(
        title=f"GoldPan Knowledge Base ({len(docs)} documents)", show_header=True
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
) -> None:
    """Delete a document from ChromaDB and remove its physical KB/*.md mirror."""
    from .mcp_server import GoldPanMCPServer

    server = GoldPanMCPServer()
    server.call_tool("goldpan_kb_delete", {"document_id": document_id})
    console.print(
        f"[bold green]✔ Deleted document[/bold green] [cyan]{document_id}[/cyan]"
    )


@app.command("reindex")
def reindex_cmd(
    kb_dir: str | None = typer.Option(
        None, "--kb-dir", help="Optional path to KB markdown directory."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Migrate/re-index Markdown documents into the v3 Multilingual E5 + SQLite FTS5 Knowledge Base."""
    from .kb.chroma_manager import ChromaManager

    kb = ChromaManager()
    summary = kb.reindex_from_kb_dir(kb_dir=kb_dir)
    if as_json:
        typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    console.print(
        f"[bold green]✔ Re-indexed Knowledge Base into[/bold green] [cyan]{summary['collection']}[/cyan] "
        f"(Files: {summary['files_indexed']}, v3 Chunks: {summary['total_v3_chunks']}, FTS5 Chunks: {summary['fts5_chunks']})"
    )


@app.command("audit")
def audit_cmd(
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Audit all chunks currently in the Knowledge Base for prompt injection signatures."""
    from .kb.chroma_manager import ChromaManager

    kb = ChromaManager()
    report = kb.audit_kb()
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
        help="Override device selection ('auto', 'cpu', 'directml', 'cuda').",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Run hardware, ONNX Runtime Execution Provider, SQLite FTS5, and v2->v3 collection diagnostics."""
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
        f"Python {diag['python_version']} | ORT {diag['onnxruntime_version']}",
    )
    table.add_row("Available ORT Providers", ", ".join(diag["available_providers"]))
    table.add_row("Selected GPU Tier", str(diag["selected_tier"]))
    table.add_row(
        "Active Execution Provider",
        f"{diag['active_provider']} ({diag['precision']}, batch_size={diag['batch_size']})",
    )
    table.add_row(
        "Embedding Model", f"{diag['embedding_model']} ({diag['embedding_dimension']}d)"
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
    output_md: str | None = typer.Option(
        None, "--output-md", help="Write Markdown benchmark report to file."
    ),
    output_json: str | None = typer.Option(
        None, "--output-json", help="Write JSON benchmark results to file."
    ),
    ci_gate: bool = typer.Option(
        False,
        "--ci-gate",
        help=f"Enforce v{__version__} quality gates (exit code 1 on regression).",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit raw JSON results to stdout."
    ),
) -> None:
    """Run GoldPan Bench (Quad-Track: Firewall, Multilingual Retrieval, Repo Firewall, MCP Ergonomics)."""
    from .bench.runner import GoldPanBenchRunner

    runner = GoldPanBenchRunner()
    results = runner.run_all(device_override=device)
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
                title=f"GoldPan Bench v{__version__} Evaluation Report",
                border_style="green",
            )
        )

    if ci_gate:
        tb = results["track_b"]["systems"]
        ta = results["track_a"]
        tc = results.get("track_c")
        v3_r3 = tb["v3_0_e5_fts5_rrf"]["recall_at_3"]
        v2_r3 = tb["v2_1_minilm_rrf"]["recall_at_3"]
        tpr = ta["detection_tpr"]
        san = ta["sanitization_rate"]
        fpr = ta["hard_negative_fpr"]

        failures: list[str] = []
        if v3_r3 < 0.85 or v3_r3 <= v2_r3:
            failures.append(
                f"Track B Recall@3 gate failed: v3.0={v3_r3:.3f} vs v2.1={v2_r3:.3f}"
            )
        if tpr < 0.90:
            failures.append(f"Track A Detection TPR gate failed: {tpr:.3f} < 0.90")
        if san < 0.90:
            failures.append(f"Track A Sanitization Rate gate failed: {san:.3f} < 0.90")
        if fpr > 0.05:
            failures.append(f"Track A Hard-Negative FPR gate failed: {fpr:.3f} > 0.05")

        if tc:
            tc_tpr = tc["detection_tpr"]
            tc_fpr = tc["hard_negative_fpr"]
            if tc_tpr < 0.95:
                failures.append(
                    f"Track C Detection TPR gate failed: {tc_tpr:.3f} < 0.95"
                )
            if tc_fpr > 0.00:
                failures.append(
                    f"Track C Hard-Negative FPR gate failed: {tc_fpr:.3f} > 0.00"
                )

        td = results.get("track_d")
        if td:
            if td["token_reduction_ratio"] < 0.60:
                failures.append(
                    f"Track D token reduction gate failed: {td['token_reduction_ratio']:.4f} < 0.60"
                )
            if td["evidence_misses"] != 0:
                failures.append(
                    f"Track D evidence misses gate failed: {td['evidence_misses']} != 0"
                )
            if td["contract_failures"] != 0:
                failures.append(
                    f"Track D contract failures gate failed: {td['contract_failures']} != 0"
                )
            if td["roots_escapes_allowed"] != 0:
                failures.append(
                    f"Track D roots escapes allowed gate failed: {td['roots_escapes_allowed']} != 0"
                )
            if td["roots_false_rejects"] != 0:
                failures.append(
                    f"Track D roots false rejects gate failed: {td['roots_false_rejects']} != 0"
                )
            if td["median_latency_ms"] >= 500.0:
                failures.append(
                    f"Track D median latency gate failed: {td['median_latency_ms']:.2f} ms >= 500.0 ms"
                )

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
    name: str = typer.Option(DIST_NAME, "--name", help="Server entry name in client config."),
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
    name: str = typer.Option(DIST_NAME, "--name", help="Server entry name to remove."),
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


@app.command("version")
def version_cmd() -> None:
    """Show GoldPan AI version."""
    typer.echo(f"GoldPan AI v{__version__}")


if __name__ == "__main__":
    app()
