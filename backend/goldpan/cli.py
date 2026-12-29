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
from .bench.runner import GoldPanBenchRunner
from .kb.chroma_manager import ChromaManager
from .kb.onnx_embedder import collect_doctor_diagnostics
from .mcp_server import GoldPanMCPServer
from .scan import CodeScanner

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
    target_dir: str = typer.Argument(
        ".", help="Directory or repository to scan for prompt injection payloads."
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

    scanner = CodeScanner(
        root_dir=target_dir,
        mode=mode,
        profile=profile,
        out_dir=out_dir,
        include_patterns=include,
        exclude_patterns=exclude,
        max_file_kb=max_file_kb,
    )
    report = scanner.scan()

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


@app.command("mcp")
def mcp_cmd() -> None:
    """Start the GoldPan Model Context Protocol (MCP) server over stdio."""
    from .mcp_server import main as run_mcp

    run_mcp()


@app.command("version")
def version_cmd() -> None:
    """Show GoldPan AI version."""
    typer.echo(f"GoldPan AI v{__version__}")


if __name__ == "__main__":
    app()
