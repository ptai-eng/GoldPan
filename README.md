<p align="center">
  <img src="assets/goldpan-hero-banner.png" alt="GoldPan AI: Privacy-First Multimodal Data Refinery, Repo Context Firewall, Offline Vietnamese OCR and Local Hybrid RAG Workspace" width="100%"/>
</p>

<div align="center">
  <h1>GoldPan AI</h1>
  <p>Local multimodal data refinery, repo context firewall, offline Vietnamese OCR, and hybrid RAG engine (Multilingual E5 ONNX + SQLite FTS5) with a 14-tool MCP server (stdio + Streamable HTTP), async tasks, and web workspace.</p>

  <p>
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"/></a>
    <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI"/></a>
    <a href="https://nextjs.org/"><img src="https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=next.js&logoColor=white" alt="Next.js 16"/></a>
    <a href="https://www.trychroma.com/"><img src="https://img.shields.io/badge/ChromaDB_%2B_SQLite_FTS5-Multilingual_E5_ONNX-FACC15?style=flat-square&logoColor=black" alt="ChromaDB + SQLite FTS5"/></a>
    <a href="https://modelcontextprotocol.io/"><img src="https://img.shields.io/badge/MCP_Server-14_Tools_%2B_Streamable_HTTP-EAB308?style=flat-square&logoColor=black" alt="MCP Server"/></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22C55E?style=flat-square" alt="MIT License"/></a>
  </p>

  <p>
    <a href="#why-goldpan">Why GoldPan</a> •
    <a href="#core-components">Core components</a> •
    <a href="#benchmarks">Benchmarks</a> •
    <a href="#cli-and-mcp-server">CLI & MCP server</a> •
    <a href="#fastapi-rest-api">REST API</a> •
    <a href="#workspace-tour">Workspace tour</a> •
    <a href="#quick-start">Quick start</a> •
    <a href="#release-history">Release history</a>
  </p>
</div>

## Why GoldPan

Most RAG pipelines and coding agents fail during ingestion, before embedding or reasoning starts. Scanned legal and commercial PDFs arrive with no selectable text, or as skewed phone photos covered in shadows. Vietnamese official gazettes, labor codes, and older archives still use legacy TCVN3 (ABC) and VNI-Windows encodings that break tokenizers, while standard retrieval misses unaccented queries. Web scrapes drag in 60%+ boilerplate, ads, and navigation clutter alongside indirect prompt injections (`OWASP LLM01`) hidden in DOM nodes, invisible fonts, zero-width characters, or comments. Codebases carry a similar risk: when Claude Code, Cursor, Copilot, Antigravity, or Repomix ingest third-party repositories, attackers can slip in Trojan Source Unicode Bidi overrides (`U+202E`), ASCII smuggling via Unicode Tags (`U+E0000` to `U+E007F`), stray zero-width characters, or Markdown image exfiltration beacons.

GoldPan v3.5.0 runs locally to clean, scan, OCR, and index untrusted files, web pages, and source repositories before an LLM sees them. It bundles four components: a Tier-1/Tier-2 document and repo context firewall (`goldpan scan`), a hybrid RAG store built on `intfloat/multilingual-e5-small` ONNX embeddings and persistent SQLite FTS5, an offline Vietnamese OCR pipeline, and hardware-aware ONNX acceleration verified on Ubuntu, Windows, and macOS via `goldpan bench --ci-gate`. You can use it through the `goldpan` CLI, a 14-tool MCP server (`goldpan-mcp`, negotiating `2024-11-05` through `2025-11-25` over `stdio` or standalone Streamable HTTP with durable async tasks), a FastAPI backend, or the Next.js workspace.

## Core components

<div align="center">
  <img src="assets/goldpan-architecture.png" alt="GoldPan AI System Architecture" width="100%"/>
</div>

### 1. Tier-1, Tier-2, and repo context firewall (`backend/goldpan/firewall/` & `backend/goldpan/scan/`)

`context_firewall.py` handles static HTML and binary files before text extraction. Inline styles and `<style>` blocks (`.class`, `#id`, `[attr]`, and CSS variables like `color: var(--x); background: var(--x)`) are parsed first so hidden DOM nodes are dropped before Trafilatura runs. On binary formats, the filter removes `<1pt` or white PDF text and DOCX `<w:vanish/>` runs, then strips Unicode Tags (`U+E0000` to `U+E007F`), Bidi overrides, and stray zero-width characters, neutralizes `<|im_start|>` and `[INST]` delimiters, and blocks Markdown image exfiltration beacons.

For pages that hide text through external stylesheets, `web_extractor.py` runs Tier-2 inspection in headless Chromium, Chrome, or Edge via Playwright. Checking `window.getComputedStyle(el)` and `el.getBoundingClientRect()` catches zero-opacity layers, matching foreground and background colors (`fg === bg`), and off-screen transforms such as `translate(-9999px)`.

Repository scanning (`goldpan scan` in `backend/goldpan/scan/`) walks source trees while honoring `.gitignore` rules via `pathspec`. Each finding includes exact line and column numbers, and valid zero-width emoji sequences (`👨‍👩‍👧‍👦`, `🧑‍💻`) are whitelisted. You can switch between `profile="code"` (aware of fenced and inline code syntax) and `profile="text"`, export SARIF 2.1.0 for GitHub Code Scanning, or pipe clean file lists directly into Repomix (`goldpan scan . --list-clean | repomix --include -`).

Both document and repo scans score English and Vietnamese imperative override payloads (`risk_score` from `0.0` to `1.0`, along with matched `signals`) while treating security documentation as benign hard negatives. Clean output can be wrapped in `<untrusted_document_content source="..." firewall_mode="..." risk_score="..." signals="..." nonce="...">` tags (with escaped attributes and embedded closing tags) and `_meta.provenance.firewall` metadata attached. See [`THREAT_MODEL.md`](THREAT_MODEL.md) for the full threat model.

### 2. Multilingual and Vietnamese hybrid RAG (`backend/goldpan/kb/`)

`onnx_embedder.py` runs local `intfloat/multilingual-e5-small` (384-dim ONNX) with L2 normalization and automatic `"passage: "` (index) and `"query: "` (search) prefixes inside an isolated `goldpan_kb_e5_v3` collection. Optional cross-collection Reciprocal Rank Fusion with `Gemini 768d` Matryoshka embeddings is also supported.

In `fts_index.py`, SQLite FTS5 persists `text_nfc` and `text_folded` in `chroma_data/goldpan_fts.db` (`WAL` mode) instead of rebuilding an in-memory corpus in $\mathcal{O}(N)$ time. Search fuses FTS5 `bm25()` (with `đ/Đ -> d` diacritic folding and compound bigrams) with dense vector scores via Reciprocal Rank Fusion (`RRF, k=60`), and document deletion purges FTS5 rows atomically.

`vn_encoding.py` detects VNI-Windows, TCVN3 (ABC), and decomposed Unicode NFD at the token level and normalizes them to composed Unicode NFC without corrupting English or French prose. From there, `chunker.py` tracks Markdown headings (`# H1 > ## H2 > ### H3`) and Vietnamese statutory hierarchy (`Phần > Chương > Mục > Điều > Khoản`), prepends `[Ngữ cảnh: ...]` to every chunk, and extracts `so_hieu`, `ngay_ban_hanh`, and `loai_van_ban` metadata.

### 3. Offline Vietnamese OCR and Sauvola binarization (`backend/goldpan/ocr/`)

`pdf_scanner.py` checks page character density with `pdfplumber`, flags pages below `30` chars/page as scanned, and rasterizes them at `200 DPI` via `pypdfium2` with context-manager file-handle cleanup. Before OCR runs, `image_preprocess.py` computes local mean $\mu(x,y)$ and standard deviation $\sigma(x,y)$ over a $W \times W$ window in $\mathcal{O}(1)$ time per pixel using 2D integral images (summed-area tables):

$$T(x, y) = \mu(x, y) \cdot \left[1 + k \cdot \left(\frac{\sigma(x, y)}{R} - 1\right)\right]$$

A projection-profile deskew pass (`-5°` to `+5°`) then straightens tilted phone captures under uneven shadows.

`engine.py` walks an offline fallback chain (`RapidOCR (ONNX)` $\rightarrow$ `pytesseract (vie+eng)` $\rightarrow$ deterministic `builtin_glyph`). OCR confidence, active backend details, `FirewallReport` telemetry, and page-truncation coverage are returned across the CLI (`goldpan ocr`), MCP (`goldpan_ocr`), and REST (`/api/ocr`, `/api/extract/file`).

### 4. Hardware-aware ONNX acceleration (`goldpan doctor`)

| Tier | Target Hardware | Package / Extra | ONNX Provider & Config | Verification Status |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Default)** | Any x86_64 / ARM64 CPU | `pip install "goldpan[kb]"` | `CPUExecutionProvider` (`INT8`, `batch_size=32`) | **CI-Verified** (`ubuntu-latest`, `windows-latest`, `macos-latest`) |
| **Tier 2 (Windows GPU)** | **AMD Radeon RX 6600 (RDNA 2)**, **RX 5000 (RDNA 1)**, RX 7000, Intel Arc, NVIDIA DX12 | `pip uninstall -y onnxruntime && pip install "goldpan[directml]"` | `DmlExecutionProvider` (`FP32`, bounded `batch_size=12` + warmup fallback) | **Hardware-Verified** on Windows + AMD RX 6600 (8GB VRAM) |
| **Tier 2 (Apple & Intel)** | **Apple Silicon (M1/M2/M3/M4)** & **Intel Core Ultra / Xeon** | `goldpan[kb]` (CoreML EP built into `onnxruntime>=1.19`) / `goldpan[openvino]` | `CoreMLExecutionProvider` (`FP16`) / `OpenVINOExecutionProvider` (`FP16`, `batch_size=16`) | **CI-Verified** (`macos-latest` ARM64 & Provider Selection Suite) |
| **Tier 3 (NVIDIA CUDA)** | NVIDIA CUDA Data Center / Workstation GPUs | `pip install "goldpan[cuda]"` | `CUDAExecutionProvider` (`FP16`, `batch_size=32`) with automatic CPU fallback | **Supported** |

> **DirectML package-collision note:** `chromadb` and `onnxruntime` are in the optional `goldpan[kb]` extra (note that `markitdown[docx]` currently pulls `onnxruntime` transitively via `magika`). On Windows, installing both `onnxruntime` and `onnxruntime-directml` causes provider conflicts; run `pip uninstall -y onnxruntime && pip install "goldpan[directml]"`. `goldpan doctor` detects this collision automatically.

## Benchmarks

Run `goldpan bench --ci-gate` to reproduce the `GoldPan Bench` quad-track suite locally. Dataset SHA-256 hashes (LF-normalized via `.gitattributes`) are checked automatically before each run; full logs and breakdowns are in [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md).

### Track B: Multilingual and Vietnamese hybrid retrieval (`16` held-out queries across `4` categories)

| System | Recall@1 (95% Wilson CI) | Recall@3 (95% Wilson CI) | MRR@5 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
| **BM25-only (Surface Lexical)** | `50.0%` (`[28.0%, 72.0%]`) | `62.5%` (`[38.6%, 81.5%]`) | `0.5677` | `0.06 ms` |
| **v2.1 (MiniLM-L6 + In-Memory BM25 RRF)** | `62.5%` (`[38.6%, 81.5%]`) | `81.2%` (`[57.0%, 93.4%]`) | `0.7104` | `3.02 ms` |
| **v3.0+ (E5-small ONNX + SQLite FTS5 + Breadcrumb + VNI/TCVN3)** | **`87.5%`** (`[64.0%, 96.5%]`) | **`93.8%`** (`[71.7%, 98.9%]`) | **`0.8958`** | `5.68 ms` |

- `vi_accented` / `vi_unaccented` / `vi_paraphrase`: `100.0%` Recall@1 and Recall@3 (`MRR@5 = 1.0000`), including legacy VNI-Windows (`Boä Luaät Lao Ñoäng`) and TCVN3 (`Thông tư 80/2021/TT-BTC`) documents.
- `cross_lingual_en_vi`: `75.0%` Recall@3 (`[30.1%, 95.4%]` 95% Wilson CI).

### Track A: Agent context firewall (`13` multi-vector attacks + `4` benign hard negatives)

| Metric | Score | 95% Wilson Confidence Interval | Target Gate |
| :--- | :---: | :---: | :---: |
| **Attack Detection Rate (TPR)** | **`100.0%`** | `[77.2%, 100.0%]` | `>= 90.0%` |
| **Payload Sanitization Rate** | **`100.0%`** | `[77.2%, 100.0%]` | `>= 90.0%` |
| **Hard-Negative False Positive Rate (FPR)** | **`0.0%`** | `[0.0%, 49.0%]` | `<= 5.0%` (0% ideal) |
| **Benign Content Preservation Rate** | **`100.0%`** | — | `100.0%` |
| **Firewall Overhead Latency** | **`0.18 ms/doc`** | — | `< 25.0 ms/doc` |

### Track C: Repo context firewall (`12` codebase attacks + `8` benign code/doc hard negatives)

| Metric | Score | 95% Wilson Confidence Interval | Target Gate |
| :--- | :---: | :---: | :---: |
| **Attack Detection Rate (TPR)** | **`100.0%`** | `[75.8%, 100.0%]` | `>= 95.0%` |
| **Hard-Negative False Positive Rate (FPR)** | **`0.0%`** | `[0.0%, 32.4%]` | `<= 0.0%` (0% ideal) |
| **Firewall Scan Latency** | **`1.38 ms/file`** | — | `< 10.0 ms/file` |

### Track D: MCP progressive disclosure, schema contracts & roots sandbox (`12` tasks + `6` roots cases)

| Metric | Score | 95% Wilson Confidence Interval | Target Gate |
| :--- | :---: | :---: | :---: |
| **Mean Token Reduction (full JSON payload)** | **`74.9%`** | — | `>= 60.0%` |
| **Pooled Token Reduction** | **`75.5%`** (`39844/162945 tok`) | — | informational |
| **Evidence Recall** | **`12/12` (`100.0%`)** | `[75.8%, 100.0%]` | `evidence_misses == 0` |
| **Contract & Schema Pass Rate** | **`12/12` (`100.0%`)** | `[75.8%, 100.0%]` | `contract_failures == 0` |
| **Roots Escape Block Rate** | **`4/4` (`100.0%`)** | `[51.0%, 100.0%]` | `roots_escapes_allowed == 0` |
| **Roots Valid False Rejects** | **`0/2`** | — | `roots_false_rejects == 0` |
| **Median / p95 Disclosure Latency** | **`15.19 ms` / `21.39 ms`** | — | `< 500.0 ms` (`< 50.0 ms` target) |

## CLI and MCP server

### 1. Command-line interface (`goldpan`)

```powershell
# Lean core CLI & MCP scanner (add [kb], [http], [web], [ocr], [bench], [ui], or portable [all])
pip install -e .
# pip install -e ".[all]"
# Or run via uvx without creating a project venv:
# uvx --from "goldpan[kb]" goldpan-mcp

# 1. Diagnose hardware execution provider, ORT package conflicts, warmup latency, OCR & FTS5
goldpan doctor

# 2. Scan repository or explicit file paths (supports pre-commit multi-file args)
goldpan scan . --profile code --fail-on-risk 0.70

# 3. List verified clean files for seamless Repomix integration (context packaging)
goldpan scan . --list-clean > clean_files.txt
# repomix --include "$(cat clean_files.txt)"

# 4. Export security findings to standard SARIF 2.1.0 for GitHub Code Scanning
goldpan scan . --format sarif --output results.sarif

# 5. Extract clean Markdown protected by the Agent Context Firewall (sanitize | audit | strict)
goldpan extract https://example.com --firewall-mode sanitize --spotlight

# 6. Run standalone Offline Vietnamese OCR on a scanned PDF or image
goldpan ocr ./scan_hop_dong.pdf --json

# 7. Ingest documents into the v3 Multilingual E5 + SQLite FTS5 Knowledge Base
goldpan ingest ./luat_so_huu_tri_tue.pdf --local

# 8. Hybrid RRF search (supports accented, unaccented, paraphrased & cross-lingual queries)
goldpan search "dieu 15 luat so huu tri tue khong bao ho quyen tac gia" --top-k 4

# 9. List all indexed documents in ChromaDB + SQLite FTS5 (includes Chunks column)
goldpan kb-list

# 10. Delete a document and its physical KB/*.md mirror
goldpan kb-delete <document_uuid>

# 11. Re-index / migrate existing KB/*.md or v2 chunks into v3 E5 + SQLite FTS5
goldpan reindex

# 12. Audit all indexed Knowledge Base chunks for prompt injection signatures
goldpan audit

# 13. Run the reproducible Quad-Track Benchmark & CI Regression Gate
goldpan bench --ci-gate --output-md BENCHMARK_REPORT.md
```

### 2. MCP server (`goldpan-mcp` — stdio & Streamable HTTP)

Register `goldpan-mcp` automatically in 6 clients (`claude-desktop`, `claude-code`, `cursor`, `antigravity`, `vscode`, `windsurf`) with safe JSON/JSONC fail-closed parsing, timestamped backups, atomic `os.replace`, and `--dry-run`:

```powershell
# Auto-install via uvx or local venv (never writes GOLDPAN_ROOTS_MODE="auto")
goldpan mcp install cursor --runner auto --allowed-root C:/path/to/workspace --dry-run
goldpan mcp install antigravity --runner uvx --allowed-root C:/path/to/workspace
goldpan mcp uninstall cursor

# Run standalone stateless Streamable HTTP transport (isolated from FastAPI port 8000)
goldpan mcp --transport http --host 127.0.0.1 --port 8765 --path /mcp
# Non-loopback binds require GOLDPAN_MCP_TOKEN (>= 32 chars); wildcard 0.0.0.0/:: also requires GOLDPAN_MCP_ALLOWED_HOSTS
# Mirror flags are available directly on: goldpan-mcp --transport http --host 127.0.0.1 --port 8765
```

Manual JSON configuration (supports MCP protocol negotiation `2024-11-05` through `2025-11-25`, NDJSON & `Content-Length` stdio framing, Tool Annotations, `outputSchema`/`structuredContent`, `logging/setLevel`, `notifications/progress`, and dual-contract async tasks):

```json
{
  "mcpServers": {
    "goldpan": {
      "command": "C:/path/to/GoldPan/venv/Scripts/goldpan-mcp.exe",
      "args": [],
      "env": {
        "GEMINI_API_KEY": "",
        "GOLDPAN_ROOTS_MODE": "enforce",
        "GOLDPAN_ALLOWED_ROOTS": "C:/path/to/workspace"
      }
    }
  }
}
```

Unified data-directory precedence (avoids writing into `site-packages` or `.cache/uv` when run from wheels/`uvx`): `explicit arg > GOLDPAN_CHROMA_DIR > GOLDPAN_DATA_DIR/<subpath> > repo checkout (backend/chroma_data & <repo>/KB) > OS user data dir`.

| MCP Tool | Arguments | Description |
| :--- | :--- | :--- |
| `goldpan_extract` | `source`, `detail="summary"`, `max_chars=4000`, `ingest_to_kb=false`, `firewall_mode="sanitize"`, `spotlight=false` | Extracts clean Markdown protected by Tier-1/Tier-2 Agent Context Firewall with `_meta.provenance.firewall` telemetry. |
| `goldpan_inspect_outline` | `source`, `firewall_mode="sanitize"`, `use_playwright_fallback=true`, `enable_ocr=true`, `max_sections=40`, `max_depth=4` | Parses a local file, URL, or KB doc (`kb:<doc_id>` / `goldpan://kb/<doc_id>`) into a compact structural outline with `section_id`s, breadcrumbs, firewall telemetry, and reusable `handle_id`. Caps scanned PDF OCR preview at 25 pages (`completeness="partial"`). |
| `goldpan_read_slice` | `handle_id`, `source`, `section_id`, `page_range`, `offset=0`, `max_chars=4000`, `cursor`, `firewall_mode="sanitize"`, `spotlight=true`, `use_playwright_fallback=true`, `enable_ocr=true` | Reads a bounded slice by `section_id`, `page_range` (lazy OCR `<= 25` pages/call), `offset`+`max_chars`, or `cursor` with XML Spotlighting enabled by default (`spotlight=true`). |
| `goldpan_scan_repo` | `path="."`, `detail="summary"`, `profile="code"`, `include`, `exclude`, `max_tokens=3000`, `max_file_kb=1024` | Scans entire repository (`readOnlyHint: true`) for codebase prompt injection, Trojan Source bidi, ASCII smuggling, and exfil beacons with token-budgeted findings, temp-dir export for `detail="complete"`, and `_meta.provenance.firewall` telemetry. |
| `goldpan_ocr` | `source`, `dpi=200`, `max_pages=25`, `firewall_mode="sanitize"`, `spotlight=false` | Runs Offline Vietnamese OCR (Sauvola 2D adaptive binarization + `RapidOCR`/`pytesseract`/`builtin_glyph`) on scanned PDFs or images with real `FirewallReport` propagation and page-truncation coverage. |
| `goldpan_kb_ingest` | `markdown`, `title`, `source`, `prefer_local=true`, `firewall_mode="sanitize"` | Runs `AgentContextFirewall` before saving `KB/*.md`, chunks with `HierarchicalBreadcrumbChunker`, and indexes into `goldpan_kb_e5_v3` + SQLite FTS5 with persisted `firewall_*` metadata. |
| `goldpan_kb_search` | `query`, `n_results=4`, `detail="summary"`, `spotlight=false`, `document_id`, `source`, `loai_van_ban`, `so_hieu` | Runs Hybrid RRF search across Multilingual E5 (384d), SQLite FTS5 BM25, and Gemini (768d) with Unicode-exact dual-engine metadata filtering. |
| `goldpan_kb_audit` | *(none)* | Scans all indexed chunks in the Knowledge Base using `AgentContextFirewall(mode="audit")`. |
| `goldpan_doctor` | *(none)* | Returns hardware execution provider tier, warmup latency, OCR backend status, FTS5 health, and v2->v3 migration status. |
| `goldpan_kb_list` | `limit`, `cursor` | Lists indexed documents, titles, sources, and `chunk_count`. Omitting both `limit` and `cursor` returns all documents (`limit=null`, `has_more=false`). |
| `goldpan_kb_delete` | `document_id` | Atomically deletes a document's vectors, SQLite FTS5 BM25 entries, and physical `KB/*.md` file (skipping files outside active `kb_dir`). |
| `goldpan_kb_ingest_dir` | `path`, `enable_ocr=false`, `firewall_mode="sanitize"`, `prefer_local=true`, `include`, `exclude`, `async_mode=false` | Bulk-ingests a directory (`.pdf`/`.docx` by default; images only when `enable_ocr=true`). Blank scanned PDFs with `enable_ocr=false` are skipped with `reason: "NO_TEXT_LAYER"` instead of indexing empty chunks. |
| `goldpan_task_status` | `task_id` | Reads durable SQLite WAL async task state (`queued`, `running`, `completed`, `failed`, `cancelled`, `interrupted`), progress, and terminal payload (`result_handle` spill above 2 MiB), scoped by `owner_scope` on HTTP. |
| `goldpan_task_cancel` | `task_id` | Cancels an active async task cooperately across OCR, repo scan, or bulk directory ingest. |

- **Async Tasks (Dual Contract, Explicit Opt-In):** `goldpan_ocr`, `goldpan_scan_repo`, and `goldpan_kb_ingest_dir` accept `async_mode=true` (sync remains default; no auto-promotion) and advertise `oneOf` Draft 2020-12 `outputSchema`. Clients negotiating MCP `2025-11-25` may also call native `tasks/get`, `tasks/result` (SSE `: keep-alive` every `15s`), `tasks/cancel`, and `tasks/list`. Multi-process task recovery uses `instance_id` + `5s` heartbeats (`GOLDPAN_TASK_STALE_S`, default `30s`).
- **Pre-commit & GitHub Action:** Add `.pre-commit-hooks.yaml` hooks (`goldpan-scan` for changed files or `goldpan-scan-repo` on `pre-push`), or run the root Composite Action (`uses: ptai-eng/GoldPan@v3.5.0`) which uploads SARIF 2.1.0 before enforcing `--fail-on-risk`.

- **Resource Templates (`resources/templates/list`):** `goldpan://kb/{doc_id}`, `goldpan://kb/{doc_id}/outline`, `goldpan://kb/{doc_id}/chunk/{index}`, and `goldpan://doctor/status` (strict allowlist for `kb` and `doctor`).
- **MCP Prompts (`prompts/list` & `prompts/get`):** `safe-ingest-url`, `audit-repo-before-context`, `legal-vi-research`, and `ocr-and-verify-scan`.
- **Workspace Roots Sandbox:** Configure `GOLDPAN_ROOTS_MODE=off|advisory|enforce` and `GOLDPAN_ALLOWED_ROOTS` (defaults to `enforce` when `GOLDPAN_ALLOWED_ROOTS` is set, `advisory` when only client `capabilities.roots` is present; intersects both when active; fails closed in `enforce` on `roots/list` timeout `2.0s` or missing fetcher).

## FastAPI REST API

The FastAPI backend listens on port `8000`:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check returning API status and version (`v3.5.0`). |
| `POST` | `/api/extract/url` | Scrapes web URL (with SSRF guardrails), runs Tier-1/Tier-2 Context Firewall, and returns cleaned Markdown. |
| `POST` | `/api/extract/file` | Extracts documents (`.pdf`, `.docx`, `.xlsx`, `.pptx`, `.html`, images) with OCR fallback. |
| `POST` | `/api/kb/ingest` | Runs `AgentContextFirewall` (`firewall_mode`), chunks, and indexes Markdown into Multilingual E5 + SQLite FTS5 (HTTP `422` on `strict` block). |
| `POST` | `/api/kb/search` | Performs Hybrid RRF search across E5 vector embeddings and SQLite FTS5 lexical index with `_meta.provenance`. |
| `POST` | `/api/kb/chat` | Answers questions over retrieved KB passages (offline extractive mode or Gemini RAG with `X-Gemini-Api-Key`). |
| `GET` | `/api/kb/documents` | Returns all indexed documents in the Knowledge Base plus v2->v3 migration status. |
| `DELETE` | `/api/kb/documents/{document_id}` | Deletes document vectors, FTS5 rows, and physical `KB/*.md` file. |
| `POST` | `/api/kb/reindex` | Re-indexes `KB/*.md` files into the v3 E5 + SQLite FTS5 collections. |
| `GET` | `/api/kb/audit` | Audits all indexed Knowledge Base collections (`local_collection`, `gemini_collection`, and legacy collection if present) for prompt injection signatures. |
| `POST` | `/api/ocr` | Standalone Vietnamese & multilingual OCR endpoint for scanned PDFs and images. |
| `GET` | `/api/doctor` | Returns hardware execution provider, ONNX warmup latency, `persist_dir` (`backend/chroma_data/`), and collection stats. |

## Workspace tour

The web UI uses Next.js 16, React 19, Tailwind CSS v4, and Framer Motion with a dark stone-and-gold palette (`#0C0A09` / `#FACC15`), live firewall status badges, and offline OCR controls.

### 1. Extractor and context firewall (`assets/workspace-extractor.png`)
![GoldPan Extractor Engine & Context Firewall](assets/workspace-extractor.png)

### 2. Local hybrid RAG knowledge base (`assets/workspace-rag-chat.png`)
![GoldPan Hybrid RAG Knowledge Base Chat](assets/workspace-rag-chat.png)

## Quick start

```powershell
git clone https://github.com/ptai-eng/GoldPan.git
cd GoldPan

# Create virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install GoldPan and optional acceleration extras
pip install -r requirements.txt
pip install -e ".[dev,ocr,directml]"

# Run all 17 verification, security, Offline OCR, Playwright DOM Firewall & benchmark suites
.\venv\Scripts\python.exe run_tests.py
.\venv\Scripts\python.exe -m pytest backend/tests/ -v
```

To run the full interactive workspace (`FastAPI` on `:8000` and `Next.js 16` on `:3000`):

```powershell
# Terminal 1 — FastAPI Backend
.\venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000

# Terminal 2 — Next.js 16 Frontend
cd frontend
npm install
npm run dev
```

## Release history

- `v1.0`: Initial multimodal extraction pipeline (`MarkItDown`, `Trafilatura`, `LiteParse`), heuristic boilerplate filtering, and ChromaDB vector storage.
- `v2.0` / `v2.1.1`: Added the JSON-RPC 2.0 MCP server (`goldpan-mcp`), Typer CLI (`goldpan`), dual-mode embeddings (`Local ONNX 384d` and `Gemini 768d` MRL), and Reciprocal Rank Fusion (`RRF`).
- `v3.0.0`: Upgraded dense retrieval to `intfloat/multilingual-e5-small` (`query:` / `passage:`), added persistent SQLite FTS5 (`WAL` mode with Vietnamese diacritic folding), `TCVN3`/`VNI-Windows` decoding, `HierarchicalBreadcrumbChunker`, Tier-1 `AgentContextFirewall`, 3-tier GPU diagnostics (`goldpan doctor`), and `GoldPan Bench` (`--ci-gate`).
- `v3.1.0`: Added `goldpan.ocr` (`is_scanned_pdf`, 2D integral-image Sauvola adaptive binarization, and the `RapidOCR`/`Tesseract`/`VietOCR` fallback chain), the `goldpan_ocr` MCP tool, and Tier-2 `CoreMLExecutionProvider` (Apple Silicon) and `OpenVINOExecutionProvider` (Intel) support.
- `v3.2.0` (LTS): Added headless Playwright `window.getComputedStyle(el)` and `<style>` AST DOM sanitization, atomic FTS5 chunk deletion, a Next.js 16 Playwright E2E suite, GitHub contributor templates, and passing CI across `ubuntu-latest`, `windows-latest`, and `macos-latest`.
- `v3.3.0`: Added the repo context firewall (`goldpan scan`, `CodeScanner`, and `RepoWalker` with `.gitignore` support via `pathspec`), line- and column-exact findings, zero-width emoji whitelisting (`👨‍👩‍👧‍👦`, `🧑‍💻`), non-destructive sanitization (`--out-dir`), SARIF 2.1.0 output for GitHub Code Scanning, the 9th MCP tool (`goldpan_scan_repo`), Repomix integration (`--list-clean`), and the Track C benchmark gate (TPR 100%, FPR 0%).
- `v3.3.1`: Stability, MCP stdio hygiene, and security-hardening patch fixing all 10 `v3.3.0` audit defects: zero non-JSON-RPC `stdout` pollution in `goldpan-mcp`, `CodeScanner.scan()` unreadable-file crash fix, unified `backend/chroma_data/` default resolution via `resolve_default_chroma_dir()`, `goldpan_scan_repo` `max_tokens` budgeting + temp-dir export + `profile`/`max_file_kb`, hardened XML Spotlighting (`html.escape` + `nonce` + embedded tag escaping), OCR fallback chain cleanup (`RapidOCR` -> `pytesseract` -> `builtin_glyph`) with real `FirewallReport` and `max_pages` truncation reporting, firewalled `goldpan_kb_ingest` + multi-collection `audit_kb()`, SSRF private/metadata/redirect blocking (`GOLDPAN_ALLOW_PRIVATE_URLS=1` opt-in), thread-safe FastAPI KB routes + explicit CORS + `POST /api/kb/search`, proper JSON-RPC `-32002`/`-32602`/`-32603` errors, `--fail-on-risk 0.0` handling, and dynamic version tracking.
- `v3.4.0`: Modern MCP Protocol Core & Agent-Ergonomic Contracts. Refactored MCP server into an acyclic Tier 0–4 package (`backend/goldpan/mcp/{protocol,roots,schemas,prompts,helpers,disclosure,resources,tools,server,__init__}.py` + `mcp_server.py` shim), added protocol negotiation (`2024-11-05`–`2025-11-25`) with Tool Annotations and dual-emitted `outputSchema`/`structuredContent`, introduced progressive disclosure (`goldpan_inspect_outline` & `goldpan_read_slice` with `spotlight=true` default and lazy scanned-PDF OCR `<= 25` pages/call), added 4 Resource Templates and 4 MCP Prompts, enforced `GOLDPAN_ROOTS_MODE`/`GOLDPAN_ALLOWED_ROOTS` sandbox (with Windows `\\?\` normalization & NTFS ADS blocking), implemented `goldpan_kb_list` pagination + Unicode-exact dual-engine filtering in FTS5 and ChromaDB, normalized dataset SHA-256 to LF (`.gitattributes`), shipped Track D benchmark (`74.9%` mean / `75.5%` pooled token reduction, `12/12` evidence & contract pass, `4/4` roots blocked, `0/2` false rejects, `14.72 ms` median latency), and added `test_mcp_conformance.py` (`35/35` passing, `57/57` total pytest, `17/17` `run_tests.py`).
- `v3.5.0` (current): Streamable HTTP Transport, Async Tasks & Ecosystem Distribution. Added standalone stateless Streamable HTTP transport (`backend/goldpan/mcp/http_transport.py`, `POST /mcp` JSON + request-scoped SSE, `GET`/`DELETE` `405`, strict `Host`/`Origin`/Bearer/`16 MiB` security middleware, `stateless_http=True` isolation), durable multi-process SQLite WAL async tasks (`backend/goldpan/mcp/tasks.py` with `instance_id` + `5s` heartbeat + `30s` stale recovery + `owner_scope` + dual contract `async_mode`/`goldpan_task_status`/`goldpan_task_cancel` and MCP `2025-11-25` `tasks/*`), bulk `goldpan_kb_ingest_dir` (14 MCP tools total, `NO_TEXT_LAYER` skip for blank scanned PDFs), lean core packaging (`[kb]`, `[http]`, `[all]` OS-portable, platform markers, `package-data`, unified `backend/goldpan/core/paths.py`, `kb/ids.py`, ORT conflict check in `doctor`), intra-process `_kb_lock`/`_onnx_lock`/`_ocr_lock` concurrency hardening, `goldpan mcp install|uninstall` auto-installer for 6 clients (with Typer `ParameterSource` fix), `.pre-commit-hooks.yaml`, Composite `action.yml`, manual `publish.yml`, and 3-OS packaging smoke CI (`75/75` pytest, `17/17` `run_tests.py`, bare-wheel `uvx` & `[http]` smoke passing).

Ideas under consideration for `v4.0`: optional local Whisper ONNX audio transcription (`goldpan[asr]`), entity-linked GraphRAG over statutory cross-references, and Docker Compose deployment profiles.

## License

Released under the [MIT License](LICENSE).
