<p align="center">
  <img src="assets/goldpan-hero-banner.png" alt="GoldPan AI: Privacy-First Multimodal Data Refinery, Repo Context Firewall, Offline Vietnamese OCR and Local Hybrid RAG Workspace" width="100%"/>
</p>

<div align="center">
  <h1>GoldPan AI</h1>
  <p>Local multimodal data refinery, repo context firewall, offline Vietnamese OCR, and multi-workspace hybrid RAG engine (managed Multilingual E5 ONNX + SQLite FTS5 + optional cross-encoder reranker) with a 15-tool MCP server (stdio + Streamable HTTP), async tasks, and web workspace.</p>

  <p>
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"/></a>
    <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI"/></a>
    <a href="https://nextjs.org/"><img src="https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=next.js&logoColor=white" alt="Next.js 16"/></a>
    <a href="https://www.trychroma.com/"><img src="https://img.shields.io/badge/ChromaDB_%2B_SQLite_FTS5-Multilingual_E5_ONNX-FACC15?style=flat-square&logoColor=black" alt="ChromaDB + SQLite FTS5"/></a>
    <a href="https://modelcontextprotocol.io/"><img src="https://img.shields.io/badge/MCP_Server-15_Tools_%2B_Streamable_HTTP-EAB308?style=flat-square&logoColor=black" alt="MCP Server"/></a>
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

GoldPan v3.6.0 runs locally to clean, scan, OCR, and index untrusted files, web pages, and source repositories before an LLM sees them. It bundles four components: a Tier-1/Tier-2 document and repo context firewall (`goldpan scan`), a multi-workspace hybrid RAG store built on a SHA-256-verified ONNX model hub (`intfloat/multilingual-e5-small` + optional `mmarco-mMiniLMv2-L12-H384-v1` cross-encoder reranker + persistent SQLite FTS5 v2), an offline Vietnamese OCR pipeline, and hardware-aware ONNX acceleration verified on Ubuntu, Windows, and macOS via `goldpan bench --profile ci-deterministic --ci-gate` (and locally via `--profile real-onnx --ci-gate`). You can use it through the `goldpan` CLI, a 15-tool MCP server (`goldpan-mcp`, negotiating `2024-11-05` through `2025-11-25` over `stdio` or standalone Streamable HTTP with durable async tasks), a FastAPI backend, or the Next.js workspace.

## Core components

<div align="center">
  <img src="assets/goldpan-architecture.png" alt="GoldPan AI System Architecture" width="100%"/>
</div>

### 1. Tier-1, Tier-2, and repo context firewall (`backend/goldpan/firewall/` & `backend/goldpan/scan/`)

`context_firewall.py` handles static HTML and binary files before text extraction. Inline styles and `<style>` blocks (`.class`, `#id`, `[attr]`, and CSS variables like `color: var(--x); background: var(--x)`) are parsed first so hidden DOM nodes are dropped before Trafilatura runs. On binary formats, the filter removes `<1pt` or white PDF text and DOCX `<w:vanish/>` runs, then strips Unicode Tags (`U+E0000` to `U+E007F`), Bidi overrides, and stray zero-width characters, neutralizes `<|im_start|>` and `[INST]` delimiters, and blocks Markdown image exfiltration beacons.

For pages that hide text through external stylesheets, `web_extractor.py` runs Tier-2 inspection in headless Chromium, Chrome, or Edge via Playwright. Checking `window.getComputedStyle(el)` and `el.getBoundingClientRect()` catches zero-opacity layers, matching foreground and background colors (`fg === bg`), and off-screen transforms such as `translate(-9999px)`.

Repository scanning (`goldpan scan` in `backend/goldpan/scan/`) walks source trees while honoring `.gitignore` rules via `pathspec`. Each finding includes exact line and column numbers, and valid zero-width emoji sequences (`👨‍👩‍👧‍👦`, `🧑‍💻`) are whitelisted. You can switch between `profile="code"` (aware of fenced and inline code syntax) and `profile="text"`, export SARIF 2.1.0 for GitHub Code Scanning, or pipe clean file lists directly into Repomix (`goldpan scan . --list-clean | repomix --include -`).

Both document and repo scans score English and Vietnamese imperative override payloads (`risk_score` from `0.0` to `1.0`, along with matched `signals`) while treating security documentation as benign hard negatives. Clean output can be wrapped in `<untrusted_document_content source="..." firewall_mode="..." risk_score="..." signals="..." nonce="...">` tags (with escaped attributes and embedded closing tags) and `_meta.provenance.firewall` metadata attached. See [`THREAT_MODEL.md`](THREAT_MODEL.md) for the full threat model.

### 2. Managed offline semantic engine & multi-workspace hybrid RAG (`backend/goldpan/kb/`)

`model_hub.py` manages local ONNX weights under `resolve_default_models_dir()` (`GOLDPAN_MODELS_DIR` / OS user data dir; zero writes to `site-packages` or repo) with pinned Hugging Face commit SHAs, HTTPS-only `verify=True` / `trust_env=False` / fail-closed DNS-IP redirects, and atomic `.part` SHA-256 verification. `onnx_embedder.py` runs real `intfloat/multilingual-e5-small` (384-dim ONNX, `tokenizers>=0.20.0` including `1.0.x` compiled API compatibility) with L2 normalization and automatic `"passage: "` / `"query: "` prefixes, falling back honestly to `deterministic_fallback` (`residual_unknowns` + `coverage.embedding_backend`) when weights are absent or tampered. Optional Stage-2 reranking (`reranker.py`, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` Apache-2.0 INT8 default or `bge-reranker-v2-m3`) runs opt-in via `--rerank` / `rerank=true`.

`workspaces.py` and `fts_index.py` (`goldpan_fts.db`, `WAL`, `user_version=2`) partition ChromaDB collections (`__ws_{ws}` for non-default workspaces) and SQLite FTS5 / `kb_sync_manifest` tables (`PRIMARY KEY (workspace, chunk_id)`) strictly by validated workspace slug (`default` preserves legacy collection and `<kb_dir>/*.md` layout). Diacritic-aware stopwords preserve accented Vietnamese nouns while filtering ASCII filler tokens. Search fuses FTS5 `bm25()` (with `đ/Đ -> d` folding and compound bigrams) with dense vector scores via Reciprocal Rank Fusion (`RRF, k=60`), and `goldpan_kb_ingest_dir` performs incremental hash-diff sync with conservative orphan-prune guards.

`vn_encoding.py` detects VNI-Windows, TCVN3 (ABC), and decomposed Unicode NFD at the token level and normalizes them to composed Unicode NFC without corrupting English or French prose. From there, `chunker.py` tracks Markdown headings (`# H1 > ## H2 > ### H3`) and Vietnamese statutory hierarchy (`Phần > Chương > Mục > Điều > Khoản`), prepends `[Ngữ cảnh: ...]` to every chunk, and extracts `so_hieu`, `ngay_ban_hanh`, and `loai_van_ban` metadata.

### 3. Offline Vietnamese OCR and Sauvola binarization (`backend/goldpan/ocr/`)

`pdf_scanner.py` checks page character density with `pdfplumber`, flags pages below `30` chars/page as scanned, and rasterizes them at `200 DPI` via `pypdfium2` with context-manager file-handle cleanup. Before OCR runs, `image_preprocess.py` computes local mean $\mu(x,y)$ and standard deviation $\sigma(x,y)$ over a $W \times W$ window in $\mathcal{O}(1)$ time per pixel using 2D integral images (summed-area tables):

$$T(x, y) = \mu(x, y) \cdot \left[1 + k \cdot \left(\frac{\sigma(x, y)}{R} - 1\right)\right]$$

A projection-profile deskew pass (`-5°` to `+5°`) then straightens tilted phone captures under uneven shadows.

`engine.py` walks an offline fallback chain (`RapidOCR (ONNX)` $\rightarrow$ `pytesseract (vie+eng)` $\rightarrow$ deterministic `builtin_glyph`). OCR confidence, active backend details, `FirewallReport` telemetry, and page-truncation coverage are returned across the CLI (`goldpan ocr`), MCP (`goldpan_ocr`), and REST (`/api/ocr`, `/api/extract/file`).

### 4. Hardware-aware ONNX acceleration (`goldpan doctor`)

| Tier | Target Hardware | Package / Extra | ONNX Provider & Config | Verification Status |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Default)** | Any x86_64 / ARM64 CPU | `pip install "goldpan-ai[kb]"` | `CPUExecutionProvider` (`INT8`, `batch_size=32`) | **CI-Verified** (`ubuntu-latest`, `windows-latest`, `macos-latest`) |
| **Tier 2 (Windows GPU)** | **AMD Radeon RX 6600 (RDNA 2)**, **RX 5000 (RDNA 1)**, RX 7000, Intel Arc, NVIDIA DX12 | `pip uninstall -y onnxruntime && pip install "goldpan-ai[directml]"` | `DmlExecutionProvider` (`FP32`, bounded `batch_size=12` + warmup fallback) | **Hardware-Verified** on Windows + AMD RX 6600 (8GB VRAM) |
| **Tier 2 (Apple & Intel)** | **Apple Silicon (M1/M2/M3/M4)** & **Intel Core Ultra / Xeon** | `goldpan-ai[kb]` (CoreML EP built into `onnxruntime>=1.19`) / `goldpan-ai[openvino]` | `CoreMLExecutionProvider` (`FP16`) / `OpenVINOExecutionProvider` (`FP16`, `batch_size=16`) | **CI-Verified** (`macos-latest` ARM64 & Provider Selection Suite) |
| **Tier 3 (NVIDIA CUDA)** | NVIDIA CUDA Data Center / Workstation GPUs | `pip install "goldpan-ai[cuda]"` | `CUDAExecutionProvider` (`FP16`, `batch_size=32`) with automatic CPU fallback | **Supported** |

> **DirectML package-collision note:** `chromadb` and `onnxruntime` are in the optional `goldpan-ai[kb]` extra (note that `markitdown[docx]` currently pulls `onnxruntime` transitively via `magika`). On Windows, installing both `onnxruntime` and `onnxruntime-directml` causes provider conflicts; run `pip uninstall -y onnxruntime && pip install "goldpan-ai[directml]"`. `goldpan doctor` detects this collision automatically.

## Benchmarks

Run `goldpan bench --profile ci-deterministic --ci-gate` for the fast `<10s` offline CI suite (`3.25s` local) or `goldpan bench --profile real-onnx --ci-gate` after `goldpan models pull --all` for real ONNX + reranker verification (`14s` local). Dataset SHA-256 hashes (LF-normalized via `.gitattributes`) are verified automatically; full dual-profile tables and ablation diagnostics are in [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md).

### Track B v3.6 (`real-onnx`, `44` held-out queries across `4` domains & `30` docs with near-miss distractors)

| System | Recall@1 (95% Wilson CI) | Recall@3 (95% Wilson CI) | MRR@5 | Median / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **BM25-only (Surface Lexical)** | `56.8%` (`[42.2%, 70.3%]`) | `70.5%` (`[55.8%, 81.8%]`) | `0.6250` | `0.18` / `0.21` |
| **v2.1 (MiniLM-L6 + In-Memory BM25 RRF)** | `56.8%` (`[42.2%, 70.3%]`) | `70.5%` (`[55.8%, 81.8%]`) | `0.6333` | `3.99` / `4.31` |
| **v3.6 Stage-1 (E5-small Real ONNX + SQLite FTS5 RRF)** | `68.2%` (`[53.4%, 80.0%]`) | `84.1%` (`[70.6%, 92.1%]`) | `0.7640` | `11.07` / `17.09` |
| **v3.6 Stage-2 (`mmarco-minilm-v2` Rerank)** | **`95.5%`** (`[84.9%, 98.7%]`) | **`97.7%`** (`[88.2%, 99.6%]`) | **`0.9659`** | `161.75` / `182.10` |

- `cross_lingual_en_vi` (`16` queries, EN↔VI): **`16/16 (100.0%)` Recall@1 & Recall@3** (`[80.6%, 100.0%]`, `MRR@5 = 1.0000`).
- Domains (`Recall@3`): `vi_legal` `90.9%` (`10/11`), `software_eng` `100.0%` (`11/11`), `finance` `100.0%` (`11/11`), `bilingual_contracts` `100.0%` (`11/11`).
- Legacy Track B (`16` queries, `real-onnx`): `93.8%` Recall@1 & Recall@3 (`MRR@5 = 0.9531`), `cross_lingual_en_vi` **`4/4 (100.0%)`**. (`ci-deterministic`: `100.0%` Recall@3, `3.25s`.)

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
# uvx --from "goldpan-ai[kb]" goldpan-mcp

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

# 13. Manage local SHA-256-verified ONNX models (E5 embedder + cross-encoder reranker)
goldpan models pull --all
goldpan models list
goldpan models verify --full

# 14. Multi-workspace KB commands & optional Stage-2 reranking
goldpan kb-workspaces
goldpan ingest-dir ./docs --workspace legal --incremental
goldpan search "termination liability cap" --workspace legal --rerank

# 15. Run the reproducible Dual-Profile Benchmark & CI Regression Gate
goldpan bench --profile ci-deterministic --ci-gate
goldpan bench --profile real-onnx --ci-gate --output-md BENCHMARK_REPORT.md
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
| `goldpan_kb_ingest` | `markdown`, `title`, `source`, `workspace="default"`, `prefer_local=true`, `firewall_mode="sanitize"` | Runs `AgentContextFirewall` before saving `KB/*.md` (or `KB/workspaces/{ws}/*.md`), chunks with `HierarchicalBreadcrumbChunker`, and indexes into the workspace's ChromaDB + SQLite FTS5 v2 partitions. |
| `goldpan_kb_search` | `query`, `n_results=4`, `workspace="default"`, `rerank=false`, `detail="summary"`, `spotlight=false`, `document_id`, `source`, `loai_van_ban`, `so_hieu` | Runs Hybrid RRF search across Multilingual E5 (384d), SQLite FTS5 BM25, and Gemini (768d) with optional Stage-2 cross-encoder reranking and honest `coverage`/`residual_unknowns`. |
| `goldpan_kb_audit` | `workspace="default"`, `all_workspaces=false` | Scans indexed chunks in the selected workspace (or all workspaces) using `AgentContextFirewall(mode="audit")`. |
| `goldpan_doctor` | *(none)* | Returns hardware execution provider tier, warmup latency, `embedding_backend`/`reranker_backend`, `index_backend_mismatch`, workspaces, OCR status, and FTS5 health. |
| `goldpan_models_status` | `model_id`, `verify_checksums=false` | Read-only, offline-only, zero-ORT-session inspection of managed ONNX model weights, checksums, and recommended variant for the active hardware provider (bare-wheel safe). |
| `goldpan_kb_list` | `workspace="default"`, `limit`, `cursor` | Lists indexed documents in `workspace` plus `available_workspaces`, titles, sources, and `chunk_count`. |
| `goldpan_kb_delete` | `document_id`, `workspace="default"` | Atomically deletes a document's vectors, SQLite FTS5 v2 rows, and physical `KB/*.md` file (skipping files outside active workspace `kb_dir`). |
| `goldpan_kb_ingest_dir` | `path`, `workspace="default"`, `incremental=true`, `prune_orphans=true`, `enable_ocr=false`, `firewall_mode="sanitize"`, `prefer_local=true`, `include`, `exclude`, `async_mode=false` | Incremental hash-diff directory sync (global prune skips on `cap_hit`, `cancelled`, unreadable walk, missing root, or `failed_files`; per-entry preservation when options narrow scope or entries fall outside the sync root). |
| `goldpan_task_status` | `task_id` | Reads durable SQLite WAL async task state (`queued`, `running`, `completed`, `failed`, `cancelled`, `interrupted`), progress, and terminal payload (`result_handle` spill above 2 MiB), scoped by `owner_scope` on HTTP. |
| `goldpan_task_cancel` | `task_id` | Cancels an active async task cooperately across OCR, repo scan, or bulk directory ingest. |

- **Async Tasks (Dual Contract, Explicit Opt-In):** `goldpan_ocr`, `goldpan_scan_repo`, and `goldpan_kb_ingest_dir` accept `async_mode=true` (sync remains default; no auto-promotion) and advertise `oneOf` Draft 2020-12 `outputSchema`. Clients negotiating MCP `2025-11-25` may also call native `tasks/get`, `tasks/result` (SSE `: keep-alive` every `15s`), `tasks/cancel`, and `tasks/list`. Multi-process task recovery uses `instance_id` + `5s` heartbeats (`GOLDPAN_TASK_STALE_S`, default `30s`).
- **Pre-commit & GitHub Action:** Add `.pre-commit-hooks.yaml` hooks (`goldpan-scan` for changed files or `goldpan-scan-repo` on `pre-push`), or run the root Composite Action (`uses: ptai-eng/GoldPan@v3.6.0`) which uploads SARIF 2.1.0 before enforcing `--fail-on-risk`.

- **Resource Templates (`resources/templates/list`, 7 total):** `goldpan://kb/{doc_id}`, `goldpan://kb/{doc_id}/outline`, `goldpan://kb/{doc_id}/chunk/{index}`, `goldpan://kb/{workspace}/{doc_id}`, `goldpan://kb/{workspace}/{doc_id}/outline`, `goldpan://kb/{workspace}/{doc_id}/chunk/{index}`, and `goldpan://doctor/status` (strict allowlist for `kb` and `doctor`).
- **MCP Prompts (`prompts/list` & `prompts/get`):** `safe-ingest-url`, `audit-repo-before-context`, `legal-vi-research`, and `ocr-and-verify-scan`.
- **Workspace Roots Sandbox:** Configure `GOLDPAN_ROOTS_MODE=off|advisory|enforce` and `GOLDPAN_ALLOWED_ROOTS` (defaults to `enforce` when `GOLDPAN_ALLOWED_ROOTS` is set, `advisory` when only client `capabilities.roots` is present; intersects both when active; fails closed in `enforce` on `roots/list` timeout `2.0s` or missing fetcher).

## FastAPI REST API

The FastAPI backend listens on port `8000`:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check returning API status and version (`v3.6.0`). |
| `POST` | `/api/extract/url` | Scrapes web URL (with SSRF guardrails), runs Tier-1/Tier-2 Context Firewall, and returns cleaned Markdown. |
| `POST` | `/api/extract/file` | Extracts documents (`.pdf`, `.docx`, `.xlsx`, `.pptx`, `.html`, images) with OCR fallback. |
| `POST` | `/api/kb/ingest` | Runs `AgentContextFirewall` (`firewall_mode`), chunks, and indexes Markdown into the target `workspace` (`HTTP 422` on `strict` block, `HTTP 400` on invalid slug). |
| `POST` | `/api/kb/search` | Performs Hybrid RRF search (+ optional `rerank`) scoped to `workspace`, returning `coverage` (`embedding_backend`, `reranker_applied`, `reranker_backend`) and `residual_unknowns`. |
| `GET` | `/api/kb/workspaces` | Lists all available KB workspaces (`default` + isolated non-default slugs). |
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
- `v3.5.0`: Streamable HTTP Transport, Async Tasks & Ecosystem Distribution. Added standalone stateless Streamable HTTP transport (`backend/goldpan/mcp/http_transport.py`, `POST /mcp` JSON + request-scoped SSE, `GET`/`DELETE` `405`, strict `Host`/`Origin`/Bearer/`16 MiB` security middleware, `stateless_http=True` isolation), durable multi-process SQLite WAL async tasks (`backend/goldpan/mcp/tasks.py` with `instance_id` + `5s` heartbeat + `30s` stale recovery + `owner_scope` + dual contract `async_mode`/`goldpan_task_status`/`goldpan_task_cancel` and MCP `2025-11-25` `tasks/*`), bulk `goldpan_kb_ingest_dir` (14 MCP tools total, `NO_TEXT_LAYER` skip for blank scanned PDFs), lean core packaging (`[kb]`, `[http]`, `[all]` OS-portable, platform markers, `package-data`, unified `backend/goldpan/core/paths.py`, `kb/ids.py`, ORT conflict check in `doctor`), intra-process `_kb_lock`/`_onnx_lock`/`_ocr_lock` concurrency hardening, `goldpan mcp install|uninstall` auto-installer for 6 clients (with Typer `ParameterSource` fix), `.pre-commit-hooks.yaml`, Composite `action.yml`, manual `publish.yml`, and 3-OS packaging smoke CI (`75/75` pytest, `17/17` `run_tests.py`, bare-wheel `uvx` & `[http]` smoke passing).
- `v3.6.0` (current): Real Offline Semantic Engine & Multi-Workspace Knowledge Base. Added SHA-256-pinned ONNX Model Hub (`backend/goldpan/kb/model_hub.py`, `goldpan models pull|list|verify|remove`, `goldpan_models_status` tool #15, fail-closed DNS/IP redirect validation, `tokenizers>=0.20.0` / `1.0.x` compiled API support), opt-in Stage-2 Cross-Encoder Reranker (`backend/goldpan/kb/reranker.py`, `mmarco-mMiniLMv2-L12-H384-v1` INT8 Apache-2.0 default + `bge-reranker-v2-m3` catalog option), multi-workspace isolation (`workspaces.py`, `goldpan_fts.db` `WAL` `user_version=2`, `kb_sync_manifest`, 7 MCP Resource Templates, `GET /api/kb/workspaces`, incremental hash-diff `goldpan_kb_ingest_dir` with 5 prune guards, physical delete containment), diacritic-aware stopwords, Windows `PeekNamedPipe` stdio deadlock fix (`protocol.py`), and dual-profile `track_b_v3_6.json` (`44` queries, `4` domains, `real-onnx`: `97.7%` Recall@3, `16/16 = 100.0%` EN↔VI Rank@1, `MRR@5 = 0.9659`, legacy EN↔VI `4/4`; `ci-deterministic`: `3.25s`; `145/145` pytest, `17/17` `run_tests.py`, bare-wheel `uvx` smoke passing).

Ideas under consideration for `v4.0`: optional local Whisper ONNX audio transcription (`goldpan-ai[asr]`), entity-linked GraphRAG over statutory cross-references, and Docker Compose deployment profiles.

## License

Released under the [MIT License](LICENSE).
