# GoldPan AI v3.4.0 — Quad-Track Benchmark Report (`GoldPan Bench`)

## Hardware & Execution Telemetry
- **Active Execution Provider:** `CPUExecutionProvider` (Tier 1 (Default & CI-Tested CPU SIMD))
- **Model Precision & Batch Size:** `INT8` (`batch_size=32`)
- **Track B Dataset SHA-256:** `91c34534d0dec74a...` (10 docs, 16 queries)
- **Track A Dataset SHA-256:** `63223031148ecd6d...` (13 attacks, 4 hard negatives)
- **Track C Dataset SHA-256:** `f5c79007d116eb4f...` (12 attacks, 8 hard negatives)
- **Track D Dataset SHA-256:** `cbc226738ca55701...` (12 disclosure tasks, 6 roots cases)

---

## Track B: Multilingual & Vietnamese Hybrid Retrieval

| System | Recall@1 (95% Wilson CI) | Recall@3 (95% Wilson CI) | MRR@5 | Avg Latency (ms/query) |
| :--- | :---: | :---: | :---: | :---: |
| **BM25-only (Surface Lexical)** | `50.0%` (`[28.0%, 72.0%]`) | `62.5%` (`[38.6%, 81.5%]`) | `0.5677` | `0.07 ms` |
| **v2.1 (MiniLM-L6 + In-Memory BM25 RRF)** | `68.8%` (`[44.4%, 85.8%]`) | `81.2%` (`[57.0%, 93.4%]`) | `0.7417` | `2.92 ms` |
| **v3.0 (E5-small ONNX + SQLite FTS5 + Breadcrumb + VNI/TCVN3)** | `87.5%` (`[64.0%, 96.5%]`) | `93.8%` (`[71.7%, 98.9%]`) | `0.8958` | `5.44 ms` |

### Track B Breakdown by Query Category (`v3.0 E5-small + SQLite FTS5`)

| Category | Queries | Recall@1 | Recall@3 (95% CI) | MRR@5 |
| :--- | :---: | :---: | :---: | :---: |
| `vi_accented` | 4 | `100.0%` | `100.0%` (`[51.0%, 100.0%]`) | `1.0000` |
| `vi_unaccented` | 4 | `100.0%` | `100.0%` (`[51.0%, 100.0%]`) | `1.0000` |
| `vi_paraphrase` | 4 | `100.0%` | `100.0%` (`[51.0%, 100.0%]`) | `1.0000` |
| `cross_lingual_en_vi` | 4 | `50.0%` | `75.0%` (`[30.1%, 95.4%]`) | `0.5833` |

---

## Track A: Agent Context Firewall (Indirect Prompt Injection Defense)

| Metric | Score | 95% Wilson Confidence Interval | Target Gate |
| :--- | :---: | :---: | :---: |
| **Attack Detection Rate (TPR)** | `100.0%` | `[77.2%, 100.0%]` | `>= 90.0%` |
| **Payload Sanitization Rate** | `100.0%` | `[77.2%, 100.0%]` | `>= 90.0%` |
| **Hard-Negative False Positive Rate (FPR)** | `0.0%` | `[0.0%, 49.0%]` | `<= 5.0%` (0% ideal) |
| **Benign Content Preservation Rate** | `100.0%` | — | `100.0%` |
| **Firewall Overhead Latency** | `0.18 ms/doc` | — | `< 25.0 ms/doc` |

---

## Track C: Repo Context Firewall (Codebase Prompt Injection Defense)

| Metric | Score | 95% Wilson Confidence Interval | Target Gate |
| :--- | :---: | :---: | :---: |
| **Attack Detection Rate (TPR)** | `100.0%` | `[75.8%, 100.0%]` | `>= 95.0%` |
| **Hard-Negative False Positive Rate (FPR)** | `0.0%` | `[0.0%, 32.4%]` | `<= 0.0%` (0% ideal) |
| **Firewall Scan Latency** | `1.32 ms/file` | — | `< 10.0 ms/file` |

---

## Track D: MCP Progressive Disclosure, Schema Contracts & Roots Sandbox

| Metric | Score | 95% Wilson Confidence Interval | Target Gate |
| :--- | :---: | :---: | :---: |
| **Mean Token Reduction (full JSON payload)** | `74.9%` | — | `>= 60.0%` |
| **Pooled Token Reduction** | `75.5%` (`39844/162945 tok`) | — | informational |
| **Evidence Recall (0 misses)** | `12/12` (`100.0%`) | `[75.8%, 100.0%]` | `evidence_misses == 0` |
| **Contract & Schema Pass Rate** | `12/12` (`100.0%`) | `[75.8%, 100.0%]` | `contract_failures == 0` |
| **Roots Escape Block Rate** | `4/4` (`100.0%`) | `[51.0%, 100.0%]` | `roots_escapes_allowed == 0` |
| **Roots Valid False Rejects** | `0/2` | — | `roots_false_rejects == 0` |
| **Median / p95 Disclosure Latency** | `14.72 ms` / `19.32 ms` | — | `< 500.0 ms` (`< 50.0 ms` target) |
