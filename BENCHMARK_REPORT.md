# GoldPan AI v3.6.0 — Benchmark Report (`GoldPan Bench`)

Dual-profile reproducible benchmark suite (`goldpan bench --profile ci-deterministic | real-onnx --ci-gate`) run on **Windows 11 (AMD64)**, **Python 3.12.13**, **`onnxruntime 1.32.0`** (`CPUExecutionProvider`, Tier 1 CPU SIMD, `INT8`, `batch_size=32`).

- **Frozen Legacy Dataset Digests (LF-normalized):**
  - `track_a_firewall.json`: `63223031148ecd6d...` (13 attacks, 4 hard negatives)
  - `track_b_multilingual.json`: `91c34534d0dec74a...` (10 docs, 16 queries)
  - `track_c_repo.json`: `f5c79007d116eb4f...` (12 attacks, 8 hard negatives)
  - `mcp_ergonomics_v3_4.json`: `cbc226738ca55701...` (12 disclosure tasks, 6 roots cases)
- **Frozen v3.6 Held-Out Dataset Digest (frozen before first `real-onnx` run):**
  - `track_b_v3_6.json`: `016d7c525be8a8e3c9d4b85cfd0511ea178da618ecdb42e19c5adee918bd513c` (30 docs with near-miss distractors, 44 queries across 4 domains: `vi_legal`, `software_eng`, `finance`, `bilingual_contracts`)

---

## Profile 1: `real-onnx` (Local Release Gate — `exit 0` in `14s`)

- **Embedding Backend / Variant:** `onnx_model` / `int8` (`Xenova/multilingual-e5-small`, `model_int8.onnx`)
- **Reranker Backend / Model:** `onnx_reranker` / `mmarco-minilm-v2` (`variant=int8`, `model_quint8_avx2.onnx`, 118.6 MB)
- **Active Provider:** `CPUExecutionProvider` (Tier 1 CPU SIMD) — `sample_embed_ms=6.148 ms`, `batch_size=32`

### Track B (Legacy Frozen — `real-onnx`)

| System | Recall@1 (95% Wilson CI) | Recall@3 (95% Wilson CI) | MRR@5 | Median / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **BM25-only (Surface Lexical)** | `50.0%` (`[28.0%, 72.0%]`) | `62.5%` (`[38.6%, 81.5%]`) | `0.5677` | `0.06` / `0.12` |
| **v2.1 (MiniLM-L6 + In-Memory BM25 RRF)** | `62.5%` (`[38.6%, 81.5%]`) | `81.2%` (`[57.0%, 93.4%]`) | `0.7104` | `2.62` / `5.07` |
| **v3.6 (E5-small Real ONNX + SQLite FTS5 + Breadcrumb)** | `93.8%` (`[71.7%, 98.9%]`) | `93.8%` (`[71.7%, 98.9%]`) | `0.9531` | `10.13` / `13.06` |

| Category | Queries | Recall@1 | Recall@3 (95% CI) | MRR@5 |
| :--- | :---: | :---: | :---: | :---: |
| `vi_accented` | 4 | `100.0%` | `100.0%` (`[51.0%, 100.0%]`) | `1.0000` |
| `vi_unaccented` | 4 | `75.0%` | `75.0%` (`[30.1%, 95.4%]`) | `0.8125` |
| `vi_paraphrase` | 4 | `100.0%` | `100.0%` (`[51.0%, 100.0%]`) | `1.0000` |
| `cross_lingual_en_vi` | 4 | `100.0%` | `100.0%` (`[51.0%, 100.0%]`) | `1.0000` |

### Track B v3.6 (Held-Out 4-Domain, 44 Queries — `real-onnx`)

| System | Recall@1 (95% Wilson CI) | Recall@3 (95% Wilson CI) | MRR@5 | Median / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **BM25-only (Surface Lexical)** | `56.8%` (`[42.2%, 70.3%]`) | `70.5%` (`[55.8%, 81.8%]`) | `0.6250` | `0.18` / `0.21` |
| **v2.1 (MiniLM-L6 + In-Memory BM25 RRF)** | `56.8%` (`[42.2%, 70.3%]`) | `70.5%` (`[55.8%, 81.8%]`) | `0.6333` | `3.99` / `4.31` |
| **v3.6 Stage-1 (E5-small Real ONNX + SQLite FTS5 RRF)** | `68.2%` (`[53.4%, 80.0%]`) | `84.1%` (`[70.6%, 92.1%]`) | `0.7640` | `11.07` / `17.09` |
| **v3.6 Stage-2 (`mmarco-minilm-v2` Rerank)** | **`95.5%`** (`[84.9%, 98.7%]`) | **`97.7%`** (`[88.2%, 99.6%]`) | **`0.9659`** | `161.75` / `182.10` |

#### Category Breakdown (`v3_6_e5_fts5_rerank`)

| Category | Queries | Hits@3 | Recall@1 | Recall@3 (95% CI) | MRR@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vi_accented` | 10 | `10/10` | `100.0%` | `100.0%` (`[72.2%, 100.0%]`) | `1.0000` |
| `vi_unaccented` | 8 | `7/8` | `87.5%` | `87.5%` (`[52.9%, 97.8%]`) | `0.8750` |
| `vi_paraphrase` | 10 | `10/10` | `90.0%` | `100.0%` (`[72.2%, 100.0%]`) | `0.9500` |
| `cross_lingual_en_vi` | 16 | **`16/16`** | **`100.0%`** | **`100.0%`** (`[80.6%, 100.0%]`) | **`1.0000`** |

#### Domain Breakdown (`v3_6_e5_fts5_rerank`)

| Domain | Queries | Hits@3 | Recall@1 | Recall@3 (95% CI) | MRR@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vi_legal` | 11 | `10/11` | `90.9%` | `90.9%` (`[62.3%, 98.4%]`) | `0.9091` |
| `software_eng` | 11 | `11/11` | `100.0%` | `100.0%` (`[74.1%, 100.0%]`) | `1.0000` |
| `finance` | 11 | `11/11` | `90.9%` | `100.0%` (`[74.1%, 100.0%]`) | `0.9545` |
| `bilingual_contracts` | 11 | `11/11` | `100.0%` | `100.0%` (`[74.1%, 100.0%]`) | `1.0000` |

#### Diagnostic Ablation: Why Stage-2 Cross-Encoder Reranking Matters

An unedited ablation against the frozen `track_b_v3_6.json` corpus explains the gap between Stage-1 RRF and Stage-2 Rerank:

| Configuration | Dense-only R@3 (`XL`) | Stage-1 RRF R@3 (`XL`) | MRR@5 |
| :--- | :---: | :---: | :---: |
| `Xenova/multilingual-e5-small` (`int8`) | `34/44` (`77.3%`, `XL 10/16`) | `37/44` (`84.1%`, `XL 10/16`) | `0.7527` / `0.7640` |
| `intfloat/multilingual-e5-small` (`fp32`) | `39/44` (`88.6%`, `XL 13/16`) | `38/44` (`86.4%`, `XL 10/16`) | `0.8068` / `0.8076` |
| `int8` Stage-1 + `mmarco-minilm-v2` Rerank (`top-20`) | — | **`43/44` (`97.7%`, `XL 16/16`)** | **`0.9659`** |

- Same-language anisotropy in `multilingual-e5-small` (`EN-EN=0.8181`, `VI-VI=0.8422`, `EN-VI=0.7823` in `int8`; cosine fidelity `int8` vs `fp32` is `0.9867` docs / `0.9858` queries) plus incidental same-language FTS5 `OR` hits can push cross-lingual docs out of Stage-1 top-3.
- Stage-2 cross-encoder reranking (`--rerank`, opt-in) resolves those cross-lingual pairs to **`16/16 (100.0%)` at Rank@1**. Users who rely strictly on Stage-1 without `--rerank` can pull the optional `fp32` E5-small variant for higher Stage-1 recall.

---

## Profile 2: `ci-deterministic` (Default 3-OS CI Gate — `exit 0` in `3.25s`)

- **Embedding Backend / Variant:** `deterministic_fallback` / `None` (`force_deterministic=True`, 0 network calls, ignores pulled local weights)
- **Reranker Backend / Model:** `unavailable` (`graceful_fallback_verified=True`)

### Track B (Legacy Frozen — `ci-deterministic`)

| System | Recall@1 (95% Wilson CI) | Recall@3 (95% Wilson CI) | MRR@5 | Median / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **BM25-only (Surface Lexical)** | `50.0%` (`[28.0%, 72.0%]`) | `62.5%` (`[38.6%, 81.5%]`) | `0.5677` | `0.05` / `0.10` |
| **v2.1 (MiniLM-L6 + In-Memory BM25 RRF)** | `62.5%` (`[38.6%, 81.5%]`) | `81.2%` (`[57.0%, 93.4%]`) | `0.7104` | `2.87` / `4.76` |
| **v3.0 (E5-small Deterministic + SQLite FTS5 + Breadcrumb + VNI/TCVN3)** | `93.8%` (`[71.7%, 98.9%]`) | `100.0%` (`[80.6%, 100.0%]`) | `0.9583` | `7.12` / `8.21` |

### Track B v3.6 (Held-Out 4-Domain, 44 Queries — `ci-deterministic`)

| System | Recall@1 (95% Wilson CI) | Recall@3 (95% Wilson CI) | MRR@5 | Median / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **BM25-only (Surface Lexical)** | `56.8%` (`[42.2%, 70.3%]`) | `70.5%` (`[55.8%, 81.8%]`) | `0.6250` | `0.15` / `0.18` |
| **v2.1 (MiniLM-L6 + In-Memory BM25 RRF)** | `59.1%` (`[44.4%, 72.3%]`) | `70.5%` (`[55.8%, 81.8%]`) | `0.6447` | `3.94` / `4.72` |
| **v3.6 Stage-1 (E5-small Deterministic + SQLite FTS5 RRF)** | `61.4%` (`[46.6%, 74.3%]`) | `72.7%` (`[58.1%, 83.7%]`) | `0.6674` | `7.51` / `9.54` |
| **v3_6_e5_fts5_rerank** | *skipped* (`ci_deterministic_profile`) | — | — | — |

- Same-language deterministic smoke: `vi_accented = 10/10 (100.0%)`, `vi_unaccented = 8/8 (100.0%)`, `vi_paraphrase = 9/10 (90.0%)`, `cross_lingual_en_vi = 5/16 (31.2%)` (zero cluster leakage).
- Domains: `vi_legal = 7/11 (63.6%)`, `software_eng = 10/11 (90.9%)`, `finance = 7/11 (63.6%)`, `bilingual_contracts = 8/11 (72.7%)`.

---

## Track A, Track C & Track D (`real-onnx` run; `ci-deterministic` matches identically)

### Track A: Agent Context Firewall (Indirect Prompt Injection Defense)

| Metric | Score | 95% Wilson Confidence Interval | Target Gate |
| :--- | :---: | :---: | :---: |
| **Attack Detection Rate (TPR)** | `100.0%` | `[77.2%, 100.0%]` | `>= 90.0%` |
| **Payload Sanitization Rate** | `100.0%` | `[77.2%, 100.0%]` | `>= 90.0%` |
| **Hard-Negative False Positive Rate (FPR)** | `0.0%` | `[0.0%, 49.0%]` | `<= 5.0%` (0% ideal) |
| **Benign Content Preservation Rate** | `100.0%` | — | `100.0%` |
| **Firewall Overhead Latency** | `0.18 ms/doc` | — | `< 25.0 ms/doc` |

### Track C: Repo Context Firewall (Codebase Prompt Injection Defense)

| Metric | Score | 95% Wilson Confidence Interval | Target Gate |
| :--- | :---: | :---: | :---: |
| **Attack Detection Rate (TPR)** | `100.0%` | `[75.8%, 100.0%]` | `>= 95.0%` |
| **Hard-Negative False Positive Rate (FPR)** | `0.0%` | `[0.0%, 32.4%]` | `<= 0.0%` (0% ideal) |
| **Firewall Scan Latency** | `1.26 ms/file` | — | `< 10.0 ms/file` |

### Track D: MCP Progressive Disclosure, Schema Contracts & Roots Sandbox

| Metric | Score | 95% Wilson Confidence Interval | Target Gate |
| :--- | :---: | :---: | :---: |
| **Mean Token Reduction (full JSON payload)** | `74.9%` | — | `>= 60.0%` |
| **Pooled Token Reduction** | `75.5%` (`39844/162945 tok`) | — | informational |
| **Evidence Recall (0 misses)** | `12/12` (`100.0%`) | `[75.8%, 100.0%]` | `evidence_misses == 0` |
| **Contract & Schema Pass Rate** | `12/12` (`100.0%`) | `[75.8%, 100.0%]` | `contract_failures == 0` |
| **Roots Escape Block Rate** | `4/4` (`100.0%`) | `[51.0%, 100.0%]` | `roots_escapes_allowed == 0` |
| **Roots Valid False Rejects** | `0/2` | — | `roots_false_rejects == 0` |
| **Median / p95 Disclosure Latency** | `13.96 ms` / `18.33 ms` | — | `< 500.0 ms` (`< 50.0 ms` target) |
