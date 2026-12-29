## Summary of Changes
<!-- Describe the motivation, architectural design, and primary changes introduced in this PR. -->

## Changes Introduced
- [ ] Backend / Engine change:
- [ ] Firewall / Security rule change:
- [ ] OCR / Extractor change:
- [ ] Frontend UI / Dashboard change:
- [ ] Benchmark / Test suite addition:

## Pre-Merge Verification Checklist
Please verify the following before requesting review:
- [ ] **Hardware Diagnostics:** `goldpan doctor` passes with valid Tier detection and zero `onnxruntime`/`onnxruntime-directml` package conflicts.
- [ ] **Unit, HTTP, Async & Security Tests:** `python run_tests.py` and `pytest backend/tests/ -q --tb=short --no-header` pass 100% (including Streamable HTTP security, multi-process task heartbeats, `NO_TEXT_LAYER`, and CLI `goldpan mcp install|uninstall`).
- [ ] **Quad-Track CI Benchmark Gate:** `goldpan bench --ci-gate` passes (Recall@3 >= 90%, Firewall TPR >= 95%, Hard-Negative FPR <= 5%, Track D token reduction >= 60%, evidence/contract/roots failures == 0, median latency < 500 ms).
- [ ] **Repo Firewall & Packaging Smoke:** `goldpan scan . --profile code --fail-on-risk 0.70`, `python -m build --sdist --wheel`, `twine check dist/*`, and bare-wheel `uvx` smoke (without `[kb]`) pass cleanly.
- [ ] **No Secret Leaks:** No Gemini API keys, tokens, or untrusted credentials committed.
- [ ] **Commit Messages:** Follow imperative semantic commit convention (e.g., `feat: ...`, `fix: ...`).
