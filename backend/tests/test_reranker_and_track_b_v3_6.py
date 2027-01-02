"""Layer 6 tests for diacritic-aware stopwords, CrossEncoderReranker, and Track B v3.6."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from goldpan.bench.metrics import compute_dataset_sha256
from goldpan.bench.runner import (
    EXPECTED_DATASET_SHA256,
    BenchPrerequisiteError,
    GoldPanBenchRunner,
)
from goldpan.cli import app as cli_app
from goldpan.kb.chroma_manager import ChromaManager, _tokenize_multilingual
from goldpan.kb.fts_index import is_stopword_token
from goldpan.kb.onnx_embedder import _SEMANTIC_CONCEPT_CLUSTERS
from goldpan.kb.reranker import (
    CrossEncoderReranker,
    _batch_size_for_provider,
    _sigmoid_clip,
    _softmax_pos,
)
from typer.testing import CliRunner


class TestDiacriticAwareStopwords:
    @pytest.mark.parametrize(
        "phrase",
        ["tài chính", "bảo hiểm", "cơ quan", "cổ phần", "dược phẩm"],
    )
    def test_accented_content_words_preserved(self, phrase: str) -> None:
        toks = _tokenize_multilingual(phrase)
        for word in phrase.split():
            assert word in toks, f"Expected '{word}' preserved in {toks}"

    @pytest.mark.parametrize("stop", ["tại", "của", "from", "and", "an", "to"])
    def test_true_stopwords_filtered(self, stop: str) -> None:
        assert is_stopword_token(stop, stop.replace("ạ", "a").replace("ủ", "u")) is True
        assert stop not in _tokenize_multilingual(stop)


class TestCrossEncoderRerankerUnit:
    def test_activation_math_and_batch_sizes(self) -> None:
        assert np.isclose(_sigmoid_clip(np.array([0.0]))[0], 0.5)
        assert _sigmoid_clip(np.array([1000.0]))[0] <= 1.0
        assert _sigmoid_clip(np.array([-1000.0]))[0] >= 0.0
        probs = _softmax_pos(np.array([[0.0, 2.0], [3.0, 1.0]]))
        assert probs[0] > 0.5 and probs[1] < 0.5
        assert _batch_size_for_provider("CPUExecutionProvider") >= 1
        assert _batch_size_for_provider("DmlExecutionProvider") >= 1

    def test_mocked_reranker_passes_type_ids_and_trims_long_query(
        self, tmp_path: Path
    ) -> None:
        rr = CrossEncoderReranker(models_dir=tmp_path, force_disabled=False)
        captured: dict[str, Any] = {}

        class _Enc:
            def __init__(self, ids: list[int], mask: list[int], type_ids: list[int]) -> None:
                self.ids = ids
                self.attention_mask = mask
                self.type_ids = type_ids

        class _FakeTrimTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> _Enc:
                captured["trimmed_input_len"] = len(text.split())
                captured["add_special_tokens"] = add_special_tokens
                return _Enc([1] * 256, [1] * 256, [0] * 256)

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return "trimmed query"

        class _FakeTok:
            def encode_batch(self, pairs: list[tuple[str, str]]) -> list[_Enc]:
                captured["pairs"] = pairs
                return [_Enc([1, 2, 3], [1, 1, 1], [0, 1, 1]) for _ in pairs]

        class _FakeSess:
            def run(self, _out: Any, feed: dict[str, np.ndarray]):
                captured["feed"] = feed
                # Return 1-logit scores favoring the second candidate
                return [np.array([[-1.0], [2.5]], dtype=np.float32)]

        rr._load_attempted = True
        rr._ort_session = _FakeSess()
        rr._tokenizer = _FakeTok()
        rr._query_trim_tokenizer = _FakeTrimTok()
        rr._input_names = {"input_ids", "attention_mask", "token_type_ids"}
        rr.reranker_backend = "onnx_reranker"
        rr.loaded_model_id = rr.model_id

        long_query = "word " * 600
        scores = rr.score_pairs(long_query, ["doc low", "doc high"])
        assert len(scores) == 2 and scores[1] > scores[0]
        assert captured["trimmed_input_len"] == 600
        assert captured["pairs"][0][0] == "trimmed query"
        assert np.array_equal(
            captured["feed"]["token_type_ids"],
            np.array([[0, 1, 1], [0, 1, 1]], dtype=np.int64),
        )

    def test_graceful_fallback_when_weights_missing(self, tmp_path: Path) -> None:
        cm = ChromaManager(
            persist_dir=str(tmp_path / "chroma"),
            models_dir=tmp_path / "no_models",
            force_deterministic=True,
        )
        cm.add_document(
            text="Vietnamese banking liquidity stress test document.",
            source_name="bank_doc",
        )
        hits, diag = cm.search_with_diagnostics(
            "banking liquidity", n_results=3, rerank=True
        )
        assert len(hits) >= 1
        assert diag["reranker_requested"] is True
        assert diag["reranker_applied"] is False
        assert diag["reranker_warning"]


class TestTrackBV36DatasetAndProfiles:
    def test_dataset_frozen_sha_and_zero_cluster_leakage(self) -> None:
        ds_path = (
            Path(__file__).resolve().parents[1]
            / "goldpan"
            / "bench"
            / "datasets"
            / "track_b_v3_6.json"
        )
        digest = compute_dataset_sha256(ds_path)
        assert digest == EXPECTED_DATASET_SHA256["track_b_v3_6.json"]
        data = json.loads(ds_path.read_text(encoding="utf-8"))
        assert 28 <= len(data["corpus"]) <= 32
        assert len(data["queries"]) == 44
        domains = {q["domain"] for q in data["queries"]}
        assert domains == {"vi_legal", "software_eng", "finance", "bilingual_contracts"}
        xl = [q for q in data["queries"] if q["category"] == "cross_lingual_en_vi"]
        assert len(xl) == 16
        assert sum(1 for q in xl if q.get("direction") == "en_to_vi") == 8
        assert sum(1 for q in xl if q.get("direction") == "vi_to_en") == 8

        # Verify zero same-cluster phrase match between any query and its relevant doc
        docs = {d["doc_id"]: d["text"].lower() for d in data["corpus"]}
        for cluster_name, phrases in _SEMANTIC_CONCEPT_CLUSTERS:
            for q in data["queries"]:
                q_low = q["query"].lower()
                doc_low = " ".join(docs[did] for did in q["relevant_doc_ids"])
                q_hit = any(p in q_low for p in phrases)
                d_hit = any(p in doc_low for p in phrases)
                assert not (q_hit and d_hit), (
                    f"Cluster leakage detected: {cluster_name} in {q['query_id']}"
                )

    def test_ci_deterministic_fast_and_real_onnx_exit_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runner = GoldPanBenchRunner()
        t0 = time.perf_counter()
        res = runner.run_track_b_v3_6(
            device_override="cpu",
            profile="ci-deterministic",
            models_dir=tmp_path / "empty_models",
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 30.0
        assert res["reranker_fallback_verified"] is True
        assert res["systems"]["v3_6_e5_fts5_rrf"]["recall_at_3"] >= res["systems"]["bm25_only"]["recall_at_3"]

        with pytest.raises(BenchPrerequisiteError):
            runner.run_track_b_v3_6(
                device_override="cpu",
                profile="real-onnx",
                models_dir=tmp_path / "empty_models",
            )

        monkeypatch.setenv("GOLDPAN_MODELS_DIR", str(tmp_path / "empty_models"))
        cli = CliRunner().invoke(cli_app, ["bench", "--profile", "real-onnx", "--ci-gate"])
        assert cli.exit_code == 2

    def test_ensure_loaded_retries_after_model_not_pulled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = {"count": 0}

        def _fake_resolve(*_args: Any, **_kwargs: Any):
            calls["count"] += 1
            return (None, None, "model_not_pulled")

        monkeypatch.setattr(
            "goldpan.kb.reranker.model_hub.resolve_verified_model_files",
            _fake_resolve,
        )
        monkeypatch.setattr(
            "goldpan.kb.reranker.importlib.util.find_spec",
            lambda name: object() if name == "tokenizers" else None,
        )

        rr = CrossEncoderReranker(models_dir=tmp_path / "empty", force_disabled=False)
        assert rr.ensure_loaded() is False
        assert rr.reranker_backend == "not_installed"
        assert rr._load_attempted is False

        assert rr.ensure_loaded() is False
        assert calls["count"] == 2

        def _corrupt_resolve(*_args: Any, **_kwargs: Any):
            calls["count"] += 1
            return (None, None, "checksum_mismatch")

        monkeypatch.setattr(
            "goldpan.kb.reranker.model_hub.resolve_verified_model_files",
            _corrupt_resolve,
        )
        assert rr.ensure_loaded() is False
        assert rr.reranker_backend == "unavailable"
        assert rr._load_attempted is True
        assert rr.ensure_loaded() is False
        assert calls["count"] == 3
