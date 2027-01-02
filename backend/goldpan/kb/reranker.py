"""Stage-2 Multilingual Cross-Encoder Reranker (ONNX Runtime, lazy-loaded, bare-wheel safe)."""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from ..core.paths import resolve_default_models_dir
from . import model_hub
from .onnx_embedder import ort, select_onnx_providers

logger = logging.getLogger(__name__)

_QUERY_PRE_TRUNCATE_TOKENS = 256
_MAX_SEQ_LENGTH = 512


def _batch_size_for_provider(active_provider: str) -> int:
    ep = (active_provider or "CPUExecutionProvider").strip()
    if ep == "CUDAExecutionProvider":
        return 16
    if ep in (
        "DmlExecutionProvider",
        "CoreMLExecutionProvider",
        "OpenVINOExecutionProvider",
    ):
        return 8
    return 16


def _sigmoid_clip(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits.astype(np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _softmax_pos(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - np.max(logits.astype(np.float64), axis=1, keepdims=True)
    exps = np.exp(np.clip(shifted, -60.0, 60.0))
    probs = exps / np.clip(np.sum(exps, axis=1, keepdims=True), a_min=1e-12, a_max=None)
    return probs[:, 1]


class CrossEncoderReranker:
    """Offline Stage-2 ONNX Cross-Encoder Reranker.

    - Lazy-loaded: zero RAM/VRAM or ORT session cost unless ``rerank=True`` is requested.
    - Leaf-only ``_rerank_lock``: never nested with ``_kb_lock`` or ``_onnx_lock``.
    - Graceful degradation: reports honest ``reranker_backend`` and ``status_reason``.
    """

    DEFAULT_MODEL_ID = model_hub.DEFAULT_RERANKER_MODEL_ID

    def __init__(
        self,
        model_id: str | None = None,
        *,
        device_override: str | None = None,
        models_dir: str | Path | None = None,
        force_disabled: bool = False,
    ) -> None:
        env_model = os.environ.get("GOLDPAN_RERANKER_MODEL", "").strip()
        self.model_id = (model_id or env_model or self.DEFAULT_MODEL_ID).strip()
        self.device_override = device_override
        self.models_dir = resolve_default_models_dir(models_dir)
        self.force_disabled = bool(force_disabled)

        self._rerank_lock = threading.Lock()
        self._load_attempted = False
        self._ort_session: Any = None
        self._tokenizer: Any = None
        self._query_trim_tokenizer: Any = None
        self._input_names: set[str] = set()
        self._batch_size = 16

        self.reranker_backend: str = "not_installed"
        self.loaded_model_id: str | None = None
        self.loaded_variant: str | None = None
        self.loaded_model_path: str | None = None
        self.active_provider: str = "CPUExecutionProvider"
        self.status_reason: str = "not_loaded"

    def ensure_loaded(self) -> bool:
        """Lazily load verified reranker weights once; returns True if ready."""
        with self._rerank_lock:
            if self._load_attempted:
                return self._ort_session is not None and self._tokenizer is not None
            self._load_attempted = True

            if self.force_disabled:
                self.reranker_backend = "unavailable"
                self.status_reason = "forced_deterministic_profile"
                return False

            if self.model_id in model_hub.EXCLUDED_MODELS:
                self.reranker_backend = "unavailable"
                self.status_reason = model_hub.EXCLUDED_MODELS[self.model_id]
                return False

            if self.model_id not in model_hub.MODEL_CATALOG:
                self.reranker_backend = "unavailable"
                self.status_reason = f"unknown_reranker_model: {self.model_id}"
                return False

            if ort is None:
                self.reranker_backend = "not_installed"
                self.status_reason = "onnxruntime_not_installed"
                return False

            try:
                _tok_spec = importlib.util.find_spec("tokenizers")
            except (ImportError, ValueError):
                _tok_spec = None
            if _tok_spec is None:
                self.reranker_backend = "not_installed"
                self.status_reason = "tokenizers_not_installed"
                return False

            selection = select_onnx_providers(device_override=self.device_override)
            self.active_provider = selection.active_provider
            self._batch_size = _batch_size_for_provider(selection.active_provider)
            preferred = model_hub.recommended_variants_for_provider(
                self.model_id, selection.active_provider
            )
            variant, files_map, reason = model_hub.resolve_verified_model_files(
                self.model_id,
                preferred,
                models_dir=self.models_dir,
                verify_sha256=True,
            )
            if variant is None or files_map is None:
                # Keep missing-weight state retryable so weights pulled after startup take effect.
                self._load_attempted = reason != "model_not_pulled"
                self.reranker_backend = (
                    "not_installed" if reason == "model_not_pulled" else "unavailable"
                )
                self.status_reason = (
                    f"{reason}: run `goldpan models pull --rerank` to enable Stage-2 reranking."
                )
                return False

            onnx_file = next(
                (p for name, p in files_map.items() if name.endswith(".onnx")),
                None,
            )
            tok_path = files_map.get("tokenizer.json")
            if onnx_file is None or tok_path is None:
                self.reranker_backend = "not_installed"
                self.status_reason = "missing_onnx_or_tokenizer"
                return False

            try:
                from .onnx_embedder import load_configured_tokenizer

                pad_id = model_hub.MODEL_CATALOG[self.model_id].pad_id
                tok = load_configured_tokenizer(
                    tok_path,
                    max_length=_MAX_SEQ_LENGTH,
                    truncation_strategy="only_second",
                    pad_id=pad_id,
                    pad_token="<pad>",
                )
                trim_tok = load_configured_tokenizer(
                    tok_path,
                    max_length=_QUERY_PRE_TRUNCATE_TOKENS,
                    truncation_strategy="longest_first",
                    pad_id=None,
                )
                self._tok_path = tok_path
                self._pad_id = pad_id

                sess_options = ort.SessionOptions()
                if "DmlExecutionProvider" in selection.provider_chain:
                    sess_options.enable_mem_pattern = False
                    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

                session = ort.InferenceSession(
                    str(onnx_file),
                    sess_options=sess_options,
                    providers=selection.provider_chain,
                )
                self._tokenizer = tok
                self._query_trim_tokenizer = trim_tok
                self._ort_session = session
                self._input_names = {inp.name for inp in session.get_inputs()}
                self.reranker_backend = "onnx_reranker"
                self.loaded_model_id = self.model_id
                self.loaded_variant = variant
                self.loaded_model_path = str(onnx_file)
                self.status_reason = "ok"
                return True
            except Exception as exc:
                self._ort_session = None
                self._tokenizer = None
                self._query_trim_tokenizer = None
                self.reranker_backend = "unavailable"
                self.status_reason = f"ort_load_error: {exc}"
                logger.warning("[CrossEncoderReranker] Failed to load %s: %s", self.model_id, exc)
                return False

    def _safe_trim_query(self, query: str) -> str:
        """Guard ``only_second`` against OverflowError when query alone exceeds 256 tokens."""
        if self._query_trim_tokenizer is None or not query:
            return query
        try:
            enc = self._query_trim_tokenizer.encode(query, add_special_tokens=False)
            if len(enc.ids) >= _QUERY_PRE_TRUNCATE_TOKENS:
                return self._query_trim_tokenizer.decode(
                    enc.ids[:_QUERY_PRE_TRUNCATE_TOKENS], skip_special_tokens=True
                )
        except Exception:
            pass
        return query

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        """Score ``(query, passage)`` pairs and return probabilities in ``[0.0, 1.0]``."""
        if not passages:
            return []
        if not self.ensure_loaded():
            raise RuntimeError(
                f"Cross-encoder reranker unavailable ({self.status_reason})."
            )

        with self._rerank_lock:
            if self._ort_session is None or self._tokenizer is None:
                raise RuntimeError("Reranker session is not loaded.")

            safe_q = self._safe_trim_query(query)
            scores: list[float] = []
            for start in range(0, len(passages), self._batch_size):
                sub_passages = passages[start : start + self._batch_size]
                pairs = [(safe_q, p) for p in sub_passages]
                try:
                    encodings = self._tokenizer.encode_batch(pairs)
                except Exception:
                    # Extra fallback for extreme edge cases with only_second truncation
                    from .onnx_embedder import load_configured_tokenizer

                    fb_tok_path = getattr(self, "_tok_path", None)
                    fb_pad_id = getattr(self, "_pad_id", 1)
                    if fb_tok_path is not None:
                        self._tokenizer = load_configured_tokenizer(
                            fb_tok_path,
                            max_length=_MAX_SEQ_LENGTH,
                            truncation_strategy="longest_first",
                            pad_id=fb_pad_id,
                            pad_token="<pad>",
                        )
                    elif hasattr(self._tokenizer, "enable_truncation"):
                        self._tokenizer.enable_truncation(
                            max_length=_MAX_SEQ_LENGTH, strategy="longest_first"
                        )
                    encodings = self._tokenizer.encode_batch(pairs)

                input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
                attention_mask = np.array(
                    [e.attention_mask for e in encodings], dtype=np.int64
                )
                inputs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                }
                if "token_type_ids" in self._input_names:
                    # Preserve actual pair segment IDs (0 for query, 1 for passage).
                    inputs["token_type_ids"] = np.array(
                        [e.type_ids for e in encodings], dtype=np.int64
                    )

                outputs = self._ort_session.run(None, inputs)
                logits = np.asarray(outputs[0], dtype=np.float32)

                if logits.ndim == 2 and logits.shape[1] == 2:
                    probs = _softmax_pos(logits)
                elif logits.ndim == 2 and logits.shape[1] == 1:
                    probs = _sigmoid_clip(logits[:, 0])
                elif logits.ndim == 1:
                    probs = _sigmoid_clip(logits)
                else:
                    raise RuntimeError(
                        f"Unexpected reranker output shape: {logits.shape}"
                    )
                scores.extend(float(x) for x in probs.tolist())
            return scores
