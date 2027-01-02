"""Dual-Mode Hybrid Knowledge Base Manager (Multilingual E5 v3 ONNX + SQLite FTS5 + Gemini 768d MRL)."""

import contextlib
import hashlib
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ..core.paths import require_extra, resolve_default_kb_dir
from ..filters.vn_encoding import fold_vietnamese_diacritics, normalize_vietnamese_text
from ..firewall.context_firewall import AgentContextFirewall
from .chunker import HierarchicalBreadcrumbChunker
from .fts_index import SQLiteFTS5Index, is_stopword_token, normalize_filter_value
from .ids import compute_document_id
from .onnx_embedder import (
    LegacyMiniLMEmbeddingFunction,
    MultilingualE5EmbeddingFunction,
    register_chroma_embedding_functions,
    resolve_default_chroma_dir,
)
from .workspaces import (
    DEFAULT_WORKSPACE,
    normalize_workspace,
    parse_workspace_from_collection_name,
    resolve_workspace_kb_dir,
    workspace_collection_names,
)

logger = logging.getLogger(__name__)

GEMINI_EMBEDDING_DIM = 768
RRF_K = 60

__all__ = ["ChromaManager", "compute_document_id"]


def _l2_normalize(vec: list[float]) -> list[float]:
    """L2-normalizes truncated Matryoshka embeddings (e.g. 768d slice of gemini-embedding-001)."""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-12:
        return [v / norm for v in vec]
    return vec


def _fold_vietnamese_diacritics(text: str) -> str:
    """Converts Vietnamese & Latin text to ASCII-folded form (including đ/Đ -> d)."""
    return fold_vietnamese_diacritics(text)


def _tokenize_multilingual(text: str) -> list[str]:
    """Produces diacritic-aware stopword-filtered NFC unigrams, folded unigrams, and bigrams."""
    nfc_text, _ = normalize_vietnamese_text(text)
    nfc_lower = nfc_text.lower()
    raw_words = re.findall(r"\w+", nfc_lower, flags=re.UNICODE)
    if not raw_words:
        return []

    kept_pairs: list[tuple[str, str]] = []
    for rw in raw_words:
        fw = _fold_vietnamese_diacritics(rw)
        # Accented VN tokens are checked ONLY against accented stopwords (preserves tài/bảo/cơ/cổ/dược).
        # Pure ASCII tokens are checked against _VN_STOPWORDS (drops from/and/an/to/cua/trong).
        if is_stopword_token(rw, fw):
            continue
        kept_pairs.append((rw, fw))

    if not kept_pairs:
        return []

    tokens: list[str] = []
    seen_nfc: set[str] = set()
    for rw, fw in kept_pairs:
        tokens.append(rw)
        seen_nfc.add(rw)
        if fw and fw != rw and fw not in seen_nfc:
            tokens.append(fw)

    for i in range(len(kept_pairs) - 1):
        fw1 = kept_pairs[i][1]
        fw2 = kept_pairs[i + 1][1]
        if fw1 and fw2:
            tokens.append(f"{fw1}_{fw2}")

    return tokens


_RE_FRONTMATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n*", flags=re.DOTALL)
_RE_FM_LINE = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$")


def _parse_and_strip_frontmatter(content: str) -> tuple[dict[str, str], str]:
    """Extract optional YAML frontmatter keys (e.g. goldpan_document_id) and return stripped body."""
    m = _RE_FRONTMATTER.match(content or "")
    if not m:
        return {}, (content or "").strip()
    fm: dict[str, str] = {}
    for line in m.group(1).splitlines():
        lm = _RE_FM_LINE.match(line.strip())
        if lm:
            k = lm.group(1).strip()
            v = lm.group(2).strip().strip('"').strip("'")
            if k and v:
                fm[k] = v
    body = content[m.end() :].strip()
    return fm, body


def _norm_real_path(path: str | Path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _sanitize_metadata(metadata: dict | None, document_id: str) -> dict:
    """Ensures all metadata values passed to ChromaDB are non-null primitives (str, int, float, bool)."""
    clean: dict[str, str | int | float | bool] = {"document_id": document_id}
    for k, v in (metadata or {}).items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            clean[str(k)] = v
    return clean


_ALLOWED_SEARCH_FILTERS = ("document_id", "source", "loai_van_ban", "so_hieu")


def _normalize_search_filters(filters: dict[str, str] | None) -> dict[str, str]:
    """Return a clean dict of active search filters with Unicode-exact uppercasing."""
    if not filters:
        return {}
    out: dict[str, str] = {}
    for key in _ALLOWED_SEARCH_FILTERS:
        raw = filters.get(key)
        if raw is None:
            continue
        val = str(raw).strip()
        if not val:
            continue
        if key in ("loai_van_ban", "so_hieu"):
            out[key] = normalize_filter_value(val)
        else:
            out[key] = val
    return out


def _build_chroma_where(norm_filters: dict[str, str]) -> dict[str, Any] | None:
    """Build a ChromaDB 1.5.9-safe ``where`` clause (0->None, 1->bare dict, >=2->$and)."""
    clauses: list[dict[str, Any]] = []
    if "document_id" in norm_filters:
        clauses.append({"document_id": norm_filters["document_id"]})
    if "source" in norm_filters:
        src = norm_filters["source"]
        clauses.append(
            {"$or": [{"source": src}, {"source_url": src}, {"file_path": src}]}
        )
    if "loai_van_ban" in norm_filters:
        clauses.append({"loai_van_ban": norm_filters["loai_van_ban"]})
    if "so_hieu" in norm_filters:
        clauses.append({"so_hieu": norm_filters["so_hieu"]})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _meta_matches_filters(
    meta: dict[str, Any] | None, norm_filters: dict[str, str]
) -> bool:
    """Check whether chunk metadata satisfies all normalized search filters."""
    m = meta or {}
    if (
        "document_id" in norm_filters
        and str(m.get("document_id") or "").strip() != norm_filters["document_id"]
    ):
        return False
    if "source" in norm_filters:
        target = norm_filters["source"]
        candidates = {
            str(m.get("source") or "").strip(),
            str(m.get("source_url") or "").strip(),
            str(m.get("file_path") or "").strip(),
        }
        if target not in candidates:
            return False
    for key in ("loai_van_ban", "so_hieu"):
        if key in norm_filters:
            raw = m.get(key)
            if raw is None or not str(raw).strip():
                return False
            if normalize_filter_value(str(raw)) != norm_filters[key]:
                return False
    return True


def _manual_l2_rank(
    q_vec: list[float],
    raw: dict[str, Any],
    top_k: int,
) -> tuple[list[str], list[str], list[dict[str, Any]], list[float]]:
    r_ids = raw.get("ids") or []
    r_docs = raw.get("documents") or []
    r_metas = raw.get("metadatas") or []
    r_embs = raw.get("embeddings")
    if r_embs is None:
        return [], [], [], []
    scored: list[tuple[float, str, str, dict[str, Any]]] = []
    for cid_i, doc_i, meta_i, emb_i in zip(
        r_ids, r_docs, r_metas, r_embs, strict=False
    ):
        if emb_i is None:
            continue
        d_val = sum(
            (float(a) - float(b)) ** 2 for a, b in zip(q_vec, emb_i, strict=False)
        )
        scored.append((d_val, str(cid_i), str(doc_i), meta_i or {}))
    scored.sort(key=lambda x: x[0])
    scored = scored[: max(0, top_k)]
    return (
        [x[1] for x in scored],
        [x[2] for x in scored],
        [x[3] for x in scored],
        [x[0] for x in scored],
    )


def _query_filtered_collection(
    col: Any,
    *,
    q_vec: list[float],
    pool_size: int,
    norm_filters: dict[str, str],
) -> tuple[list[str], list[str], list[dict[str, Any]], list[float]]:
    """Query a Chroma collection with Unicode-exact legacy-safe metadata filtering."""
    cnt = col.count()
    if cnt == 0:
        return [], [], [], []

    if not norm_filters:
        try:
            res = col.query(
                query_embeddings=[q_vec],
                n_results=min(pool_size, cnt),
                include=["documents", "metadatas", "distances"],
            )
            return (
                list((res.get("ids") or [[]])[0]),
                list((res.get("documents") or [[]])[0]),
                list((res.get("metadatas") or [[]])[0]),
                list((res.get("distances") or [[]])[0]),
            )
        except Exception:
            raw = col.get(include=["documents", "metadatas", "embeddings"])
            return _manual_l2_rank(q_vec, raw, min(pool_size, cnt))

    has_unicode_filter = "loai_van_ban" in norm_filters or "so_hieu" in norm_filters
    if has_unicode_filter:
        doc_or_src = {
            k: v for k, v in norm_filters.items() if k in ("document_id", "source")
        }
        doc_or_src_where = _build_chroma_where(doc_or_src)
        get_kwargs: dict[str, Any] = {"include": ["metadatas"]}
        if doc_or_src_where is not None:
            get_kwargs["where"] = doc_or_src_where
        raw_meta = col.get(**get_kwargs)
        r_ids = raw_meta.get("ids") or []
        r_metas = raw_meta.get("metadatas") or []

        matched_ids: list[str] = []
        all_exact_stored = True
        for cid_i, meta_i in zip(r_ids, r_metas, strict=False):
            if _meta_matches_filters(meta_i, norm_filters):
                matched_ids.append(str(cid_i))
                m_dict = meta_i or {}
                for k in ("loai_van_ban", "so_hieu"):
                    if k in norm_filters and m_dict.get(k) != norm_filters[k]:
                        all_exact_stored = False

        if not matched_ids:
            return [], [], [], []

        if all_exact_stored:
            full_where = _build_chroma_where(norm_filters)
            top_k = min(pool_size, len(matched_ids))
            try:
                res = col.query(
                    query_embeddings=[q_vec],
                    where=full_where,
                    n_results=top_k,
                    include=["documents", "metadatas", "distances"],
                )
                return (
                    list((res.get("ids") or [[]])[0]),
                    list((res.get("documents") or [[]])[0]),
                    list((res.get("metadatas") or [[]])[0]),
                    list((res.get("distances") or [[]])[0]),
                )
            except Exception:
                raw = col.get(
                    where=full_where,
                    include=["documents", "metadatas", "embeddings"],
                )
                return _manual_l2_rank(q_vec, raw, top_k)

        # Legacy mixed-case metadata exists: rank strictly over matched_ids via L2.
        raw = col.get(
            ids=matched_ids,
            include=["documents", "metadatas", "embeddings"],
        )
        return _manual_l2_rank(q_vec, raw, min(pool_size, len(matched_ids)))

    full_where = _build_chroma_where(norm_filters)
    pre = col.get(where=full_where, include=[])
    filtered_cnt = len(pre.get("ids") or [])
    if filtered_cnt == 0:
        return [], [], [], []
    top_k = min(pool_size, filtered_cnt)
    try:
        res = col.query(
            query_embeddings=[q_vec],
            where=full_where,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return (
            list((res.get("ids") or [[]])[0]),
            list((res.get("documents") or [[]])[0]),
            list((res.get("metadatas") or [[]])[0]),
            list((res.get("distances") or [[]])[0]),
        )
    except Exception:
        raw = col.get(
            where=full_where,
            include=["documents", "metadatas", "embeddings"],
        )
        return _manual_l2_rank(q_vec, raw, top_k)


class ChromaManager:
    """
    GoldPan v3.0 Dual-Mode Hybrid Knowledge Base Manager:
    - Local v3 Mode (100% Offline Default): Uses `intfloat/multilingual-e5-small` ONNX (384-dim)
      in `goldpan_kb_e5_v3` with automatic `query: ` / `passage: ` prefixing, Hierarchical Breadcrumb
      Chunking (`Phần > Chương > Mục > Điều > Khoản`), VNI/TCVN3 decoding, and persistent SQLite FTS5
      (`goldpan_fts.db`) lexical BM25 ranking.
    - Legacy v2 Mode (`embedding_model="all-MiniLM-L6-v2"`): Isolated in `goldpan_kb_local` for
      side-by-side benchmark comparison in `goldpan bench` and v2->v3 migration detection.
    - Gemini Cloud Mode (Optional): Uses `gemini-embedding-001` with `outputDimensionality=768`
      and L2 normalization in `goldpan_kb_gemini`.
    - Reciprocal Rank Fusion (RRF, k=60): Fuses rankings across Local E5 ONNX, Gemini Cloud, and SQLite FTS5.
    """

    COLLECTION_V3 = "goldpan_kb_e5_v3"
    COLLECTION_V2_LEGACY = "goldpan_kb_local"
    COLLECTION_GEMINI = "goldpan_kb_gemini"

    def __init__(
        self,
        persist_directory: str | None = None,
        prefer_local: bool = False,
        persist_dir: str | None = None,
        embedding_model: str = "multilingual-e5-small",
        device_override: str | None = None,
        *,
        models_dir: str | Path | None = None,
        force_deterministic: bool = False,
        reranker_model_id: str | None = None,
    ) -> None:
        resolved_dir = resolve_default_chroma_dir(persist_directory or persist_dir)
        self.persist_directory = str(resolved_dir)
        self.persist_dir = self.persist_directory
        self.embedding_model = embedding_model
        self.device_override = device_override
        self.models_dir = models_dir
        self.force_deterministic = bool(force_deterministic)
        self._reranker_model_id = reranker_model_id
        self._reranker: Any = None
        self._reranker_init_lock = threading.Lock()
        self._workspace_backends_cache: dict[str, frozenset[str]] = {}
        self._sync_locks: dict[tuple[str, str], tuple[threading.Lock, int]] = {}
        self._sync_locks_guard = threading.Lock()
        os.makedirs(self.persist_directory, exist_ok=True)
        self._kb_lock = threading.RLock()

        try:
            import chromadb
        except ImportError:
            require_extra("chromadb", "kb", "Knowledge Base vector storage")

        register_chroma_embedding_functions()
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.chunker = HierarchicalBreadcrumbChunker(chunk_size=1000, overlap=150)

        if self.embedding_model == "all-MiniLM-L6-v2":
            self.collection_name = self.COLLECTION_V2_LEGACY
            self.local_ef: Any = LegacyMiniLMEmbeddingFunction()
            self.embedder = self.local_ef
            self.fts_index: SQLiteFTS5Index | None = None
            self.local_collection = self.client.get_or_create_collection(
                name=self.COLLECTION_V2_LEGACY,
                embedding_function=self.local_ef,
                metadata={
                    "description": "GoldPan Legacy v2 Knowledge Base",
                    "embedding_model": "all-MiniLM-L6-v2",
                    "dimension": 384,
                    "schema_version": "2.1",
                },
            )
        else:
            self.collection_name = self.COLLECTION_V3
            self.local_ef = MultilingualE5EmbeddingFunction(
                device_override=device_override,
                models_dir=models_dir,
                force_deterministic=force_deterministic,
            )
            self.embedder = self.local_ef
            self.fts_index = SQLiteFTS5Index(
                Path(self.persist_directory) / "goldpan_fts.db"
            )
            self.local_collection = self.client.get_or_create_collection(
                name=self.COLLECTION_V3,
                embedding_function=self.local_ef,
                metadata={
                    "description": "GoldPan AI v3 Multilingual E5 Knowledge Base",
                    "embedding_model": "intfloat/multilingual-e5-small",
                    "dimension": 384,
                    "schema_version": "3.0",
                },
            )

        self.gemini_collection = self.client.get_or_create_collection(
            name=self.COLLECTION_GEMINI
        )
        try:
            self.legacy_collection = self.client.get_collection(name="goldpan_kb")
        except Exception:
            self.legacy_collection = None

        self.api_key: str | None = None
        self.prefer_local: bool = prefer_local

    @property
    def local_embedding_backend(self) -> str:
        return str(getattr(self.local_ef, "embedding_backend", "deterministic_fallback"))

    @property
    def local_provider_selection(self) -> Any:
        return getattr(self.local_ef, "provider_selection", None)

    @property
    def reranker(self) -> Any:
        """Lazily create CrossEncoderReranker without loading ORT weights."""
        if self._reranker is None:
            with self._reranker_init_lock:
                if self._reranker is None:
                    from .reranker import CrossEncoderReranker

                    self._reranker = CrossEncoderReranker(
                        model_id=self._reranker_model_id,
                        device_override=self.device_override,
                        models_dir=self.models_dir,
                        force_disabled=self.force_deterministic,
                    )
        return self._reranker

    @reranker.setter
    def reranker(self, value: Any) -> None:
        with self._reranker_init_lock:
            self._reranker = value

    @contextlib.contextmanager
    def acquire_sync_lock(
        self,
        workspace: str,
        sync_root_hash: str,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> Iterator[None]:
        """Acquire refcounted cancellable per-(workspace, sync_root_hash) outermost sync lock."""
        ws = normalize_workspace(workspace)
        key = (ws, sync_root_hash)
        with self._sync_locks_guard:
            lock, refcount = self._sync_locks.get(key, (threading.Lock(), 0))
            self._sync_locks[key] = (lock, refcount + 1)

        acquired = False
        try:
            while not acquired:
                if check_cancelled is not None:
                    check_cancelled()
                acquired = lock.acquire(timeout=0.25)
            yield
        finally:
            if acquired:
                lock.release()
            with self._sync_locks_guard:
                cur_entry = self._sync_locks.get(key)
                if cur_entry is not None:
                    cur_lock, cur_refs = cur_entry
                    if cur_refs <= 1:
                        self._sync_locks.pop(key, None)
                    else:
                        self._sync_locks[key] = (cur_lock, cur_refs - 1)

    def _get_workspace_collections(
        self, workspace: str, *, create: bool
    ) -> tuple[Any | None, Any | None, Any | None]:
        """Resolve ``(local_col, gemini_col, legacy_col)`` for ``workspace``. Caller holds ``_kb_lock``."""
        ws = normalize_workspace(workspace)
        if ws == DEFAULT_WORKSPACE:
            return (self.local_collection, self.gemini_collection, self.legacy_collection)

        if self.embedding_model == "all-MiniLM-L6-v2":
            local_name = f"{self.COLLECTION_V2_LEGACY}__ws_{ws}"
            _, gemini_name = workspace_collection_names(ws)
        else:
            local_name, gemini_name = workspace_collection_names(ws)

        def _get_optional(name: str) -> Any | None:
            try:
                return self.client.get_collection(name=name)
            except ValueError:
                return None
            except Exception as exc:
                # chromadb 1.x raises chromadb.errors.NotFoundError
                if exc.__class__.__name__ == "NotFoundError":
                    return None
                raise

        if not create:
            return (_get_optional(local_name), _get_optional(gemini_name), None)

        local_meta = (
            {
                "description": f"GoldPan Legacy v2 Knowledge Base (workspace={ws})",
                "embedding_model": "all-MiniLM-L6-v2",
                "dimension": 384,
                "schema_version": "2.1",
                "workspace": ws,
            }
            if self.embedding_model == "all-MiniLM-L6-v2"
            else {
                "description": f"GoldPan AI v3.6 Multilingual E5 Knowledge Base (workspace={ws})",
                "embedding_model": "intfloat/multilingual-e5-small",
                "dimension": 384,
                "schema_version": "3.6",
                "workspace": ws,
            }
        )
        # Preserve default L2 HNSW space parity (no custom hnsw:space override).
        local_col = self.client.get_or_create_collection(
            name=local_name,
            embedding_function=self.local_ef,
            metadata=local_meta,
        )
        gemini_col = self.client.get_or_create_collection(
            name=gemini_name,
            metadata={"workspace": ws, "schema_version": "3.6"},
        )
        return (local_col, gemini_col, None)

    def list_workspaces(self) -> list[str]:
        """Return sorted distinct workspace slugs (always includes 'default')."""
        found: set[str] = {DEFAULT_WORKSPACE}
        with self._kb_lock:
            try:
                for col in self.client.list_collections():
                    col_name = col.name if hasattr(col, "name") else str(col)
                    ws = parse_workspace_from_collection_name(col_name)
                    if ws is not None:
                        found.add(ws)
            except Exception:
                pass
            if self.fts_index is not None:
                with contextlib.suppress(Exception):
                    found.update(self.fts_index.list_workspaces())
        return sorted(found)

    def get_collection_counts(
        self, workspace: str = DEFAULT_WORKSPACE
    ) -> dict[str, int]:
        """Thread-safe collection chunk counts for ``workspace``."""
        ws = normalize_workspace(workspace)
        with self._kb_lock:
            local_col, gemini_col, legacy_col = self._get_workspace_collections(
                ws, create=False
            )
            local_n = int(local_col.count()) if local_col is not None else 0
            gemini_n = int(gemini_col.count()) if gemini_col is not None else 0
            legacy_n = int(legacy_col.count()) if legacy_col is not None else 0
            fts_n = (
                int(self.fts_index.count(workspace=ws))
                if self.fts_index is not None
                else 0
            )
        return {
            "local_chunks": local_n,
            "gemini_chunks": gemini_n,
            "legacy_chunks": legacy_n,
            "fts5_chunks": fts_n,
        }

    def get_document_chunks(
        self, doc_id: str, workspace: str = DEFAULT_WORKSPACE
    ) -> list[tuple[int, str, dict[str, Any]]]:
        """Thread-safe sorted ``(chunk_index, text, metadata)`` fetch for a KB document."""
        ws = normalize_workspace(workspace)
        rows: list[tuple[int, str, dict[str, Any]]] = []
        with self._kb_lock:
            cols = self._get_workspace_collections(ws, create=False)
            for col in cols:
                if col is None:
                    continue
                try:
                    data = col.get(
                        where={"document_id": doc_id},
                        include=["documents", "metadatas"],
                    )
                except Exception:
                    continue
                docs = data.get("documents") or []
                metas = data.get("metadatas") or [{}] * len(docs)
                for idx, (txt, meta) in enumerate(zip(docs, metas, strict=False)):
                    m = meta or {}
                    ci = m.get("chunk_index", idx)
                    try:
                        ci_int = int(ci)
                    except (TypeError, ValueError):
                        ci_int = idx
                    rows.append((ci_int, str(txt or ""), dict(m)))
        rows.sort(key=lambda item: item[0])
        return rows

    def get_chunk_by_index(
        self,
        doc_id: str,
        chunk_index: int,
        workspace: str = DEFAULT_WORKSPACE,
    ) -> tuple[str | None, str, dict[str, Any], int]:
        """Thread-safe single-chunk lookup returning ``(chunk_id, text, metadata, total_chunks)``."""
        ws = normalize_workspace(workspace)
        with self._kb_lock:
            cols = self._get_workspace_collections(ws, create=False)
            for col in cols:
                if col is None:
                    continue
                try:
                    data = col.get(
                        where={"document_id": doc_id},
                        include=["documents", "metadatas"],
                    )
                except Exception:
                    continue
                ids = data.get("ids") or []
                docs = data.get("documents") or []
                metas = data.get("metadatas") or [{}] * len(docs)
                if not ids:
                    continue
                indexed: list[tuple[int, str, str, dict[str, Any]]] = []
                for pos, (cid, txt, meta) in enumerate(
                    zip(ids, docs, metas, strict=False)
                ):
                    m = meta or {}
                    ci = m.get("chunk_index", pos)
                    try:
                        ci_int = int(ci)
                    except (TypeError, ValueError):
                        ci_int = pos
                    indexed.append((ci_int, str(cid), str(txt or ""), dict(m)))
                indexed.sort(key=lambda x: x[0])
                total = len(indexed)
                for ci_int, cid, txt, m in indexed:
                    if ci_int == chunk_index:
                        return (cid, txt, m, total)
                if 0 <= chunk_index < total:
                    _, cid, txt, m = indexed[chunk_index]
                    return (cid, txt, m, total)
                return (None, "", {}, total)
        return (None, "", {}, 0)

    def detect_index_backend_mismatch(
        self,
        workspace: str = DEFAULT_WORKSPACE,
        *,
        force_scan: bool = False,
    ) -> tuple[bool, str | None]:
        """Detect mixed or stale ``embedding_backend`` tags (O(1) cached unless ``force_scan=True``)."""
        ws = normalize_workspace(workspace)
        active = self.local_embedding_backend
        with self._kb_lock:
            distinct = (
                None if force_scan else self._workspace_backends_cache.get(ws)
            )
            if distinct is None:
                local_col, _, _ = self._get_workspace_collections(ws, create=False)
                if local_col is None:
                    distinct = frozenset()
                else:
                    try:
                        res = local_col.get(include=["metadatas"])
                        metas = res.get("metadatas") or []
                        distinct = frozenset(
                            (m.get("embedding_backend") or "legacy_untagged")
                            if isinstance(m, dict)
                            else "legacy_untagged"
                            for m in metas
                        )
                    except Exception:
                        distinct = frozenset()
                self._workspace_backends_cache[ws] = distinct

        if not distinct:
            return (False, None)
        if len(distinct) > 1 or any(b != active for b in distinct):
            return (
                True,
                f"Vector-space mismatch in workspace '{ws}': indexed backends={sorted(distinct)} "
                f"vs active='{active}'. Run `goldpan reindex --workspace {ws}`.",
            )
        return (False, None)

    @property
    def collection(self):
        """Backward-compatible active collection accessor."""
        if self.api_key and not self.prefer_local:
            return self.gemini_collection
        return self.local_collection

    def set_api_key(self, api_key: str | None) -> None:
        self.api_key = api_key.strip() if api_key else None

    def check_migration_status(self) -> dict[str, Any]:
        """Check if legacy v2 collection (`goldpan_kb_local`) has documents while v3 is empty."""
        v2_count = 0
        with self._kb_lock:
            try:
                existing = [
                    c.name if hasattr(c, "name") else str(c)
                    for c in self.client.list_collections()
                ]
                if self.COLLECTION_V2_LEGACY in existing:
                    v2_col = self.client.get_collection(self.COLLECTION_V2_LEGACY)
                    v2_count = v2_col.count()
            except Exception:
                v2_count = 0

            v3_count = (
                self.local_collection.count()
                if self.collection_name == self.COLLECTION_V3
                else 0
            )
        needs_migration = v2_count > 0 and v3_count == 0
        return {
            "v2_collection": self.COLLECTION_V2_LEGACY,
            "v2_chunks": v2_count,
            "v3_collection": self.COLLECTION_V3,
            "v3_chunks": v3_count,
            "needs_migration": needs_migration,
            "warning": (
                f"Detected {v2_count} legacy v2 chunks in '{self.COLLECTION_V2_LEGACY}' while "
                f"'{self.COLLECTION_V3}' is empty. Run `goldpan reindex` to migrate to Multilingual E5 v3."
                if needs_migration
                else ""
            ),
        }

    def _get_gemini_embeddings(
        self,
        texts: list[str],
        output_dimensionality: int = GEMINI_EMBEDDING_DIM,
        api_key: str | None = None,
    ) -> list[list[float]]:
        effective_api_key = (
            self.api_key if api_key is None else (api_key.strip() or None)
        )
        if not effective_api_key:
            raise ValueError("Gemini API Key is required for Cloud Embeddings.")

        import requests

        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={effective_api_key}"

        def embed_single(text: str, index: int):
            payload = {
                "model": "models/gemini-embedding-001",
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": output_dimensionality,
            }
            max_retries = 5
            backoff = 1.5
            for attempt in range(max_retries):
                try:
                    res = requests.post(url, json=payload, timeout=20)
                    if res.ok:
                        data = res.json()
                        raw_values = data["embedding"]["values"]
                        return index, _l2_normalize(raw_values)

                    error_data = res.text
                    if (
                        (res.status_code == 429 or "RESOURCE_EXHAUSTED" in error_data)
                        and attempt < max_retries - 1
                    ):
                        time.sleep(backoff)
                        backoff *= 2
                        continue
                    raise ValueError(
                        f"Gemini API Error ({res.status_code}): {error_data}"
                    )
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise e
                    time.sleep(backoff)
                    backoff *= 2

            raise ValueError("Failed to obtain Gemini embedding after retries.")

        embeddings: list[Any] = [None] * len(texts)
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_idx = {
                executor.submit(embed_single, text, i): i
                for i, text in enumerate(texts)
            }
            for future in as_completed(future_to_idx):
                idx, emb = future.result()
                embeddings[idx] = emb

        return embeddings

    def _chunk_text(
        self, text: str, chunk_size: int = 1000, overlap: int = 150
    ) -> list[str]:
        """Structure-aware hierarchical breadcrumb chunking (v3) or flat paragraph chunking (v2 baseline)."""
        return self.chunk_markdown(text, chunk_size=chunk_size, overlap=overlap)

    def chunk_markdown(
        self, text: str, chunk_size: int = 1000, overlap: int = 150
    ) -> list[str]:
        if not text or not text.strip():
            return []

        if self.embedding_model == "all-MiniLM-L6-v2":
            paragraphs = re.split(r"\n\s*\n", text)
            chunks: list[str] = []
            current_chunk = ""
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                if len(current_chunk) + len(para) + 2 <= chunk_size:
                    current_chunk = f"{current_chunk}\n\n{para}".strip()
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    if len(para) > chunk_size:
                        for i in range(0, len(para), max(1, chunk_size - overlap)):
                            chunks.append(para[i : i + chunk_size])
                        current_chunk = ""
                    else:
                        current_chunk = para
            if current_chunk:
                chunks.append(current_chunk)
            return chunks

        custom_chunker = HierarchicalBreadcrumbChunker(
            chunk_size=chunk_size, overlap=overlap
        )
        items = custom_chunker.chunk_document(text)
        return [item.text for item in items]

    def ingest_document(
        self,
        document_id: str | None,
        text: str,
        metadata: dict | None = None,
        *,
        api_key: str | None = None,
        prefer_local: bool | None = None,
        workspace: str = DEFAULT_WORKSPACE,
    ) -> str:
        """
        Splits Markdown/Vietnamese text into hierarchical breadcrumb chunks and indexes into
        ChromaDB + SQLite FTS5. Returns the embedding mode used ('local_onnx' or 'gemini_api').
        """
        mode, _ = self.ingest_document_with_count(
            document_id=document_id,
            text=text,
            metadata=metadata,
            api_key=api_key,
            prefer_local=prefer_local,
            workspace=workspace,
        )
        return mode

    def ingest_document_with_count(
        self,
        document_id: str | None,
        text: str,
        metadata: dict | None = None,
        *,
        api_key: str | None = None,
        prefer_local: bool | None = None,
        workspace: str = DEFAULT_WORKSPACE,
    ) -> tuple[str, int]:
        """
        Splits Markdown/Vietnamese text into hierarchical breadcrumb chunks and indexes into
        ChromaDB + SQLite FTS5 within ``workspace``. Returns ``(embedding_mode, chunk_count)``.
        """
        ws = normalize_workspace(workspace)
        if not text or not text.strip():
            return "none", 0

        effective_api_key = (
            self.api_key if api_key is None else (api_key.strip() or None)
        )
        effective_prefer_local = (
            self.prefer_local if prefer_local is None else prefer_local
        )

        norm_text, detected_enc = normalize_vietnamese_text(text)
        source_key = (
            (metadata or {}).get("source_url")
            or (metadata or {}).get("file_path")
            or (metadata or {}).get("title")
            or "document"
        )
        if not document_id or document_id == "auto":
            document_id = compute_document_id(norm_text, str(source_key))

        chunk_items = self.chunker.chunk_document(
            norm_text, source_name=str(source_key)
        )
        if not chunk_items:
            with self._kb_lock:
                self._delete_document_chunks_locked(document_id, workspace=ws)
            return "none", 0

        chunks = [item.text for item in chunk_items]
        ids = [f"{document_id}_chunk_{i}" for i in range(len(chunks))]
        base_meta = _sanitize_metadata(metadata, document_id)
        base_meta["detected_encoding"] = detected_enc
        base_meta["workspace"] = ws
        for filter_key in ("loai_van_ban", "so_hieu"):
            if filter_key in base_meta and str(base_meta[filter_key]).strip():
                base_meta[filter_key] = normalize_filter_value(
                    str(base_meta[filter_key])
                )

        per_chunk_metas: list[dict[str, Any]] = []
        for item in chunk_items:
            c_meta = dict(base_meta)
            for k, v in item.metadata.items():
                if isinstance(v, (str, int, float, bool)) and k not in c_meta:
                    c_meta[k] = v
            for filter_key in ("loai_van_ban", "so_hieu"):
                if filter_key in c_meta and str(c_meta[filter_key]).strip():
                    c_meta[filter_key] = normalize_filter_value(
                        str(c_meta[filter_key])
                    )
            per_chunk_metas.append(c_meta)

        # Compute embeddings strictly outside _kb_lock so readers are not stalled.
        if effective_api_key and not effective_prefer_local:
            try:
                embeddings = self._get_gemini_embeddings(
                    chunks,
                    output_dimensionality=GEMINI_EMBEDDING_DIM,
                    api_key=effective_api_key,
                )
                meta_with_mode = [
                    {**m, "embedding_mode": "gemini_api"} for m in per_chunk_metas
                ]
                fts_metas = [
                    {
                        **m,
                        "source": m.get("source_url")
                        or m.get("file_path")
                        or m.get("source")
                        or str(source_key),
                    }
                    for m in meta_with_mode
                ]
                with self._kb_lock:
                    deleted_any, _ = self._delete_document_chunks_locked(
                        document_id, workspace=ws
                    )
                    _, gemini_col, _ = self._get_workspace_collections(ws, create=True)
                    gemini_col.upsert(
                        documents=chunks,
                        ids=ids,
                        metadatas=meta_with_mode,
                        embeddings=embeddings,
                    )
                    if self.fts_index is not None:
                        self.fts_index.upsert_chunks(
                            ids, chunks, fts_metas, workspace=ws
                        )
                    if deleted_any:
                        self._workspace_backends_cache.pop(ws, None)
                return "gemini_api", len(chunks)
            except Exception as e:
                logger.warning(
                    "[ChromaManager] Gemini embedding unavailable (%s), falling back to Local ONNX.",
                    e,
                )

        chunk_backend = self.local_embedding_backend
        meta_with_mode = [
            {
                **m,
                "embedding_mode": "local_onnx",
                "embedding_backend": chunk_backend,
            }
            for m in per_chunk_metas
        ]
        local_embeddings = self.local_ef(chunks)
        fts_metas = [
            {
                **m,
                "source": m.get("source_url")
                or m.get("file_path")
                or m.get("source")
                or str(source_key),
            }
            for m in meta_with_mode
        ]
        with self._kb_lock:
            deleted_any, _ = self._delete_document_chunks_locked(
                document_id, workspace=ws
            )
            local_col, _, _ = self._get_workspace_collections(ws, create=True)
            local_col.upsert(
                documents=chunks,
                ids=ids,
                embeddings=local_embeddings,
                metadatas=meta_with_mode,
            )
            if self.fts_index is not None:
                self.fts_index.upsert_chunks(ids, chunks, fts_metas, workspace=ws)
            if deleted_any:
                self._workspace_backends_cache.pop(ws, None)
            elif ws in self._workspace_backends_cache:
                self._workspace_backends_cache[ws] = (
                    self._workspace_backends_cache[ws] | {chunk_backend}
                )
        return "local_onnx", len(chunks)

    def add_document(
        self,
        text: str,
        source_name: str,
        extra_metadata: dict[str, Any] | None = None,
        *,
        workspace: str = DEFAULT_WORKSPACE,
    ) -> int:
        """Add a document and return the number of chunks indexed."""
        ws = normalize_workspace(workspace)
        if not text or not text.strip():
            return 0

        if self.embedding_model == "all-MiniLM-L6-v2":
            raw_chunks = self.chunk_markdown(text)
            ids: list[str] = []
            metadatas: list[dict[str, Any]] = []
            chunk_backend = self.local_embedding_backend
            for idx, chunk in enumerate(raw_chunks):
                content_hash = hashlib.md5(
                    f"{ws}_{source_name}_{idx}_{chunk}".encode()
                ).hexdigest()
                meta: dict[str, Any] = {
                    "source": source_name,
                    "chunk_index": idx,
                    "title": source_name,
                    "workspace": ws,
                    "embedding_backend": chunk_backend,
                }
                if extra_metadata:
                    meta.update(extra_metadata)
                ids.append(f"doc_{content_hash}")
                metadatas.append(meta)
            embeddings = self.local_ef(raw_chunks)
            with self._kb_lock:
                local_col, _, _ = self._get_workspace_collections(ws, create=True)
                local_col.upsert(
                    ids=ids,
                    documents=raw_chunks,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )
                if ws in self._workspace_backends_cache:
                    self._workspace_backends_cache[ws] = (
                        self._workspace_backends_cache[ws] | {chunk_backend}
                    )
            return len(ids)

        meta_in = {
            "title": source_name,
            "file_path": source_name,
            "source": source_name,
        }
        if extra_metadata:
            meta_in.update(extra_metadata)
        doc_id = compute_document_id(text, source_name)
        _, chunk_count = self.ingest_document_with_count(
            document_id=doc_id, text=text, metadata=meta_in, workspace=ws
        )
        return chunk_count

    def _compute_bm25_lexical_ranks(
        self, query: str, pool_chunks: dict[str, dict]
    ) -> list[str]:
        """Computes BM25 lexical scores with Vietnamese diacritic folding and compound bigrams over candidate pool."""
        q_tokens = _tokenize_multilingual(query)
        if not q_tokens or not pool_chunks:
            return []

        N = len(pool_chunks)
        doc_tokens: dict[str, Counter] = {}
        doc_lens: dict[str, int] = {}
        df: Counter = Counter()

        for cid, entry in pool_chunks.items():
            title_str = entry.get("title", "")
            toks = _tokenize_multilingual(f"{title_str} {entry['text']}")
            counts = Counter(toks)
            doc_tokens[cid] = counts
            doc_lens[cid] = max(1, len(toks))
            for t in counts:
                df[t] += 1

        avgdl = sum(doc_lens.values()) / max(1, N)
        k1 = 1.5
        b = 0.75

        scored: list[tuple[float, str]] = []
        for cid, counts in doc_tokens.items():
            score = 0.0
            dl = doc_lens[cid]
            for qt in q_tokens:
                tf = counts.get(qt, 0)
                if tf == 0:
                    continue
                n_q = df.get(qt, 0)
                idf = math.log(1.0 + (N - n_q + 0.5) / (n_q + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, cid))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [cid for _, cid in scored]

    def search_with_citations(
        self,
        query: str,
        n_results: int = 3,
        *,
        api_key: str | None = None,
        filters: dict[str, str] | None = None,
        workspace: str = DEFAULT_WORKSPACE,
        rerank: bool = False,
        rerank_top_n: int = 20,
    ) -> list[dict]:
        """Hybrid E5 + Gemini + SQLite FTS5 RRF search with optional Stage-2 cross-encoder reranking."""
        hits, _diag = self.search_with_diagnostics(
            query,
            n_results=n_results,
            api_key=api_key,
            filters=filters,
            workspace=workspace,
            rerank=rerank,
            rerank_top_n=rerank_top_n,
        )
        return hits

    def search_with_diagnostics(
        self,
        query: str,
        n_results: int = 3,
        *,
        api_key: str | None = None,
        filters: dict[str, str] | None = None,
        workspace: str = DEFAULT_WORKSPACE,
        rerank: bool = False,
        rerank_top_n: int = 20,
    ) -> tuple[list[dict], dict[str, Any]]:
        """Execute Stage-1 Hybrid RRF + optional Stage-2 Reranker and return ``(hits, diagnostics)``."""
        ws = normalize_workspace(workspace)
        eff_top_n = max(n_results, min(50, int(rerank_top_n)))
        sel = self.local_provider_selection
        mismatch, mismatch_warn = self.detect_index_backend_mismatch(
            ws, force_scan=False
        )
        counts = self.get_collection_counts(ws)
        diagnostics: dict[str, Any] = {
            "workspace": ws,
            "embedding_backend": self.local_embedding_backend,
            "embedding_provider": getattr(sel, "active_provider", "CPUExecutionProvider"),
            "embedding_variant": getattr(self.local_ef, "loaded_variant", None),
            "reranker_requested": bool(rerank),
            "reranker_applied": False,
            "reranker_backend": "not_requested" if not rerank else "unavailable",
            "reranker_model": None,
            "reranker_warning": None,
            "index_backend_mismatch": mismatch,
            "index_backend_mismatch_warning": mismatch_warn,
            "collection_counts": counts,
        }

        if not query or not query.strip():
            return [], diagnostics

        effective_api_key = (
            self.api_key if api_key is None else (api_key.strip() or None)
        )
        norm_query, _ = normalize_vietnamese_text(query.strip())
        norm_filters = _normalize_search_filters(filters)
        pool_size = (
            max(n_results * 4, eff_top_n, 20) if rerank else max(n_results * 4, 12)
        )

        candidates_by_id: dict[str, dict] = {}
        local_rank_order: list[str] = []
        gemini_rank_order: list[str] = []
        fts_rank_order: list[str] = []

        # 1. Query Local ONNX collection (384d) using `query: ` prefix (embed strictly outside _kb_lock)
        try:
            if counts["local_chunks"] > 0:
                q_vec = self.local_ef.embed_query(norm_query)
                with self._kb_lock:
                    local_col, _, _ = self._get_workspace_collections(ws, create=False)
                    if local_col is not None:
                        ids, docs, metas, dists = _query_filtered_collection(
                            local_col,
                            q_vec=q_vec,
                            pool_size=pool_size,
                            norm_filters=norm_filters,
                        )
                    else:
                        ids, docs, metas, dists = [], [], [], []
                for cid, doc, meta, dist in zip(ids, docs, metas, dists, strict=False):
                    m = meta or {}
                    key = f"local::{cid}"
                    local_rank_order.append(key)
                    candidates_by_id[key] = {
                        "chunk_id": cid,
                        "document_id": m.get("document_id"),
                        "chunk_index": m.get("chunk_index"),
                        "breadcrumb": m.get("breadcrumb"),
                        "loai_van_ban": m.get("loai_van_ban"),
                        "so_hieu": m.get("so_hieu"),
                        "text": doc,
                        "title": m.get("title", "Unknown Document"),
                        "source": m.get("source_url")
                        or m.get("file_path")
                        or m.get("source")
                        or "Local KB",
                        "embedding_mode": m.get("embedding_mode", "local_onnx"),
                        "distance": float(dist) if dist is not None else 1.0,
                        "metadata": m,
                    }
        except Exception as e:
            logger.warning("[ChromaManager] Local collection search warning: %s", e)

        # 2. Query Gemini Cloud collection (768d MRL) if API key configured (embed outside _kb_lock)
        if effective_api_key:
            try:
                if counts["gemini_chunks"] > 0:
                    q_emb = self._get_gemini_embeddings(
                        [norm_query],
                        output_dimensionality=GEMINI_EMBEDDING_DIM,
                        api_key=effective_api_key,
                    )
                    with self._kb_lock:
                        _, gemini_col, _ = self._get_workspace_collections(
                            ws, create=False
                        )
                        if gemini_col is not None:
                            ids, docs, metas, dists = _query_filtered_collection(
                                gemini_col,
                                q_vec=q_emb[0],
                                pool_size=pool_size,
                                norm_filters=norm_filters,
                            )
                        else:
                            ids, docs, metas, dists = [], [], [], []
                    for cid, doc, meta, dist in zip(
                        ids, docs, metas, dists, strict=False
                    ):
                        m = meta or {}
                        key = f"gemini::{cid}"
                        gemini_rank_order.append(key)
                        candidates_by_id[key] = {
                            "chunk_id": cid,
                            "document_id": m.get("document_id"),
                            "chunk_index": m.get("chunk_index"),
                            "breadcrumb": m.get("breadcrumb"),
                            "loai_van_ban": m.get("loai_van_ban"),
                            "so_hieu": m.get("so_hieu"),
                            "text": doc,
                            "title": m.get("title", "Unknown Document"),
                            "source": m.get("source_url")
                            or m.get("file_path")
                            or m.get("source")
                            or "Local KB",
                            "embedding_mode": m.get("embedding_mode", "gemini_api"),
                            "distance": float(dist) if dist is not None else 1.0,
                            "metadata": m,
                        }
            except Exception as e:
                logger.warning("[ChromaManager] Cloud collection search warning: %s", e)

        # 3. Query Persistent SQLite FTS5 Lexical Index scoped to workspace
        if self.fts_index is not None:
            try:
                with self._kb_lock:
                    fts_hits = self.fts_index.search_bm25(
                        norm_query,
                        limit=pool_size,
                        filters=norm_filters or None,
                        workspace=ws,
                    )
                for hit in fts_hits:
                    cid = hit["id"]
                    meta = hit.get("metadata") or {}
                    emb_mode = meta.get("embedding_mode", "local_onnx")
                    prefix = "gemini" if emb_mode == "gemini_api" else "local"
                    key = f"{prefix}::{cid}"
                    fts_rank_order.append(key)
                    if key not in candidates_by_id:
                        candidates_by_id[key] = {
                            "chunk_id": cid,
                            "document_id": meta.get("document_id"),
                            "chunk_index": meta.get("chunk_index"),
                            "breadcrumb": meta.get("breadcrumb"),
                            "loai_van_ban": meta.get("loai_van_ban"),
                            "so_hieu": meta.get("so_hieu"),
                            "text": hit["text"],
                            "title": meta.get("title", "Unknown Document"),
                            "source": meta.get("source_url")
                            or meta.get("file_path")
                            or meta.get("source")
                            or "Local KB",
                            "embedding_mode": emb_mode,
                            "distance": 0.5,
                            "bm25_score": hit.get("bm25_score", 0.0),
                            "metadata": meta,
                        }
                    else:
                        candidates_by_id[key]["bm25_score"] = hit.get("bm25_score", 0.0)
            except Exception as e:
                logger.warning("[ChromaManager] SQLite FTS5 search warning: %s", e)

        if not candidates_by_id:
            return [], diagnostics

        # 4. Exact FTS5 + remaining-pool diacritic-aware BM25 lexical merge.
        if fts_rank_order:
            fts_set = set(fts_rank_order)
            remaining_pool = {
                k: v for k, v in candidates_by_id.items() if k not in fts_set
            }
            extra_ranks = (
                self._compute_bm25_lexical_ranks(norm_query, remaining_pool)
                if remaining_pool
                else []
            )
            lexical_rank_order = list(dict.fromkeys([*fts_rank_order, *extra_ranks]))
        else:
            lexical_rank_order = self._compute_bm25_lexical_ranks(
                norm_query, candidates_by_id
            )

        # 5. Fuse rankings via Reciprocal Rank Fusion (RRF, k=60)
        rrf_scores: dict[str, float] = {cid: 0.0 for cid in candidates_by_id}

        for rank_idx, cid in enumerate(local_rank_order, start=1):
            rrf_scores[cid] += 1.15 / (RRF_K + rank_idx)

        for rank_idx, cid in enumerate(gemini_rank_order, start=1):
            rrf_scores[cid] += 1.15 / (RRF_K + rank_idx)

        for rank_idx, cid in enumerate(lexical_rank_order, start=1):
            if cid in rrf_scores:
                rrf_scores[cid] += 1.0 / (RRF_K + rank_idx)

        ranked_ids = sorted(
            candidates_by_id.keys(),
            key=lambda cid: (rrf_scores[cid], -candidates_by_id[cid]["distance"]),
            reverse=True,
        )

        deduped: list[dict] = []
        seen_texts: set[str] = set()
        limit_stage1 = eff_top_n if rerank else n_results
        for cid in ranked_ids:
            item = dict(candidates_by_id[cid])
            norm_t = item["text"].strip()
            if norm_t in seen_texts:
                continue
            seen_texts.add(norm_t)
            item["rrf_score"] = round(rrf_scores[cid], 5)
            item["id"] = item.pop("chunk_id", cid)
            deduped.append(item)
            if len(deduped) >= limit_stage1:
                break

        # 6. Optional Stage-2 Cross-Encoder Reranker (strictly outside _kb_lock)
        if rerank and deduped:
            rr = self.reranker
            if rr.ensure_loaded():
                passages = [
                    f"{it['breadcrumb']}\n{it['text']}" if it.get("breadcrumb") else it["text"]
                    for it in deduped
                ]
                try:
                    rr_scores = rr.score_pairs(norm_query, passages)
                    for it, sc in zip(deduped, rr_scores, strict=False):
                        it["rerank_score"] = round(float(sc), 5)
                    deduped.sort(
                        key=lambda it: (
                            it.get("rerank_score", 0.0),
                            it.get("rrf_score", 0.0),
                            -it.get("distance", 1.0),
                        ),
                        reverse=True,
                    )
                    diagnostics["reranker_applied"] = True
                    diagnostics["reranker_backend"] = rr.reranker_backend
                    diagnostics["reranker_model"] = rr.loaded_model_id
                except Exception as exc:
                    diagnostics["reranker_applied"] = False
                    diagnostics["reranker_backend"] = "unavailable"
                    diagnostics["reranker_model"] = rr.model_id
                    diagnostics["reranker_warning"] = (
                        f"Stage-2 reranking failed ({exc}); returned Stage-1 RRF results."
                    )
            else:
                diagnostics["reranker_applied"] = False
                diagnostics["reranker_backend"] = getattr(
                    rr, "reranker_backend", "not_installed"
                )
                diagnostics["reranker_model"] = getattr(rr, "model_id", None)
                diagnostics["reranker_warning"] = (
                    f"Stage-2 reranker unavailable ({getattr(rr, 'status_reason', 'not_installed')}); "
                    "returned Stage-1 RRF results."
                )

        return deduped[:n_results], diagnostics

    def search(
        self,
        query: str,
        n_results: int = 3,
        *,
        workspace: str = DEFAULT_WORKSPACE,
        rerank: bool = False,
    ) -> list[str]:
        """Backward-compatible search returning top chunk strings."""
        hits = self.search_with_citations(
            query, n_results=n_results, workspace=workspace, rerank=rerank
        )
        return [h["text"] for h in hits]

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        *,
        workspace: str = DEFAULT_WORKSPACE,
    ) -> list[dict[str, Any]]:
        """Perform pure dense vector search scoped to ``workspace``."""
        ws = normalize_workspace(workspace)
        with self._kb_lock:
            local_col, _, _ = self._get_workspace_collections(ws, create=False)
            total_docs = local_col.count() if local_col is not None else 0
        if total_docs == 0:
            return []

        actual_n = min(n_results, total_docs)
        q_emb = self.local_ef.embed_query(query_text)
        with self._kb_lock:
            local_col, _, _ = self._get_workspace_collections(ws, create=False)
            if local_col is None:
                return []
            res = local_col.query(query_embeddings=[q_emb], n_results=actual_n)
        formatted: list[dict[str, Any]] = []
        if res and res.get("documents") and res["documents"][0]:
            docs = res["documents"][0]
            metas = res["metadatas"][0] if res.get("metadatas") else [{}] * len(docs)
            dists = res["distances"][0] if res.get("distances") else [0.0] * len(docs)
            ids = res["ids"][0] if res.get("ids") else [""] * len(docs)
            for cid, doc, meta, dist in zip(ids, docs, metas, dists, strict=False):
                formatted.append(
                    {
                        "id": cid,
                        "text": doc,
                        "metadata": meta or {},
                        "distance": round(float(dist), 4),
                    }
                )
        return formatted

    def query_hybrid(
        self,
        query_text: str,
        n_results: int = 5,
        rrf_k: int = 60,
        *,
        workspace: str = DEFAULT_WORKSPACE,
        rerank: bool = False,
    ) -> list[dict[str, Any]]:
        """Perform Hybrid Search (Dense Vector + SQLite FTS5 / BM25) with RRF scoped to ``workspace``."""
        ws = normalize_workspace(workspace)
        if self.embedding_model == "all-MiniLM-L6-v2":
            with self._kb_lock:
                local_col, _, _ = self._get_workspace_collections(ws, create=False)
                total_docs = local_col.count() if local_col is not None else 0
            if total_docs == 0:
                return []
            pool_size = min(max(n_results * 3, 15), total_docs)
            dense_results = self.query(
                query_text=query_text, n_results=pool_size, workspace=ws
            )

            doc_lookup: dict[str, dict[str, Any]] = {}
            dense_ranks: dict[str, int] = {}
            bm25_ranks: dict[str, int] = {}

            for rank, item in enumerate(dense_results):
                cid = item["id"]
                dense_ranks[cid] = rank + 1
                doc_lookup[cid] = {
                    "id": cid,
                    "text": item["text"],
                    "metadata": item["metadata"],
                    "distance": item["distance"],
                    "bm25_score": 0.0,
                }

            with self._kb_lock:
                local_col, _, _ = self._get_workspace_collections(ws, create=False)
                all_data = (
                    local_col.get(include=["documents", "metadatas"])
                    if local_col is not None
                    else {}
                )
            all_ids: list[str] = all_data.get("ids") or []
            all_docs: list[str] = all_data.get("documents") or []
            all_metas: list[dict[str, Any]] = all_data.get("metadatas") or [{}] * len(
                all_docs
            )

            tokenized_corpus = [re.findall(r"\w+", doc.lower()) for doc in all_docs]
            tokenized_query = re.findall(r"\w+", query_text.lower())
            if any(tokenized_corpus) and tokenized_query:
                N = len(tokenized_corpus)
                avgdl = sum(len(d) for d in tokenized_corpus) / max(1, N)
                df: Counter = Counter()
                for d in tokenized_corpus:
                    for w in set(d):
                        df[w] += 1
                raw_scores: list[float] = []
                for d in tokenized_corpus:
                    tf_map = Counter(d)
                    dl = max(1, len(d))
                    sc = 0.0
                    for qw in tokenized_query:
                        tf = tf_map.get(qw, 0)
                        if tf == 0:
                            continue
                        nq = df.get(qw, 0)
                        idf = math.log(1.0 + (N - nq + 0.5) / (nq + 0.5))
                        sc += idf * (
                            (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * (dl / avgdl)))
                        )
                    raw_scores.append(sc)
                scored_indices = sorted(
                    range(len(all_ids)), key=lambda i: raw_scores[i], reverse=True
                )
                for rank_idx, doc_idx in enumerate(scored_indices[:pool_size]):
                    if raw_scores[doc_idx] > 0:
                        cid = all_ids[doc_idx]
                        bm25_ranks[cid] = rank_idx + 1
                        if cid not in doc_lookup:
                            doc_lookup[cid] = {
                                "id": cid,
                                "text": all_docs[doc_idx],
                                "metadata": all_metas[doc_idx],
                                "distance": 0.5,
                                "bm25_score": round(float(raw_scores[doc_idx]), 4),
                            }

            rrf_scores: dict[str, float] = {}
            candidates = set(dense_ranks.keys()) | set(bm25_ranks.keys())
            for cid in candidates:
                s = 0.0
                if cid in dense_ranks:
                    s += 1.0 / (rrf_k + dense_ranks[cid])
                if cid in bm25_ranks:
                    s += 1.0 / (rrf_k + bm25_ranks[cid])
                rrf_scores[cid] = s

            sorted_cids = sorted(candidates, key=lambda c: rrf_scores[c], reverse=True)
            out: list[dict[str, Any]] = []
            for cid in sorted_cids[: min(n_results, total_docs)]:
                info = doc_lookup[cid]
                info["rrf_score"] = round(rrf_scores[cid], 6)
                out.append(info)
            return out

        hits = self.search_with_citations(
            query=query_text, n_results=n_results, workspace=ws, rerank=rerank
        )
        return [
            {
                "id": h.get("id", ""),
                "text": h["text"],
                "metadata": h.get("metadata")
                or {"source": h.get("source"), "title": h.get("title")},
                "distance": h.get("distance", 0.5),
                "bm25_score": h.get("bm25_score", 0.0),
                "rrf_score": h.get("rrf_score", 0.0),
                "rerank_score": h.get("rerank_score"),
            }
            for h in hits
        ]

    def get_all_documents(self, *, workspace: str = DEFAULT_WORKSPACE) -> list[dict]:
        """Lists all unique documents within ``workspace`` with chunk counts."""
        ws = normalize_workspace(workspace)
        docs: dict[str, dict] = {}
        seen_chunk_ids: dict[str, set[str]] = {}
        with self._kb_lock:
            for col in self._get_workspace_collections(ws, create=False):
                if col is None:
                    continue
                col_name = str(getattr(col, "name", id(col)))
                try:
                    results = col.get(include=["metadatas"])
                    metas = results.get("metadatas") or []
                    raw_ids = results.get("ids") or [
                        f"{col_name}::{i}" for i in range(len(metas))
                    ]
                    for cid, meta in zip(raw_ids, metas, strict=False):
                        if meta and "document_id" in meta:
                            doc_id = str(meta["document_id"])
                            seen_chunk_ids.setdefault(doc_id, set()).add(str(cid))
                            if doc_id not in docs:
                                entry: dict[str, Any] = {
                                    "id": doc_id,
                                    "workspace": ws,
                                    "title": meta.get("title", "Unknown Document"),
                                    "source": meta.get("source_url")
                                    or meta.get("file_path")
                                    or meta.get("source")
                                    or "Unknown",
                                    "embedding_mode": meta.get(
                                        "embedding_mode", "local_onnx"
                                    ),
                                    "physical_file": meta.get("physical_file"),
                                    "chunk_count": 0,
                                }
                                for extra_k in (
                                    "loai_van_ban",
                                    "so_hieu",
                                    "file_path",
                                    "relative_path",
                                    "source_url",
                                    "firewall_risk_score",
                                ):
                                    if meta.get(extra_k) is not None:
                                        entry[extra_k] = meta[extra_k]
                                docs[doc_id] = entry
                            else:
                                for extra_k in ("loai_van_ban", "so_hieu", "physical_file"):
                                    if (
                                        extra_k not in docs[doc_id]
                                        or docs[doc_id][extra_k] is None
                                    ) and meta.get(extra_k):
                                        docs[doc_id][extra_k] = meta[extra_k]
                except Exception:
                    continue
        for doc_id, entry in docs.items():
            entry["chunk_count"] = len(seen_chunk_ids.get(doc_id, set()))
        return sorted(
            docs.values(),
            key=lambda d: (str(d.get("title", "")).lower(), str(d.get("id", ""))),
        )

    def _delete_document_chunks_locked(
        self, document_id: str, workspace: str = DEFAULT_WORKSPACE
    ) -> tuple[bool, list[str]]:
        """Delete document chunks in Chroma + FTS5 WITHOUT touching ``kb_sync_manifest``."""
        ws = normalize_workspace(workspace)
        collected_chunk_ids: list[str] = []
        physical_files: list[str] = []
        deleted_any = False
        for col in self._get_workspace_collections(ws, create=False):
            if col is None:
                continue
            try:
                existing = col.get(
                    where={"document_id": document_id},
                    include=["metadatas"],
                )
                target_ids = existing.get("ids") if existing else None
                if target_ids:
                    deleted_any = True
                    collected_chunk_ids.extend(target_ids)
                    for m in existing.get("metadatas") or []:
                        pf = (m or {}).get("physical_file") if isinstance(m, dict) else None
                        if pf and str(pf) not in physical_files:
                            physical_files.append(str(pf))
                    col.delete(ids=target_ids)
            except Exception:
                continue
        if self.fts_index is not None:
            with contextlib.suppress(Exception):
                fts_del = self.fts_index.delete_chunks(
                    chunk_ids=collected_chunk_ids,
                    document_id=document_id,
                    workspace=ws,
                )
                if fts_del > 0:
                    deleted_any = True
        if deleted_any:
            self._workspace_backends_cache.pop(ws, None)
        return deleted_any, physical_files

    def delete_document(
        self, document_id: str, *, workspace: str = DEFAULT_WORKSPACE
    ) -> None:
        """Deletes a document AND its sync manifest entries within ``workspace``."""
        ws = normalize_workspace(workspace)
        with self._kb_lock:
            self._delete_document_chunks_locked(document_id, workspace=ws)
            if self.fts_index is not None:
                with contextlib.suppress(Exception):
                    self.fts_index.delete_sync_entries_by_doc_id(ws, document_id)

    def delete_document_if_unreferenced(
        self,
        document_id: str,
        *,
        workspace: str = DEFAULT_WORKSPACE,
        exclude_sync_root_hash: str | None = None,
        exclude_rel_key: str | None = None,
    ) -> tuple[bool, list[str]]:
        """Atomically check manifest refcount and delete chunks only when unreferenced."""
        ws = normalize_workspace(workspace)
        with self._kb_lock:
            if self.fts_index is not None:
                refs = self.fts_index.count_sync_references(
                    ws,
                    document_id,
                    exclude_sync_root_hash=exclude_sync_root_hash,
                    exclude_rel_key=exclude_rel_key,
                )
                if refs > 0:
                    return False, []
            return self._delete_document_chunks_locked(document_id, workspace=ws)

    def reindex_from_kb_dir(
        self,
        kb_dir: str | Path | None = None,
        *,
        workspace: str = DEFAULT_WORKSPACE,
    ) -> dict[str, Any]:
        """Re-index `.md` files preserving document IDs and reconciling ``kb_sync_manifest``."""
        ws = normalize_workspace(workspace)
        base_kb = resolve_default_kb_dir(kb_dir)
        ws_kb = resolve_workspace_kb_dir(base_kb, ws)
        if ws == DEFAULT_WORKSPACE:
            candidate_dirs = [ws_kb] if kb_dir else [ws_kb, base_kb.parent / "kb_data"]
        else:
            candidate_dirs = [ws_kb]

        # 1. Pre-clear snapshot of document metadata + sync manifest keyed by normalized physical_file.
        snap_by_phys: dict[str, dict[str, Any]] = {}
        manifest_rows = (
            self.fts_index.list_sync_manifest(ws) if self.fts_index is not None else []
        )
        manifest_by_doc: dict[str, list[dict[str, Any]]] = {}
        for row in manifest_rows:
            doc_id = str(row["document_id"])
            manifest_by_doc.setdefault(doc_id, []).append(row)
            pf = row.get("physical_file")
            if pf:
                snap_by_phys[_norm_real_path(pf)] = {
                    "document_id": doc_id,
                    "source": row.get("rel_posix") or row.get("sync_root_path"),
                    "physical_file": str(pf),
                }

        for doc in self.get_all_documents(workspace=ws):
            pf = doc.get("physical_file")
            if pf:
                npf = _norm_real_path(pf)
                existing = snap_by_phys.get(npf, {})
                merged = {
                    **existing,
                    "document_id": str(doc["id"]),
                    "title": doc.get("title"),
                    "source": doc.get("source") or existing.get("source"),
                    "file_path": doc.get("file_path"),
                    "relative_path": doc.get("relative_path"),
                    "source_url": doc.get("source_url"),
                    "physical_file": str(pf),
                }
                if doc.get("loai_van_ban"):
                    merged["loai_van_ban"] = doc["loai_van_ban"]
                if doc.get("so_hieu"):
                    merged["so_hieu"] = doc["so_hieu"]
                snap_by_phys[npf] = merged

        # 2. Clear vectors + FTS5 ONLY (keep kb_sync_manifest for reconciliation).
        self.clear(workspace=ws, clear_manifest=False)

        files_indexed = 0
        chunks_indexed = 0
        reindexed_modes: dict[str, str] = {}
        reindexed_counts: dict[str, int] = {}

        for folder in candidate_dirs:
            if not folder.exists():
                continue
            for md_file in sorted(folder.glob("*.md")):
                content = md_file.read_text(encoding="utf-8", errors="ignore")
                fm, body = _parse_and_strip_frontmatter(content)
                if not body:
                    continue

                npf = _norm_real_path(md_file)
                snap = snap_by_phys.get(npf)
                if snap and snap.get("document_id"):
                    preserved_doc_id = str(snap["document_id"])
                    preserved_meta: dict[str, Any] = {
                        k: v
                        for k, v in snap.items()
                        if k != "document_id" and v is not None
                    }
                    preserved_meta.setdefault("title", md_file.name)
                    preserved_meta.setdefault("source", md_file.name)
                    preserved_meta["physical_file"] = str(md_file)
                elif fm.get("goldpan_document_id"):
                    preserved_doc_id = fm["goldpan_document_id"]
                    preserved_meta = {
                        "title": fm.get("title", md_file.name),
                        "source": fm.get("goldpan_source", md_file.name),
                        "file_path": fm.get("goldpan_source", str(md_file)),
                        "physical_file": str(md_file),
                    }
                else:
                    preserved_doc_id = compute_document_id(body, md_file.name)
                    preserved_meta = {
                        "title": md_file.name,
                        "file_path": md_file.name,
                        "source": md_file.name,
                        "physical_file": str(md_file),
                    }

                actual_mode, added = self.ingest_document_with_count(
                    document_id=preserved_doc_id,
                    text=body,
                    metadata=preserved_meta,
                    workspace=ws,
                )
                files_indexed += 1
                chunks_indexed += added
                reindexed_modes[preserved_doc_id] = actual_mode
                reindexed_counts[preserved_doc_id] = added

        # 3. Reconcile kb_sync_manifest against actual_mode & surviving doc_ids.
        if self.fts_index is not None:
            from datetime import datetime, timezone

            now_iso = datetime.now(timezone.utc).isoformat()
            updated_entries: list[tuple[str, str, str, str, int]] = []
            emb_backend = self.local_embedding_backend
            for doc_id, actual_mode in reindexed_modes.items():
                actual_target = (
                    "gemini_api"
                    if actual_mode == "gemini_api"
                    else f"local_onnx:{emb_backend}"
                )
                for row in manifest_by_doc.get(doc_id, []):
                    sync_opts = str(row.get("sync_options") or "")
                    new_hash = hashlib.sha256(
                        f"{sync_opts}|{actual_target}".encode()
                    ).hexdigest()[:16]
                    updated_entries.append(
                        (
                            str(row["sync_root_hash"]),
                            str(row["rel_key"]),
                            new_hash,
                            now_iso,
                            int(reindexed_counts.get(doc_id, 0)),
                        )
                    )
            with self._kb_lock:
                self.fts_index.reconcile_sync_manifest(
                    ws, updated_entries, set(reindexed_modes.keys())
                )

        return {
            "workspace": ws,
            "collection": (
                self.collection_name
                if ws == DEFAULT_WORKSPACE
                else workspace_collection_names(ws)[0]
            ),
            "embedding_model": self.embedding_model,
            "embedding_backend": self.local_embedding_backend,
            "files_indexed": files_indexed,
            "total_v3_chunks": self.count(workspace=ws),
            "fts5_chunks": (
                self.fts_index.count(workspace=ws) if self.fts_index else 0
            ),
        }

    def audit_kb(
        self,
        *,
        workspace: str = DEFAULT_WORKSPACE,
        all_workspaces: bool = False,
    ) -> dict[str, Any]:
        """Scan chunks with AgentContextFirewall(mode='audit') + authoritative backend mismatch check."""
        target_workspaces = (
            self.list_workspaces() if all_workspaces else [normalize_workspace(workspace)]
        )
        firewall = AgentContextFirewall(mode="audit")
        collections_scanned: dict[str, int] = {}
        residual_unknowns: list[str] = []
        findings: list[dict[str, Any]] = []
        total_scanned = 0
        total_attempted = 0
        mismatch_found = False

        for ws in target_workspaces:
            mm, mm_warn = self.detect_index_backend_mismatch(ws, force_scan=True)
            if mm and mm_warn:
                mismatch_found = True
                residual_unknowns.append(mm_warn)

            with self._kb_lock:
                local_col, gemini_col, legacy_col = self._get_workspace_collections(
                    ws, create=False
                )
            local_fallback_name = (
                self.collection_name
                if ws == DEFAULT_WORKSPACE
                else workspace_collection_names(ws)[0]
            )
            gemini_fallback_name = (
                self.COLLECTION_GEMINI
                if ws == DEFAULT_WORKSPACE
                else workspace_collection_names(ws)[1]
            )
            raw_collections: list[tuple[str, Any]] = [
                (local_fallback_name, local_col),
                (gemini_fallback_name, gemini_col),
            ]
            if legacy_col is not None:
                raw_legacy_name = getattr(legacy_col, "name", None)
                legacy_name = (
                    raw_legacy_name
                    if isinstance(raw_legacy_name, str) and raw_legacy_name
                    else "goldpan_kb"
                )
                raw_collections.append((legacy_name, legacy_col))

            seen_names: set[str] = set()
            for fallback_name, col in raw_collections:
                if col is None:
                    continue
                raw_name = getattr(col, "name", None)
                col_name = (
                    raw_name if isinstance(raw_name, str) and raw_name else fallback_name
                )
                if col_name in seen_names:
                    continue
                seen_names.add(col_name)
                total_attempted += 1
                try:
                    with self._kb_lock:
                        data = col.get(include=["documents", "metadatas"])
                except Exception as e:
                    logger.warning(
                        "[ChromaManager] Failed to scan collection '%s' during audit: %s",
                        col_name,
                        e,
                    )
                    residual_unknowns.append(
                        f"Failed to scan collection '{col_name}': {e}"
                    )
                    continue

                ids = data.get("ids") or []
                docs = data.get("documents") or []
                metas = data.get("metadatas") or [{}] * len(docs)
                collections_scanned[col_name] = len(ids)
                total_scanned += len(ids)

                for cid, doc_text, meta in zip(ids, docs, metas, strict=False):
                    _, report = firewall.process_text(doc_text or "")
                    if report.is_suspicious:
                        findings.append(
                            {
                                "workspace": ws,
                                "collection": col_name,
                                "chunk_id": cid,
                                "source": (meta or {}).get("source_url")
                                or (meta or {}).get("file_path")
                                or (meta or {}).get("source")
                                or "unknown",
                                "risk_score": report.risk_score,
                                "signals": report.signals,
                            }
                        )

        ws_label = "all" if all_workspaces else target_workspaces[0]
        col_label = (
            self.collection_name
            if (not all_workspaces and target_workspaces[0] == DEFAULT_WORKSPACE)
            else (
                "all_workspaces"
                if all_workspaces
                else workspace_collection_names(target_workspaces[0])[0]
            )
        )
        return {
            "workspace": ws_label,
            "workspaces_scanned": target_workspaces,
            "collection": col_label,
            "total_chunks_scanned": total_scanned,
            "suspicious_chunks_count": len(findings),
            "index_backend_mismatch": mismatch_found,
            "status": "clean" if not findings else "suspicious_items_detected",
            "findings": findings,
            "collections_scanned": collections_scanned,
            "coverage": {
                "completeness": "complete" if not residual_unknowns else "partial",
                "collections_scanned_count": len(collections_scanned),
                "collections_attempted_count": total_attempted,
            },
            "residual_unknowns": residual_unknowns,
        }

    def count(self, *, workspace: str = DEFAULT_WORKSPACE) -> int:
        ws = normalize_workspace(workspace)
        with self._kb_lock:
            local_col, _, _ = self._get_workspace_collections(ws, create=False)
            return int(local_col.count()) if local_col is not None else 0

    def clear(
        self,
        *,
        workspace: str = DEFAULT_WORKSPACE,
        clear_manifest: bool = True,
    ) -> None:
        ws = normalize_workspace(workspace)
        with self._kb_lock:
            if ws == DEFAULT_WORKSPACE:
                local_name = self.collection_name
                gemini_name = self.COLLECTION_GEMINI
            elif self.embedding_model == "all-MiniLM-L6-v2":
                local_name = f"{self.COLLECTION_V2_LEGACY}__ws_{ws}"
                _, gemini_name = workspace_collection_names(ws)
            else:
                local_name, gemini_name = workspace_collection_names(ws)

            with contextlib.suppress(Exception):
                self.client.delete_collection(local_name)
            if ws != DEFAULT_WORKSPACE:
                with contextlib.suppress(Exception):
                    self.client.delete_collection(gemini_name)
            else:
                if self.embedding_model == "all-MiniLM-L6-v2":
                    self.local_collection = self.client.get_or_create_collection(
                        name=self.COLLECTION_V2_LEGACY,
                        embedding_function=self.local_ef,
                        metadata={
                            "description": "GoldPan Legacy v2 Knowledge Base",
                            "embedding_model": "all-MiniLM-L6-v2",
                            "dimension": 384,
                            "schema_version": "2.1",
                        },
                    )
                else:
                    self.local_collection = self.client.get_or_create_collection(
                        name=self.COLLECTION_V3,
                        embedding_function=self.local_ef,
                        metadata={
                            "description": "GoldPan AI v3 Multilingual E5 Knowledge Base",
                            "embedding_model": "intfloat/multilingual-e5-small",
                            "dimension": 384,
                            "schema_version": "3.0",
                        },
                    )
            if self.fts_index is not None:
                self.fts_index.clear(workspace=ws)
                if clear_manifest:
                    self.fts_index.clear_sync_manifest(ws)
            self._workspace_backends_cache.pop(ws, None)
