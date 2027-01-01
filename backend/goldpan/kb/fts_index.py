"""Persistent SQLite FTS5 Lexical Index & Multi-Workspace Sync Manifest for GoldPan AI v3.6."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..filters.vn_encoding import fold_vietnamese_diacritics, normalize_vietnamese_text
from .workspaces import DEFAULT_WORKSPACE, normalize_workspace

_WORD_RE = re.compile(r"[0-9a-zA-ZÀ-ỹđĐ]+(?:[/_-][0-9a-zA-ZÀ-ỹđĐ]+)*")

# Legacy 44 ASCII-folded stopwords (used strictly for ASCII / unaccented tokens).
_VN_STOPWORDS: frozenset[str] = frozenset(
    {
        "va",
        "cua",
        "la",
        "co",
        "nhung",
        "cac",
        "duoc",
        "trong",
        "cho",
        "voi",
        "theo",
        "tai",
        "nay",
        "do",
        "khi",
        "ve",
        "nhu",
        "the",
        "nao",
        "bao",
        "nhieu",
        "from",
        "with",
        "that",
        "this",
        "which",
        "what",
        "how",
        "are",
        "for",
        "and",
        "in",
        "to",
        "of",
        "on",
        "as",
        "by",
        "or",
        "an",
        "is",
        "be",
        "such",
        "must",
        "many",
    }
)

# Diacritic-aware Vietnamese stopwords + English stopwords.
# Accented Vietnamese tokens (where raw != folded) are ONLY matched against this set so
# content words like "tài", "bảo", "cơ", "cổ", "thể", "độ", "dược", "khí", "vé" survive!
_VN_STOPWORDS_ACCENTED: frozenset[str] = frozenset(
    {
        "và",
        "của",
        "là",
        "có",
        "những",
        "các",
        "được",
        "trong",
        "cho",
        "với",
        "theo",
        "tại",
        "này",
        "đó",
        "khi",
        "về",
        "như",
        "thế",
        "nào",
        "bao",
        "nhiêu",
        "bởi",
        "từ",
        "để",
        "nếu",
        "hoặc",
        "nhưng",
        "hay",
        "mà",
        "đã",
        "đang",
        "sẽ",
        "nên",
        "vào",
        "ra",
        "lên",
        "xuống",
        "đến",
        "thì",
        "cũng",
        "rất",
        "một",
        "không",
        "chỉ",
        "from",
        "with",
        "that",
        "this",
        "which",
        "what",
        "how",
        "are",
        "for",
        "and",
        "in",
        "to",
        "of",
        "on",
        "as",
        "by",
        "or",
        "an",
        "is",
        "be",
        "such",
        "must",
        "many",
    }
)


def is_stopword_token(raw_tok: str, folded_tok: str | None = None) -> bool:
    """Diacritic-aware stopword check preventing collisions on accented Vietnamese words."""
    raw = (raw_tok or "").lower()
    if not raw:
        return True
    folded = fold_vietnamese_diacritics(raw) if folded_tok is None else folded_tok.lower()
    if raw != folded:
        return raw in _VN_STOPWORDS_ACCENTED
    return folded in _VN_STOPWORDS


def normalize_filter_value(val: str) -> str:
    """Unicode-exact filter normalization: NFC, collapse whitespace, strip, uppercase."""
    return unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(val))).strip().upper()


def _extract_search_tokens_and_bigrams(text: str, fold: bool = False) -> list[str]:
    """Tokenize text into unigrams and adjacent compound bigrams."""
    target = (
        fold_vietnamese_diacritics(text)
        if fold
        else normalize_vietnamese_text(text)[0].lower()
    )
    raw_words = [
        w.replace("/", "_").replace("-", "_") for w in _WORD_RE.findall(target)
    ]
    words = [w for w in raw_words if len(w) > 1 or w.isdigit()]
    bigrams: list[str] = []
    for i in range(len(words) - 1):
        w1, w2 = words[i], words[i + 1]
        if fold:
            sw1 = w1 in _VN_STOPWORDS
            sw2 = w2 in _VN_STOPWORDS
        else:
            sw1 = is_stopword_token(w1)
            sw2 = is_stopword_token(w2)
        if not sw1 and not sw2:
            bigrams.append(f"{w1}_{w2}")
    return words + bigrams


_SCHEMA_V2_META_SQL = """
CREATE TABLE IF NOT EXISTS kb_chunks_meta (
    workspace TEXT NOT NULL DEFAULT 'default',
    chunk_id TEXT NOT NULL,
    source TEXT,
    raw_text TEXT,
    metadata_json TEXT,
    document_id TEXT,
    loai_van_ban TEXT,
    so_hieu TEXT,
    PRIMARY KEY (workspace, chunk_id)
);
"""

_SCHEMA_V2_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS kb_chunks_fts USING fts5(
    workspace UNINDEXED,
    chunk_id UNINDEXED,
    source,
    text_nfc,
    text_folded,
    tokenize = 'unicode61'
);
"""

_SCHEMA_SYNC_MANIFEST_SQL = """
CREATE TABLE IF NOT EXISTS kb_sync_manifest (
    workspace TEXT NOT NULL DEFAULT 'default',
    sync_root_hash TEXT NOT NULL,
    sync_root_path TEXT NOT NULL,
    rel_key TEXT NOT NULL,
    rel_posix TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    sync_options TEXT NOT NULL DEFAULT '',
    options_hash TEXT NOT NULL,
    document_id TEXT NOT NULL,
    physical_file TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (workspace, sync_root_hash, rel_key)
);
CREATE INDEX IF NOT EXISTS idx_sync_manifest_ws_doc
    ON kb_sync_manifest(workspace, document_id);
"""


def _create_meta_indexes(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_kb_meta_ws_document_id ON kb_chunks_meta(workspace, document_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_kb_meta_ws_source ON kb_chunks_meta(workspace, source)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_kb_meta_ws_loai_van_ban ON kb_chunks_meta(workspace, loai_van_ban)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_kb_meta_ws_so_hieu ON kb_chunks_meta(workspace, so_hieu)"
    )


def _backfill_meta_filter_cols(conn: sqlite3.Connection) -> None:
    """Python-side Unicode-exact backfill (never SQLite UPPER(), which is ASCII-only)."""
    rows = conn.execute(
        "SELECT workspace, chunk_id, document_id, loai_van_ban, so_hieu, metadata_json FROM kb_chunks_meta"
    ).fetchall()
    updates: list[tuple[str | None, str | None, str | None, str, str]] = []
    for row in rows:
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except Exception:
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        raw_doc_id = meta.get("document_id")
        norm_doc_id = (
            str(raw_doc_id).strip()
            if raw_doc_id is not None and str(raw_doc_id).strip()
            else None
        )
        raw_loai = meta.get("loai_van_ban")
        norm_loai = (
            normalize_filter_value(str(raw_loai))
            if raw_loai is not None and str(raw_loai).strip()
            else None
        )
        raw_so_hieu = meta.get("so_hieu")
        norm_so_hieu = (
            normalize_filter_value(str(raw_so_hieu))
            if raw_so_hieu is not None and str(raw_so_hieu).strip()
            else None
        )
        if (
            row["document_id"] != norm_doc_id
            or row["loai_van_ban"] != norm_loai
            or row["so_hieu"] != norm_so_hieu
        ):
            updates.append(
                (
                    norm_doc_id,
                    norm_loai,
                    norm_so_hieu,
                    str(row["workspace"]),
                    str(row["chunk_id"]),
                )
            )
    if updates:
        conn.executemany(
            """
            UPDATE kb_chunks_meta
            SET document_id = ?, loai_van_ban = ?, so_hieu = ?
            WHERE workspace = ? AND chunk_id = ?
            """,
            updates,
        )


class SQLiteFTS5Index:
    """Persistent SQLite FTS5 lexical index (schema v2) with workspace isolation & sync manifest."""

    SCHEMA_VERSION = 2

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        # Configure WAL and busy_timeout strictly OUTSIDE BEGIN IMMEDIATE.
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=15000;")

            conn.execute("BEGIN IMMEDIATE")
            user_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if user_ver < self.SCHEMA_VERSION:
                has_meta = (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='kb_chunks_meta'"
                    ).fetchone()
                    is not None
                )
                has_fts = (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='kb_chunks_fts'"
                    ).fetchone()
                    is not None
                )

                if not has_meta:
                    # Branch A: Fresh DB -> create v2 schema directly.
                    conn.execute(_SCHEMA_V2_META_SQL)
                    _create_meta_indexes(conn)
                    if not has_fts:
                        conn.execute(_SCHEMA_V2_FTS_SQL)
                else:
                    # Branch B: Legacy v1 / v3.3 DB -> atomic migration to v2 under 'default'.
                    existing_cols = {
                        str(row["name"])
                        for row in conn.execute(
                            "PRAGMA table_info(kb_chunks_meta)"
                        ).fetchall()
                    }
                    if "workspace" not in existing_cols:
                        doc_expr = "document_id" if "document_id" in existing_cols else "NULL"
                        loai_expr = "loai_van_ban" if "loai_van_ban" in existing_cols else "NULL"
                        so_hieu_expr = "so_hieu" if "so_hieu" in existing_cols else "NULL"
                        conn.execute(
                            """
                            CREATE TABLE kb_chunks_meta_v2 (
                                workspace TEXT NOT NULL DEFAULT 'default',
                                chunk_id TEXT NOT NULL,
                                source TEXT,
                                raw_text TEXT,
                                metadata_json TEXT,
                                document_id TEXT,
                                loai_van_ban TEXT,
                                so_hieu TEXT,
                                PRIMARY KEY (workspace, chunk_id)
                            );
                            """
                        )
                        conn.execute(
                            f"""
                            INSERT INTO kb_chunks_meta_v2 (
                                workspace, chunk_id, source, raw_text, metadata_json,
                                document_id, loai_van_ban, so_hieu
                            )
                            SELECT 'default', chunk_id, source, raw_text, metadata_json,
                                   {doc_expr}, {loai_expr}, {so_hieu_expr}
                            FROM kb_chunks_meta
                            """
                        )
                        conn.execute("DROP TABLE kb_chunks_meta")
                        conn.execute("ALTER TABLE kb_chunks_meta_v2 RENAME TO kb_chunks_meta")
                    _create_meta_indexes(conn)
                    _backfill_meta_filter_cols(conn)

                    # Migrate FTS5 virtual table to include workspace UNINDEXED.
                    fts_cols = (
                        {
                            str(row["name"])
                            for row in conn.execute(
                                "PRAGMA table_info(kb_chunks_fts)"
                            ).fetchall()
                        }
                        if has_fts
                        else set()
                    )
                    if not has_fts:
                        conn.execute(_SCHEMA_V2_FTS_SQL)
                    elif "workspace" not in fts_cols:
                        conn.execute(
                            """
                            CREATE VIRTUAL TABLE kb_chunks_fts_v2 USING fts5(
                                workspace UNINDEXED,
                                chunk_id UNINDEXED,
                                source,
                                text_nfc,
                                text_folded,
                                tokenize = 'unicode61'
                            );
                            """
                        )
                        conn.execute(
                            """
                            INSERT INTO kb_chunks_fts_v2 (workspace, chunk_id, source, text_nfc, text_folded)
                            SELECT 'default', chunk_id, source, text_nfc, text_folded
                            FROM kb_chunks_fts
                            """
                        )
                        conn.execute("DROP TABLE kb_chunks_fts")
                        conn.execute("ALTER TABLE kb_chunks_fts_v2 RENAME TO kb_chunks_fts")

                for stmt in _SCHEMA_SYNC_MANIFEST_SQL.strip().split(";"):
                    s = stmt.strip()
                    if s:
                        conn.execute(s)
                conn.execute(f"PRAGMA user_version = {self.SCHEMA_VERSION}")
            else:
                for stmt in _SCHEMA_SYNC_MANIFEST_SQL.strip().split(";"):
                    s = stmt.strip()
                    if s:
                        conn.execute(s)
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def upsert_chunks(
        self,
        chunk_ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
        *,
        workspace: str = DEFAULT_WORKSPACE,
    ) -> None:
        """Insert or update chunks in SQLite FTS5 atomically within ``workspace``."""
        ws = normalize_workspace(workspace)
        if not chunk_ids:
            return
        with self._connect() as conn:
            for cid, text, meta in zip(chunk_ids, texts, metadatas, strict=False):
                source = str(meta.get("source", ""))
                raw_doc_id = meta.get("document_id")
                document_id = (
                    str(raw_doc_id).strip()
                    if raw_doc_id is not None and str(raw_doc_id).strip()
                    else None
                )
                raw_loai = meta.get("loai_van_ban")
                loai_van_ban = (
                    normalize_filter_value(str(raw_loai))
                    if raw_loai is not None and str(raw_loai).strip()
                    else None
                )
                raw_so_hieu = meta.get("so_hieu")
                so_hieu = (
                    normalize_filter_value(str(raw_so_hieu))
                    if raw_so_hieu is not None and str(raw_so_hieu).strip()
                    else None
                )
                nfc_tokens = " ".join(
                    _extract_search_tokens_and_bigrams(text, fold=False)
                )
                folded_tokens = " ".join(
                    _extract_search_tokens_and_bigrams(text, fold=True)
                )

                conn.execute(
                    "DELETE FROM kb_chunks_fts WHERE workspace = ? AND chunk_id = ?",
                    (ws, cid),
                )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO kb_chunks_meta (
                        workspace, chunk_id, source, raw_text, metadata_json,
                        document_id, loai_van_ban, so_hieu
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ws,
                        cid,
                        source,
                        text,
                        json.dumps({**meta, "workspace": ws}, ensure_ascii=False),
                        document_id,
                        loai_van_ban,
                        so_hieu,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO kb_chunks_fts (workspace, chunk_id, source, text_nfc, text_folded)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (ws, cid, source, nfc_tokens, folded_tokens),
                )
            conn.commit()

    def search_bm25(
        self,
        query: str,
        limit: int = 10,
        filters: dict[str, str] | None = None,
        *,
        workspace: str = DEFAULT_WORKSPACE,
    ) -> list[dict[str, Any]]:
        """Query the persistent FTS5 index using BM25 scoped strictly to ``workspace``."""
        ws = normalize_workspace(workspace)
        if not query or not query.strip():
            return []

        nfc_terms = [
            t
            for t in _extract_search_tokens_and_bigrams(query, fold=False)
            if not is_stopword_token(t)
        ]
        folded_terms = [
            t
            for t in _extract_search_tokens_and_bigrams(query, fold=True)
            if t not in _VN_STOPWORDS
        ]

        safe_nfc = [re.sub(r"[^\w]", "", t) for t in nfc_terms]
        safe_folded = [re.sub(r"[^\w]", "", t) for t in folded_terms]
        safe_nfc = [t for t in safe_nfc if t]
        safe_folded = [t for t in safe_folded if t]

        if not safe_nfc and not safe_folded:
            return []

        clauses: list[str] = []
        for tok in dict.fromkeys(safe_nfc[:24]):
            clauses.append(f'text_nfc:"{tok}"')
        for tok in dict.fromkeys(safe_folded[:24]):
            clauses.append(f'text_folded:"{tok}"')

        match_expr = " OR ".join(clauses)
        if not match_expr:
            return []

        where_parts = [
            "kb_chunks_fts MATCH ?",
            "f.workspace = ?",
            "m.workspace = ?",
        ]
        params: list[Any] = [match_expr, ws, ws]
        if filters:
            doc_id = filters.get("document_id")
            if doc_id is not None and str(doc_id).strip():
                where_parts.append("m.document_id = ?")
                params.append(str(doc_id).strip())
            source = filters.get("source")
            if source is not None and str(source).strip():
                src_val = str(source).strip()
                where_parts.append(
                    "(m.source = ? OR json_extract(m.metadata_json, '$.source_url') = ? "
                    "OR json_extract(m.metadata_json, '$.file_path') = ?)"
                )
                params.extend([src_val, src_val, src_val])
            loai = filters.get("loai_van_ban")
            if loai is not None and str(loai).strip():
                where_parts.append("m.loai_van_ban = ?")
                params.append(normalize_filter_value(str(loai)))
            so_hieu = filters.get("so_hieu")
            if so_hieu is not None and str(so_hieu).strip():
                where_parts.append("m.so_hieu = ?")
                params.append(normalize_filter_value(str(so_hieu)))

        params.append(max(1, limit))
        sql = f"""
            SELECT
                f.chunk_id AS chunk_id,
                m.raw_text AS raw_text,
                m.metadata_json AS metadata_json,
                bm25(kb_chunks_fts, 0.0, 0.0, 1.5, 3.0, 2.0) AS bm25_score
            FROM kb_chunks_fts f
            JOIN kb_chunks_meta m
              ON f.workspace = m.workspace AND f.chunk_id = m.chunk_id
            WHERE {" AND ".join(where_parts)}
            ORDER BY bm25_score ASC
            LIMIT ?
        """
        results: list[dict[str, Any]] = []
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            for rank_idx, row in enumerate(rows):
                meta = {}
                try:
                    meta = json.loads(row["metadata_json"] or "{}")
                except Exception:
                    meta = {}
                raw_bm25 = float(row["bm25_score"])
                results.append(
                    {
                        "id": row["chunk_id"],
                        "text": row["raw_text"],
                        "metadata": meta,
                        "bm25_score": abs(raw_bm25),
                        "fts_rank": rank_idx + 1,
                    }
                )
        return results

    def delete_chunks(
        self,
        chunk_ids: list[str] | None = None,
        document_id: str | None = None,
        *,
        workspace: str = DEFAULT_WORKSPACE,
    ) -> int:
        """Delete chunks by explicit chunk_ids or by document_id scoped strictly to ``workspace``."""
        ws = normalize_workspace(workspace)
        deleted = 0
        with self._connect() as conn:
            target_ids: set[str] = set(chunk_ids or [])
            if document_id:
                rows = conn.execute(
                    "SELECT chunk_id FROM kb_chunks_meta WHERE workspace = ? AND (document_id = ? OR chunk_id LIKE ?)",
                    (ws, document_id, f"{document_id}_chunk_%"),
                ).fetchall()
                for r in rows:
                    target_ids.add(str(r["chunk_id"]))
            for cid in target_ids:
                conn.execute(
                    "DELETE FROM kb_chunks_fts WHERE workspace = ? AND chunk_id = ?",
                    (ws, cid),
                )
                cur = conn.execute(
                    "DELETE FROM kb_chunks_meta WHERE workspace = ? AND chunk_id = ?",
                    (ws, cid),
                )
                deleted += cur.rowcount
            conn.commit()
        return deleted

    def count(self, *, workspace: str = DEFAULT_WORKSPACE) -> int:
        ws = normalize_workspace(workspace)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM kb_chunks_meta WHERE workspace = ?",
                (ws,),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def clear(self, *, workspace: str = DEFAULT_WORKSPACE) -> None:
        ws = normalize_workspace(workspace)
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_chunks_fts WHERE workspace = ?", (ws,))
            conn.execute("DELETE FROM kb_chunks_meta WHERE workspace = ?", (ws,))
            conn.commit()

    # ── Sync manifest operations (same WAL database for atomicity) ──

    def get_sync_manifest(
        self, workspace: str, sync_root_hash: str
    ) -> dict[str, dict[str, Any]]:
        ws = normalize_workspace(workspace)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT workspace, sync_root_hash, sync_root_path, rel_key, rel_posix,
                       content_sha256, sync_options, options_hash, document_id,
                       physical_file, chunk_count, updated_at
                FROM kb_sync_manifest
                WHERE workspace = ? AND sync_root_hash = ?
                """,
                (ws, sync_root_hash),
            ).fetchall()
        return {str(r["rel_key"]): dict(r) for r in rows}

    def list_sync_manifest(self, workspace: str) -> list[dict[str, Any]]:
        ws = normalize_workspace(workspace)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT workspace, sync_root_hash, sync_root_path, rel_key, rel_posix,
                       content_sha256, sync_options, options_hash, document_id,
                       physical_file, chunk_count, updated_at
                FROM kb_sync_manifest
                WHERE workspace = ?
                """,
                (ws,),
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_sync_entry(
        self,
        *,
        workspace: str,
        sync_root_hash: str,
        sync_root_path: str,
        rel_key: str,
        rel_posix: str,
        content_sha256: str,
        sync_options: str,
        options_hash: str,
        document_id: str,
        physical_file: str | None,
        chunk_count: int,
        updated_at: str | None = None,
    ) -> None:
        ws = normalize_workspace(workspace)
        ts = updated_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO kb_sync_manifest (
                    workspace, sync_root_hash, sync_root_path, rel_key, rel_posix,
                    content_sha256, sync_options, options_hash, document_id,
                    physical_file, chunk_count, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ws,
                    sync_root_hash,
                    sync_root_path,
                    rel_key,
                    rel_posix,
                    content_sha256,
                    sync_options,
                    options_hash,
                    document_id,
                    physical_file,
                    int(chunk_count),
                    ts,
                ),
            )
            conn.commit()

    def delete_sync_entries(
        self, workspace: str, sync_root_hash: str, rel_keys: list[str]
    ) -> int:
        if not rel_keys:
            return 0
        ws = normalize_workspace(workspace)
        deleted = 0
        with self._connect() as conn:
            for rk in rel_keys:
                cur = conn.execute(
                    """
                    DELETE FROM kb_sync_manifest
                    WHERE workspace = ? AND sync_root_hash = ? AND rel_key = ?
                    """,
                    (ws, sync_root_hash, rk),
                )
                deleted += cur.rowcount
            conn.commit()
        return deleted

    def delete_sync_entries_by_doc_id(self, workspace: str, document_id: str) -> int:
        ws = normalize_workspace(workspace)
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM kb_sync_manifest WHERE workspace = ? AND document_id = ?",
                (ws, document_id),
            )
            conn.commit()
            return int(cur.rowcount)

    def count_sync_references(
        self,
        workspace: str,
        document_id: str,
        *,
        exclude_sync_root_hash: str | None = None,
        exclude_rel_key: str | None = None,
    ) -> int:
        ws = normalize_workspace(workspace)
        with self._connect() as conn:
            if exclude_sync_root_hash is not None and exclude_rel_key is not None:
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM kb_sync_manifest
                    WHERE workspace = ? AND document_id = ?
                      AND NOT (sync_root_hash = ? AND rel_key = ?)
                    """,
                    (ws, document_id, exclude_sync_root_hash, exclude_rel_key),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM kb_sync_manifest
                    WHERE workspace = ? AND document_id = ?
                    """,
                    (ws, document_id),
                ).fetchone()
        return int(row["cnt"]) if row else 0

    def reconcile_sync_manifest(
        self,
        workspace: str,
        updated_entries: list[tuple[str, str, str, str, int]],
        surviving_doc_ids: set[str],
    ) -> tuple[int, int]:
        """Update ``(options_hash, chunk_count)`` for surviving rows and prune dead doc_ids.

        Each tuple in ``updated_entries`` is ``(sync_root_hash, rel_key, options_hash, updated_at, chunk_count)``.
        """
        ws = normalize_workspace(workspace)
        updated = 0
        removed = 0
        with self._connect() as conn:
            for root_h, rk, opts_h, ts, cnt in updated_entries:
                cur = conn.execute(
                    """
                    UPDATE kb_sync_manifest
                    SET options_hash = ?, chunk_count = ?, updated_at = ?
                    WHERE workspace = ? AND sync_root_hash = ? AND rel_key = ?
                    """,
                    (opts_h, int(cnt), ts, ws, root_h, rk),
                )
                updated += cur.rowcount
            rows = conn.execute(
                "SELECT sync_root_hash, rel_key, document_id FROM kb_sync_manifest WHERE workspace = ?",
                (ws,),
            ).fetchall()
            for r in rows:
                if str(r["document_id"]) not in surviving_doc_ids:
                    cur = conn.execute(
                        """
                        DELETE FROM kb_sync_manifest
                        WHERE workspace = ? AND sync_root_hash = ? AND rel_key = ?
                        """,
                        (ws, str(r["sync_root_hash"]), str(r["rel_key"])),
                    )
                    removed += cur.rowcount
            conn.commit()
        return updated, removed

    def clear_sync_manifest(self, workspace: str) -> None:
        ws = normalize_workspace(workspace)
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_sync_manifest WHERE workspace = ?", (ws,))
            conn.commit()

    def list_workspaces(self) -> list[str]:
        found: set[str] = set()
        with self._connect() as conn:
            for table in ("kb_chunks_meta", "kb_sync_manifest"):
                rows = conn.execute(f"SELECT DISTINCT workspace FROM {table}").fetchall()
                for r in rows:
                    if r["workspace"]:
                        found.add(str(r["workspace"]))
        return sorted(found)
