"""Persistent SQLite FTS5 Lexical Index for GoldPan AI v3.0."""

import json
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

from ..filters.vn_encoding import fold_vietnamese_diacritics, normalize_vietnamese_text

_WORD_RE = re.compile(r"[0-9a-zA-ZÀ-ỹđĐ]+(?:[/_-][0-9a-zA-ZÀ-ỹđĐ]+)*")
_VN_STOPWORDS = {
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
        if w1 not in _VN_STOPWORDS and w2 not in _VN_STOPWORDS:
            bigrams.append(f"{w1}_{w2}")
    return words + bigrams


class SQLiteFTS5Index:
    """Persistent SQLite FTS5 lexical index with Vietnamese diacritic folding and compound bigrams."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_chunks_meta (
                    chunk_id TEXT PRIMARY KEY,
                    source TEXT,
                    raw_text TEXT,
                    metadata_json TEXT,
                    document_id TEXT,
                    loai_van_ban TEXT,
                    so_hieu TEXT
                );
                """
            )
            existing_cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(kb_chunks_meta)").fetchall()
            }
            for col_name in ("document_id", "loai_van_ban", "so_hieu"):
                if col_name not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE kb_chunks_meta ADD COLUMN {col_name} TEXT"
                    )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_kb_meta_document_id ON kb_chunks_meta(document_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_kb_meta_source ON kb_chunks_meta(source)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_kb_meta_loai_van_ban ON kb_chunks_meta(loai_van_ban)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_kb_meta_so_hieu ON kb_chunks_meta(so_hieu)"
            )
            # Python-side backfill (never SQLite UPPER(), which is ASCII-only)
            rows = conn.execute(
                "SELECT chunk_id, document_id, loai_van_ban, so_hieu, metadata_json FROM kb_chunks_meta"
            ).fetchall()
            updates: list[tuple[str | None, str | None, str | None, str]] = []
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
                        (norm_doc_id, norm_loai, norm_so_hieu, str(row["chunk_id"]))
                    )
            if updates:
                conn.executemany(
                    """
                    UPDATE kb_chunks_meta
                    SET document_id = ?, loai_van_ban = ?, so_hieu = ?
                    WHERE chunk_id = ?
                    """,
                    updates,
                )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS kb_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    source,
                    text_nfc,
                    text_folded,
                    tokenize = 'unicode61'
                );
                """
            )
            conn.commit()

    def upsert_chunks(
        self,
        chunk_ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Insert or update chunks in SQLite FTS5 atomically."""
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

                conn.execute("DELETE FROM kb_chunks_fts WHERE chunk_id = ?", (cid,))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO kb_chunks_meta (
                        chunk_id, source, raw_text, metadata_json,
                        document_id, loai_van_ban, so_hieu
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        source,
                        text,
                        json.dumps(meta, ensure_ascii=False),
                        document_id,
                        loai_van_ban,
                        so_hieu,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO kb_chunks_fts (chunk_id, source, text_nfc, text_folded)
                    VALUES (?, ?, ?, ?)
                    """,
                    (cid, source, nfc_tokens, folded_tokens),
                )
            conn.commit()

    def search_bm25(
        self,
        query: str,
        limit: int = 10,
        filters: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Query the persistent FTS5 index using BM25 over accented NFC and folded tokens.

        When ``filters`` is provided, exact parameterized SQL predicates are applied
        on ``kb_chunks_meta`` **before** ``LIMIT`` (no ``COLLATE NOCASE``).
        """
        if not query or not query.strip():
            return []

        nfc_terms = [
            t
            for t in _extract_search_tokens_and_bigrams(query, fold=False)
            if fold_vietnamese_diacritics(t) not in _VN_STOPWORDS
        ]
        folded_terms = [
            t
            for t in _extract_search_tokens_and_bigrams(query, fold=True)
            if t not in _VN_STOPWORDS
        ]

        # Sanitize FTS5 query tokens (alphanumeric + underscore only)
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

        where_parts = ["kb_chunks_fts MATCH ?"]
        params: list[Any] = [match_expr]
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
                bm25(kb_chunks_fts, 0.0, 1.5, 3.0, 2.0) AS bm25_score
            FROM kb_chunks_fts f
            JOIN kb_chunks_meta m ON f.chunk_id = m.chunk_id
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
                # bm25() in SQLite FTS5 returns negative values (more negative = better match)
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
        self, chunk_ids: list[str] | None = None, document_id: str | None = None
    ) -> int:
        """Delete chunks by explicit chunk_ids or by document_id prefix from FTS5 and meta tables."""
        deleted = 0
        with self._connect() as conn:
            target_ids: set[str] = set(chunk_ids or [])
            if document_id:
                rows = conn.execute(
                    "SELECT chunk_id FROM kb_chunks_meta WHERE document_id = ? OR chunk_id LIKE ?",
                    (document_id, f"{document_id}_chunk_%"),
                ).fetchall()
                for r in rows:
                    target_ids.add(str(r["chunk_id"]))
            for cid in target_ids:
                conn.execute("DELETE FROM kb_chunks_fts WHERE chunk_id = ?", (cid,))
                cur = conn.execute(
                    "DELETE FROM kb_chunks_meta WHERE chunk_id = ?", (cid,)
                )
                deleted += cur.rowcount
            conn.commit()
        return deleted

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM kb_chunks_meta").fetchone()
            return int(row["cnt"]) if row else 0

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_chunks_fts;")
            conn.execute("DELETE FROM kb_chunks_meta;")
            conn.commit()
