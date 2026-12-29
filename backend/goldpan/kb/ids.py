"""Pure-stdlib deterministic document ID hashing for GoldPan Knowledge Base."""

from __future__ import annotations

import unicodedata
import uuid

from ..filters.vn_encoding import normalize_vietnamese_text


def compute_document_id(text: str, source: str | None = None) -> str:
    """Compute a deterministic, content-addressed UUID5 for idempotent ingestion.

    Normalizes Vietnamese encodings (VNI, TCVN3, NFD -> NFC) so identical texts hash identically.
    """
    norm_text, _ = normalize_vietnamese_text((text or "").strip())
    norm_source = unicodedata.normalize("NFC", (source or "").strip())
    seed = f"{norm_source}\n---\n{norm_text}"
    return str(uuid.uuid5(uuid.NAMESPACE_OID, seed))
