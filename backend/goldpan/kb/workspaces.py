"""Pure-stdlib workspace validation, collection naming, and directory routing.

Safe to import on bare wheels (zero chromadb / onnxruntime / tokenizers imports).
"""

from __future__ import annotations

import re
from pathlib import Path

DEFAULT_WORKSPACE: str = "default"
LOCAL_COLLECTION_PREFIX: str = "goldpan_kb_e5_v3"
GEMINI_COLLECTION_PREFIX: str = "goldpan_kb_gemini"
_WS_COLLECTION_MARKER: str = "__ws_"

# 1..40 chars, lowercase ASCII letters/digits, optional internal '_' or '-'.
# Max collection name: len("goldpan_kb_gemini__ws_") + 40 = 22 + 40 = 62 <= 63 (Chroma limit).
_RE_WORKSPACE_SLUG = re.compile(r"^[a-z0-9](?:[a-z0-9_-]{0,38}[a-z0-9])?$")

RESERVED_WORKSPACES: frozenset[str] = frozenset(
    {"outline", "chunk", "workspaces", "all"}
)

_WINDOWS_DEVICE_NAMES: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


def normalize_workspace(raw: str | None) -> str:
    """Validate and normalize a Knowledge Base workspace slug.

    - ``None`` resolves to ``"default"`` for backward compatibility.
    - Empty/whitespace strings, invalid characters, uppercase, path separators,
      reserved routing names, and Windows device names raise ``ValueError``.
    """
    if raw is None:
        return DEFAULT_WORKSPACE
    if not isinstance(raw, str):
        raise ValueError(
            f"Workspace must be a string or None, got {type(raw).__name__}."
        )
    if not raw or raw != raw.strip():
        raise ValueError(
            "Invalid workspace name: must be a non-empty lowercase slug matching "
            "'^[a-z0-9](?:[a-z0-9_-]{0,38}[a-z0-9])?$' with no surrounding whitespace."
        )
    if not _RE_WORKSPACE_SLUG.match(raw):
        raise ValueError(
            f"Invalid workspace name '{raw}': must be 1..40 chars, lowercase ASCII "
            "alphanumeric with optional internal '_' or '-', starting and ending with [a-z0-9]."
        )
    if raw in RESERVED_WORKSPACES:
        raise ValueError(
            f"Reserved workspace name '{raw}' is disallowed; reserved names: "
            f"{', '.join(sorted(RESERVED_WORKSPACES))}."
        )
    if raw in _WINDOWS_DEVICE_NAMES:
        raise ValueError(
            f"Reserved OS device name '{raw}' is not allowed as a workspace name."
        )
    return raw


def workspace_collection_names(workspace: str | None) -> tuple[str, str]:
    """Return ``(local_collection_name, gemini_collection_name)`` for ``workspace``."""
    ws = normalize_workspace(workspace)
    if ws == DEFAULT_WORKSPACE:
        return (LOCAL_COLLECTION_PREFIX, GEMINI_COLLECTION_PREFIX)
    return (
        f"{LOCAL_COLLECTION_PREFIX}{_WS_COLLECTION_MARKER}{ws}",
        f"{GEMINI_COLLECTION_PREFIX}{_WS_COLLECTION_MARKER}{ws}",
    )


def parse_workspace_from_collection_name(name: str) -> str | None:
    """Map a ChromaDB collection name back to its GoldPan workspace slug, or None."""
    if not name or not isinstance(name, str):
        return None
    if name in (LOCAL_COLLECTION_PREFIX, GEMINI_COLLECTION_PREFIX):
        return DEFAULT_WORKSPACE
    for prefix in (LOCAL_COLLECTION_PREFIX, GEMINI_COLLECTION_PREFIX):
        marker = f"{prefix}{_WS_COLLECTION_MARKER}"
        if name.startswith(marker):
            candidate = name[len(marker) :]
            try:
                ws = normalize_workspace(candidate)
            except ValueError:
                return None
            return None if ws == DEFAULT_WORKSPACE else ws
    return None


def resolve_workspace_kb_dir(base_kb_dir: str | Path, workspace: str | None) -> Path:
    """Resolve physical Markdown KB directory for a given workspace.

    - ``"default"`` -> ``Path(base_kb_dir)`` (preserves all legacy ``<kb_dir>/*.md`` files).
    - non-default ``ws`` -> ``Path(base_kb_dir) / "workspaces" / ws``.
    """
    ws = normalize_workspace(workspace)
    base = Path(base_kb_dir)
    if ws == DEFAULT_WORKSPACE:
        return base
    return base / "workspaces" / ws
