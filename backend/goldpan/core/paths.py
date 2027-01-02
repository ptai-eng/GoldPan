"""Unified distribution metadata, lazy extra guards, and checkout-vs-wheel data paths."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import NoReturn

DIST_NAME: str = "goldpan-ai"
APP_DIR_NAME: str = "goldpan"
MCP_SERVER_NAME: str = "goldpan"


def _repo_root_if_checkout() -> Path | None:
    """Return repository root when running from an editable/source checkout."""
    resolved = Path(__file__).resolve()
    if len(resolved.parents) < 4:
        return None
    if resolved.parents[2].name == "backend" and (
        resolved.parents[3] / "pyproject.toml"
    ).is_file():
        return resolved.parents[3]
    return None


def is_repo_checkout() -> bool:
    """Return True when executing from the source repository checkout."""
    return _repo_root_if_checkout() is not None


def _os_user_data_dir() -> Path:
    """Return OS-appropriate user data directory for wheel/uvx installations."""
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = (
            Path(local_app_data)
            if local_app_data
            else Path.home() / "AppData" / "Local"
        )
        return base / APP_DIR_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_DIR_NAME
    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data_home) if xdg_data_home else Path.home() / ".local" / "share"
    return base / APP_DIR_NAME


def resolve_default_data_dir() -> Path:
    """Resolve root data directory: GOLDPAN_DATA_DIR > OS user data dir."""
    env_data_dir = os.environ.get("GOLDPAN_DATA_DIR")
    if env_data_dir and env_data_dir.strip():
        return Path(env_data_dir.strip())
    return _os_user_data_dir()


def resolve_default_chroma_dir(persist_dir: str | Path | None = None) -> Path:
    """Resolve Chroma/FTS5 directory with checkout preservation.

    Precedence:
    explicit arg > GOLDPAN_CHROMA_DIR > GOLDPAN_DATA_DIR/chroma_data >
    <repo>/backend/chroma_data (when running from checkout) > <os_user_data_dir>/chroma_data.
    """
    if persist_dir is not None and str(persist_dir).strip():
        return Path(persist_dir)
    env_chroma = os.environ.get("GOLDPAN_CHROMA_DIR")
    if env_chroma and env_chroma.strip():
        return Path(env_chroma.strip())
    env_data_dir = os.environ.get("GOLDPAN_DATA_DIR")
    if env_data_dir and env_data_dir.strip():
        return Path(env_data_dir.strip()) / "chroma_data"
    repo_root = _repo_root_if_checkout()
    if repo_root is not None:
        return repo_root / "backend" / "chroma_data"
    return _os_user_data_dir() / "chroma_data"


def resolve_default_kb_dir(kb_dir: str | Path | None = None) -> Path:
    """Resolve physical Markdown KB directory with checkout preservation.

    Precedence:
    explicit arg > GOLDPAN_KB_DIR > GOLDPAN_DATA_DIR/KB >
    <repo>/KB (when running from checkout) > <os_user_data_dir>/KB.
    """
    if kb_dir is not None and str(kb_dir).strip():
        return Path(kb_dir)
    env_kb = os.environ.get("GOLDPAN_KB_DIR")
    if env_kb and env_kb.strip():
        return Path(env_kb.strip())
    env_data_dir = os.environ.get("GOLDPAN_DATA_DIR")
    if env_data_dir and env_data_dir.strip():
        return Path(env_data_dir.strip()) / "KB"
    repo_root = _repo_root_if_checkout()
    if repo_root is not None:
        return repo_root / "KB"
    return _os_user_data_dir() / "KB"


def resolve_default_tasks_db(persist_dir: str | Path | None = None) -> Path:
    """Resolve durable SQLite async tasks DB path.

    Precedence: GOLDPAN_TASKS_DB > <resolved_chroma_dir>/goldpan_tasks.db.
    """
    env_tasks = os.environ.get("GOLDPAN_TASKS_DB")
    if env_tasks and env_tasks.strip():
        return Path(env_tasks.strip())
    return resolve_default_chroma_dir(persist_dir) / "goldpan_tasks.db"


def is_legacy_model_cache_env() -> bool:
    """Return True when legacy GOLDPAN_MODEL_CACHE is set and GOLDPAN_MODELS_DIR is unset."""
    env_models = os.environ.get("GOLDPAN_MODELS_DIR")
    env_legacy = os.environ.get("GOLDPAN_MODEL_CACHE")
    return not (env_models and env_models.strip()) and bool(
        env_legacy and env_legacy.strip()
    )


def resolve_default_models_dir(models_dir: str | Path | None = None) -> Path:
    """Resolve managed local ONNX model storage directory.

    Precedence:
    explicit arg > GOLDPAN_MODELS_DIR > legacy GOLDPAN_MODEL_CACHE >
    GOLDPAN_DATA_DIR/models > <os_user_data_dir>/models.

    Invariant: NEVER defaults inside a repository checkout or site-packages.
    """
    if models_dir is not None and str(models_dir).strip():
        return Path(str(models_dir).strip())
    env_models = os.environ.get("GOLDPAN_MODELS_DIR")
    if env_models and env_models.strip():
        return Path(env_models.strip())
    env_legacy = os.environ.get("GOLDPAN_MODEL_CACHE")
    if env_legacy and env_legacy.strip():
        return Path(env_legacy.strip())
    env_data_dir = os.environ.get("GOLDPAN_DATA_DIR")
    if env_data_dir and env_data_dir.strip():
        return Path(env_data_dir.strip()) / "models"
    return _os_user_data_dir() / "models"


def require_extra(package: str, extra: str, feature: str) -> NoReturn:
    """Raise an actionable RuntimeError instructing users how to install an optional extra."""
    raise RuntimeError(
        f"Optional dependency '{package}' is required for {feature}, but it is not installed. "
        f'Install with: pip install "{DIST_NAME}[{extra}]" '
        f'or uvx --from "{DIST_NAME}[{extra}]" goldpan'
    )
