"""Safe MCP client auto-installer for 6 desktop & IDE clients."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..core.paths import DIST_NAME, MCP_SERVER_NAME

SUPPORTED_CLIENTS: tuple[str, ...] = (
    "claude-desktop",
    "claude-code",
    "cursor",
    "antigravity",
    "vscode",
    "windsurf",
)


@dataclass(frozen=True)
class ClientConfigTarget:
    """Resolved config path and schema dialect for an MCP client."""

    client: str
    path: Path
    root_key: str  # "mcpServers" or "servers"
    http_url_key: str  # "url" or "serverUrl"
    include_stdio_type: bool = False


def resolve_client_config_target(
    client: str,
    *,
    scope: str = "user",
    config_path: str | Path | None = None,
    cwd: Path | None = None,
    platform_name: str | None = None,
    home_dir: Path | None = None,
    env: dict[str, str] | None = None,
) -> ClientConfigTarget:
    """Resolve client config file path and JSON structure across Windows/macOS/Linux."""
    norm_client = client.strip().lower()
    if norm_client not in SUPPORTED_CLIENTS:
        raise ValueError(
            f"Unsupported client {client!r}. Expected one of {SUPPORTED_CLIENTS}."
        )
    norm_scope = scope.strip().lower()
    if norm_scope not in ("user", "project"):
        raise ValueError(f"Unsupported scope {scope!r}. Expected 'user' or 'project'.")

    plat = platform_name or sys.platform
    home = home_dir or Path.home()
    eff_env = os.environ if env is None else env
    base_cwd = cwd or Path.cwd()

    root_key = "servers" if norm_client == "vscode" else "mcpServers"
    http_url_key = "serverUrl" if norm_client == "windsurf" else "url"
    include_stdio_type = norm_client == "vscode"

    if config_path is not None:
        return ClientConfigTarget(
            client=norm_client,
            path=Path(config_path),
            root_key=root_key,
            http_url_key=http_url_key,
            include_stdio_type=include_stdio_type,
        )

    if norm_scope == "project":
        if norm_client == "claude-desktop":
            raise ValueError(
                "Client 'claude-desktop' only supports --scope user."
            )
        project_paths = {
            "claude-code": base_cwd / ".mcp.json",
            "cursor": base_cwd / ".cursor" / "mcp.json",
            "antigravity": base_cwd / ".agents" / "mcp_config.json",
            "vscode": base_cwd / ".vscode" / "mcp.json",
            "windsurf": base_cwd / ".windsurf" / "mcp_config.json",
        }
        return ClientConfigTarget(
            client=norm_client,
            path=project_paths[norm_client],
            root_key=root_key,
            http_url_key=http_url_key,
            include_stdio_type=include_stdio_type,
        )

    appdata = (
        Path(eff_env["APPDATA"])
        if eff_env.get("APPDATA")
        else home / "AppData" / "Roaming"
    )
    xdg_config = (
        Path(eff_env["XDG_CONFIG_HOME"])
        if eff_env.get("XDG_CONFIG_HOME")
        else home / ".config"
    )

    if norm_client == "claude-desktop":
        if plat == "win32":
            p = appdata / "Claude" / "claude_desktop_config.json"
        elif plat == "darwin":
            p = home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
        else:
            p = xdg_config / "Claude" / "claude_desktop_config.json"
    elif norm_client == "claude-code":
        p = home / ".claude.json"
    elif norm_client == "cursor":
        p = home / ".cursor" / "mcp.json"
    elif norm_client == "antigravity":
        p = home / ".gemini" / "config" / "mcp_config.json"
    elif norm_client == "vscode":
        if plat == "win32":
            p = appdata / "Code" / "User" / "mcp.json"
        elif plat == "darwin":
            p = home / "Library" / "Application Support" / "Code" / "User" / "mcp.json"
        else:
            p = xdg_config / "Code" / "User" / "mcp.json"
    else:  # windsurf
        p = home / ".codeium" / "windsurf" / "mcp_config.json"

    return ClientConfigTarget(
        client=norm_client,
        path=p,
        root_key=root_key,
        http_url_key=http_url_key,
        include_stdio_type=include_stdio_type,
    )


def _strip_hint_is_jsonc(raw: str) -> bool:
    return "//" in raw or "/*" in raw


def _load_strict_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        hint = (
            " (JSONC comments or trailing commas detected — remove them or pass a clean JSON file via --config-path)"
            if _strip_hint_is_jsonc(raw) or ",}" in raw or ",]" in raw
            else ""
        )
        raise ValueError(
            f"Refusing to overwrite invalid JSON in {path}: {exc}{hint}"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"Refusing to overwrite {path}: top-level JSON value must be an object."
        )
    return data


def _build_server_entry(
    target: ClientConfigTarget,
    *,
    runner: str = "auto",
    url: str | None = None,
    allowed_roots: list[str] | None = None,
    roots_mode: str | None = None,
) -> dict[str, Any]:
    norm_runner = runner.strip().lower()
    if norm_runner not in ("auto", "uvx", "venv", "http"):
        raise ValueError(
            f"Unsupported runner {runner!r}. Expected 'auto', 'uvx', 'venv', or 'http'."
        )

    if norm_runner == "http":
        if not url or not url.strip():
            raise ValueError("--url is required when --runner http.")
        entry: dict[str, Any] = {target.http_url_key: url.strip()}
        if target.client in ("vscode", "claude-code"):
            entry["type"] = "http"
        return entry

    if norm_runner == "auto":
        # Prefer current virtualenv's goldpan-mcp executable when running in a venv; otherwise uvx.
        exe_name = "goldpan-mcp.exe" if os.name == "nt" else "goldpan-mcp"
        venv_candidate = Path(sys.executable).parent / exe_name
        eff_runner = "venv" if venv_candidate.is_file() else "uvx"
    else:
        eff_runner = norm_runner

    if eff_runner == "venv":
        exe_name = "goldpan-mcp.exe" if os.name == "nt" else "goldpan-mcp"
        venv_candidate = Path(sys.executable).parent / exe_name
        entry = {
            "command": str(venv_candidate),
            "args": [],
        }
    else:
        entry = {
            "command": "uvx",
            "args": ["--from", f"{DIST_NAME}[kb]", "goldpan-mcp"],
        }

    if target.include_stdio_type:
        entry = {"type": "stdio", **entry}

    # Security invariant: NEVER write GOLDPAN_ROOTS_MODE="auto".
    # Omit env entirely when no --allowed-root and no explicit --roots-mode override.
    env_block: dict[str, str] = {}
    cleaned_roots = [r.strip() for r in (allowed_roots or []) if r and r.strip()]
    if cleaned_roots:
        env_block["GOLDPAN_ALLOWED_ROOTS"] = ";".join(cleaned_roots) if os.name == "nt" else ":".join(cleaned_roots)
        env_block["GOLDPAN_ROOTS_MODE"] = (
            roots_mode.strip().lower() if roots_mode and roots_mode.strip() else "enforce"
        )
    elif roots_mode and roots_mode.strip():
        norm_rm = roots_mode.strip().lower()
        if norm_rm == "auto":
            raise ValueError(
                "GOLDPAN_ROOTS_MODE='auto' is disallowed in generated client configs; "
                "pass 'enforce', 'advisory', or 'off', or omit --roots-mode."
            )
        if norm_rm not in ("off", "advisory", "enforce"):
            raise ValueError(
                f"Invalid --roots-mode {roots_mode!r}. Expected 'off', 'advisory', or 'enforce'."
            )
        env_block["GOLDPAN_ROOTS_MODE"] = norm_rm

    if env_block:
        entry["env"] = env_block
    return entry


def _atomic_write_json_with_backup(path: Path, data: dict[str, Any]) -> Path | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    backup_path: Path | None = None
    if path.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = path.with_name(f"{path.name}.bak.{ts}")
        backup_path.write_bytes(path.read_bytes())

    serialized = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return backup_path


def install_mcp_client(
    client: str,
    *,
    scope: str = "user",
    runner: str = "auto",
    url: str | None = None,
    allowed_roots: list[str] | None = None,
    roots_mode: str | None = None,
    name: str = MCP_SERVER_NAME,
    config_path: str | Path | None = None,
    dry_run: bool = False,
    cwd: Path | None = None,
    platform_name: str | None = None,
    home_dir: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Install or update a GoldPan MCP server entry in a client's JSON config."""
    target = resolve_client_config_target(
        client,
        scope=scope,
        config_path=config_path,
        cwd=cwd,
        platform_name=platform_name,
        home_dir=home_dir,
        env=env,
    )
    existing = _load_strict_json_object(target.path)
    servers_obj = existing.get(target.root_key)
    if servers_obj is None:
        servers_obj = {}
    elif not isinstance(servers_obj, dict):
        raise ValueError(
            f"Refusing to overwrite {target.path}: '{target.root_key}' must be an object."
        )

    entry = _build_server_entry(
        target,
        runner=runner,
        url=url,
        allowed_roots=allowed_roots,
        roots_mode=roots_mode,
    )
    updated = dict(existing)
    updated_servers = dict(servers_obj)
    updated_servers[name] = entry
    updated[target.root_key] = updated_servers

    backup_path: Path | None = None
    if not dry_run:
        backup_path = _atomic_write_json_with_backup(target.path, updated)

    return {
        "action": "install",
        "client": target.client,
        "scope": scope,
        "name": name,
        "config_path": str(target.path),
        "root_key": target.root_key,
        "dry_run": dry_run,
        "backup_path": str(backup_path) if backup_path else None,
        "entry": entry,
        "preview": updated if dry_run else None,
    }


def uninstall_mcp_client(
    client: str,
    *,
    scope: str = "user",
    name: str = MCP_SERVER_NAME,
    config_path: str | Path | None = None,
    dry_run: bool = False,
    cwd: Path | None = None,
    platform_name: str | None = None,
    home_dir: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Remove a GoldPan MCP server entry while preserving unrelated client config keys."""
    target = resolve_client_config_target(
        client,
        scope=scope,
        config_path=config_path,
        cwd=cwd,
        platform_name=platform_name,
        home_dir=home_dir,
        env=env,
    )
    existing = _load_strict_json_object(target.path)
    servers_obj = existing.get(target.root_key)
    removed = False
    updated = dict(existing)

    if isinstance(servers_obj, dict) and name in servers_obj:
        updated_servers = dict(servers_obj)
        del updated_servers[name]
        updated[target.root_key] = updated_servers
        removed = True

    backup_path: Path | None = None
    if removed and not dry_run:
        backup_path = _atomic_write_json_with_backup(target.path, updated)

    return {
        "action": "uninstall",
        "client": target.client,
        "scope": scope,
        "name": name,
        "config_path": str(target.path),
        "root_key": target.root_key,
        "removed": removed,
        "dry_run": dry_run,
        "backup_path": str(backup_path) if backup_path else None,
    }
