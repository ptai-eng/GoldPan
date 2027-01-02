"""Tests for MCP client installer, unified paths, multi-file scan, and ORT conflict check."""

from __future__ import annotations

import importlib.metadata
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from goldpan.cli import app
from goldpan.core.paths import (
    APP_DIR_NAME,
    DIST_NAME,
    MCP_SERVER_NAME,
    require_extra,
    resolve_default_chroma_dir,
    resolve_default_kb_dir,
    resolve_default_models_dir,
)
from goldpan.kb.onnx_embedder import _detect_onnxruntime_package_conflicts
from goldpan.mcp.installer import (
    SUPPORTED_CLIENTS,
    install_mcp_client,
    resolve_client_config_target,
    uninstall_mcp_client,
)
from typer.testing import CliRunner


def test_installer_client_paths_across_platforms(tmp_path: Path) -> None:
    home = tmp_path / "home"
    env = {"APPDATA": str(tmp_path / "appdata"), "XDG_CONFIG_HOME": str(tmp_path / "xdg")}

    for plat in ("win32", "darwin", "linux"):
        for client in SUPPORTED_CLIENTS:
            tgt = resolve_client_config_target(
                client, scope="user", platform_name=plat, home_dir=home, env=env
            )
            if client == "vscode":
                assert tgt.root_key == "servers"
            else:
                assert tgt.root_key == "mcpServers"
            if client == "windsurf":
                assert tgt.http_url_key == "serverUrl"
            if client == "antigravity":
                assert tgt.path == home / ".gemini" / "config" / "mcp_config.json"

    proj_ag = resolve_client_config_target("antigravity", scope="project", cwd=tmp_path)
    assert proj_ag.path == tmp_path / ".agents" / "mcp_config.json"


def test_installer_merge_backup_dry_run_uninstall_and_no_auto_roots(
    tmp_path: Path,
) -> None:
    cfg = tmp_path / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"other": {"command": "echo"}}}), encoding="utf-8")

    # dry-run leaves file untouched
    preview = install_mcp_client(
        "cursor", runner="uvx", config_path=cfg, dry_run=True
    )
    assert preview["dry_run"] is True
    assert preview["entry"]["args"] == ["--from", f"{DIST_NAME}[kb]", "goldpan-mcp"]
    assert "env" not in preview["entry"]  # never writes GOLDPAN_ROOTS_MODE="auto"
    assert "goldpan" not in json.loads(cfg.read_text(encoding="utf-8"))["mcpServers"]

    # Explicit --roots-mode auto must fail closed
    with pytest.raises(ValueError, match="auto"):
        install_mcp_client(
            "cursor", runner="uvx", roots_mode="auto", config_path=cfg
        )

    # Real install preserves unrelated key and creates backup
    res = install_mcp_client(
        "cursor",
        runner="uvx",
        allowed_roots=[str(tmp_path)],
        config_path=cfg,
    )
    assert res["backup_path"] is not None and Path(res["backup_path"]).is_file()
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert "other" in data["mcpServers"]
    gp = data["mcpServers"][MCP_SERVER_NAME]
    assert gp["env"]["GOLDPAN_ROOTS_MODE"] == "enforce"

    # Windsurf HTTP uses serverUrl
    ws_cfg = tmp_path / "windsurf.json"
    ws_res = install_mcp_client(
        "windsurf", runner="http", url="http://127.0.0.1:8765/mcp", config_path=ws_cfg
    )
    assert ws_res["entry"]["serverUrl"] == "http://127.0.0.1:8765/mcp"

    # Uninstall removes only goldpan
    un = uninstall_mcp_client("cursor", config_path=cfg)
    assert un["removed"] is True
    after = json.loads(cfg.read_text(encoding="utf-8"))
    assert "other" in after["mcpServers"]
    assert MCP_SERVER_NAME not in after["mcpServers"]


def test_installer_jsonc_fail_closed(tmp_path: Path) -> None:
    cfg = tmp_path / "jsonc.json"
    cfg.write_text('{\n  // comment\n  "mcpServers": {}\n}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="JSONC"):
        install_mcp_client("cursor", runner="uvx", config_path=cfg)


def test_unified_paths_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOLDPAN_CHROMA_DIR", raising=False)
    monkeypatch.delenv("GOLDPAN_KB_DIR", raising=False)
    monkeypatch.setenv("GOLDPAN_DATA_DIR", str(tmp_path / "data"))
    assert resolve_default_chroma_dir() == tmp_path / "data" / "chroma_data"
    assert resolve_default_kb_dir() == tmp_path / "data" / "KB"
    assert resolve_default_chroma_dir(tmp_path / "explicit") == tmp_path / "explicit"

    monkeypatch.setenv("GOLDPAN_CHROMA_DIR", str(tmp_path / "override_c"))
    assert resolve_default_chroma_dir() == tmp_path / "override_c"

    # OS user data dir MUST remain "goldpan" (not "goldpan-ai") to preserve pulled models & KB data
    monkeypatch.delenv("GOLDPAN_MODELS_DIR", raising=False)
    monkeypatch.delenv("GOLDPAN_MODEL_CACHE", raising=False)
    monkeypatch.delenv("GOLDPAN_DATA_DIR", raising=False)
    models_path = resolve_default_models_dir()
    assert APP_DIR_NAME == "goldpan"
    assert MCP_SERVER_NAME == "goldpan"
    assert DIST_NAME == "goldpan-ai"
    assert models_path.name == "models"
    assert models_path.parent.name == APP_DIR_NAME

    with pytest.raises(RuntimeError) as exc_info:
        require_extra("chromadb", "kb", "KB search")
    msg = str(exc_info.value)
    assert 'pip install "goldpan-ai[kb]"' in msg
    assert 'uvx --from "goldpan-ai[kb]" goldpan' in msg


def test_cli_multi_file_scan_and_ort_conflict_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f1 = tmp_path / "one.py"
    f2 = tmp_path / "two.py"
    f1.write_text("print('clean')\n", encoding="utf-8")
    f2.write_text("val = 123\n", encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(app, ["scan", str(f1), str(f2), "--format", "json"])
    assert res.exit_code == 0, res.output
    report = json.loads(res.output)
    assert report["files_scanned"] == 2

    # Mock conflicting onnxruntime + onnxruntime-directml packages
    fake_dists = [
        SimpleNamespace(metadata={"Name": "onnxruntime"}),
        SimpleNamespace(metadata={"Name": "onnxruntime-directml"}),
    ]
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: fake_dists)
    pkgs, conflict, warning = _detect_onnxruntime_package_conflicts()
    assert pkgs == ["onnxruntime", "onnxruntime-directml"]
    assert conflict is True
    assert warning is not None
    assert "pip uninstall -y onnxruntime" in warning
    assert f'"{DIST_NAME}[directml]"' in warning


def test_cli_mcp_subcommand_install_uninstall_and_flag_conflict(tmp_path: Path) -> None:
    runner = CliRunner()
    cfg = tmp_path / "mcp.json"

    res_help_inst = runner.invoke(app, ["mcp", "install", "--help"])
    assert res_help_inst.exit_code == 0, res_help_inst.output
    clean_help_inst = re.sub(r"\x1b\[[0-9;]*m", "", res_help_inst.output)
    assert "--runner" in clean_help_inst

    res_help_uninst = runner.invoke(app, ["mcp", "uninstall", "--help"])
    assert res_help_uninst.exit_code == 0, res_help_uninst.output

    res_inst = runner.invoke(
        app,
        ["mcp", "install", "cursor", "--runner", "uvx", "--config-path", str(cfg), "--dry-run", "--json"],
    )
    assert res_inst.exit_code == 0, res_inst.output
    payload = json.loads(res_inst.output)
    assert payload["dry_run"] is True
    assert payload["client"] == "cursor"

    res_conflict = runner.invoke(
        app,
        ["mcp", "--transport", "http", "install", "cursor", "--config-path", str(cfg)],
    )
    assert res_conflict.exit_code == 2
    assert "Do not combine transport options" in res_conflict.output
