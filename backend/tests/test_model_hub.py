"""Layer 6 tests for Model Hub SSRF/integrity hardening, paths, CLI models, and honest doctor diagnostics."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import pytest
import requests
from goldpan.cli import app as cli_app
from goldpan.core.paths import is_legacy_model_cache_env, resolve_default_models_dir
from goldpan.kb import model_hub, onnx_embedder
from goldpan.kb.chroma_manager import ChromaManager
from goldpan.kb.onnx_embedder import (
    LegacyMiniLMEmbeddingFunction,
    MultilingualE5EmbeddingFunction,
    collect_doctor_diagnostics,
)
from goldpan.mcp.tools import handle_models_status
from typer.testing import CliRunner


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}
        self.closed = False

    def iter_content(self, chunk_size: int = 1024):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]

    def close(self) -> None:
        self.closed = True


def _public_addrinfo(*_args: Any, **_kwargs: Any):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("52.200.10.20", 443))]


def _private_addrinfo(*_args: Any, **_kwargs: Any):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]


class TestPathsAndLegacyEnv:
    def test_models_dir_override_and_legacy_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GOLDPAN_MODELS_DIR", raising=False)
        monkeypatch.delenv("GOLDPAN_MODEL_CACHE", raising=False)
        assert is_legacy_model_cache_env() is False

        explicit = tmp_path / "custom_models"
        assert resolve_default_models_dir(explicit) == explicit.resolve()

        env_dir = tmp_path / "env_models"
        monkeypatch.setenv("GOLDPAN_MODELS_DIR", str(env_dir))
        assert resolve_default_models_dir() == env_dir.resolve()
        assert is_legacy_model_cache_env() is False

        monkeypatch.delenv("GOLDPAN_MODELS_DIR", raising=False)
        legacy_dir = tmp_path / "legacy_cache"
        monkeypatch.setenv("GOLDPAN_MODEL_CACHE", str(legacy_dir))
        assert resolve_default_models_dir() == legacy_dir.resolve()
        assert is_legacy_model_cache_env() is True


class TestSSRFAndRedirectHardening:
    @pytest.mark.parametrize(
        ("host", "allowed"),
        [
            ("huggingface.co", True),
            ("cdn-lfs.huggingface.co", True),
            ("us.aws.cdn.hf.co", True),
            ("evil.com", False),
            ("huggingface.co.evil.com", False),
            ("not-hf.co", False),
            ("127.0.0.1", False),
            (None, False),
        ],
    )
    def test_allowlist_hosts(self, host: str | None, allowed: bool) -> None:
        assert model_hub.is_allowed_hf_host(host) is allowed

    def test_validate_url_fail_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises((ValueError, RuntimeError), match="HTTPS|https"):
            model_hub._validate_download_url_fail_closed(
                "http://huggingface.co/model.onnx"
            )
        with pytest.raises((ValueError, RuntimeError), match="allowlist"):
            model_hub._validate_download_url_fail_closed("https://evil.example/a.onnx")

        monkeypatch.setattr(socket, "getaddrinfo", _private_addrinfo)
        with pytest.raises(
            (ValueError, RuntimeError),
            match="non-public|private|non-global|loopback|disallowed",
        ):
            model_hub._validate_download_url_fail_closed(
                "https://huggingface.co/model.onnx"
            )

        def _dns_fail(*_args: Any, **_kwargs: Any):
            raise socket.gaierror("DNS failed")

        monkeypatch.setattr(socket, "getaddrinfo", _dns_fail)
        with pytest.raises((ValueError, RuntimeError)):
            model_hub._validate_download_url_fail_closed(
                "https://huggingface.co/model.onnx"
            )

    def test_http_session_security_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GOLDPAN_MODELS_TRUST_ENV", raising=False)
        sess = model_hub._build_http_session()
        assert sess.verify is True
        assert sess.trust_env is False
        assert sess.headers["Accept-Encoding"] == "identity"
        from goldpan import __version__

        assert sess.headers["User-Agent"] == f"GoldPan-ModelHub/{__version__}"

    def test_redirects_relative_and_max_hops(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
        seen_urls: list[str] = []

        class _FakeSess:
            def get(self, url: str, **_kwargs: Any) -> _FakeResponse:
                seen_urls.append(url)
                if len(seen_urls) == 1:
                    return _FakeResponse(302, headers={"Location": "/resolved/file.bin"})
                return _FakeResponse(200, body=b"ok")

        resp = model_hub._request_with_safe_redirects(
            _FakeSess(),  # type: ignore[arg-type]
            "https://huggingface.co/org/repo/resolve/main/file.bin",
        )
        assert resp.status_code == 200
        assert seen_urls[1] == "https://huggingface.co/resolved/file.bin"

        class _LoopSess:
            def get(self, url: str, **_kwargs: Any) -> _FakeResponse:
                return _FakeResponse(302, headers={"Location": "/loop"})

        with pytest.raises(RuntimeError, match="max redirects"):
            model_hub._request_with_safe_redirects(
                _LoopSess(),  # type: ignore[arg-type]
                "https://huggingface.co/start",
            )


class TestDownloadIntegrityAndOffline:
    def _artifact(self, payload: bytes) -> model_hub.ArtifactSpec:
        return model_hub.ArtifactSpec(
            filename="model.onnx",
            repo_id="intfloat/multilingual-e5-small",
            commit="a" * 40,
            repo_path="onnx/model.onnx",
            sha256=hashlib.sha256(payload).hexdigest(),
            expected_bytes=len(payload),
        )

    def test_resume_206_and_full_200_and_tamper(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
        payload = b"0123456789ABCDEF" * 4
        art = self._artifact(payload)
        dest = tmp_path / "m" / "int8" / "model.onnx"
        part = tmp_path / ".tmp" / f"{art.sha256[:16]}_{art.filename}.part"
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(payload[:16])

        # Case 1: 206 Partial Content resume
        class _Sess206:
            def get(self, _url: str, headers: dict[str, str] | None = None, **_kw: Any):
                assert headers and headers.get("Range") == "bytes=16-"
                return _FakeResponse(
                    206,
                    body=payload[16:],
                    headers={"Content-Range": f"bytes 16-{len(payload) - 1}/{len(payload)}"},
                )

        monkeypatch.setattr(
            model_hub,
            "_request_with_safe_redirects",
            lambda sess, url, headers=None, timeout=60.0: sess.get(
                url, headers=headers
            ),
        )
        res = model_hub._download_artifact(
            _Sess206(),  # type: ignore[arg-type]
            art,
            dest,
            tmp_path,
        )
        assert dest.read_bytes() == payload
        assert res["sha256"] == art.sha256

        # Case 2: 200 full restart ignores stale .part
        dest.unlink()
        part.write_bytes(b"corrupt")

        class _Sess200:
            def get(self, _url: str, **_kw: Any):
                return _FakeResponse(
                    200, body=payload, headers={"Content-Length": str(len(payload))}
                )

        model_hub._download_artifact(
            _Sess200(),  # type: ignore[arg-type]
            art,
            dest,
            tmp_path,
        )
        assert dest.read_bytes() == payload

        # Case 3: SHA-256 tamper fails closed and unlinks .part / keeps dest absent
        dest.unlink()

        class _SessBad:
            def get(self, _url: str, **_kw: Any):
                return _FakeResponse(
                    200,
                    body=b"X" * len(payload),
                    headers={"Content-Length": str(len(payload))},
                )

        with pytest.raises((ValueError, RuntimeError), match="SHA-256|mismatch|integrity"):
            model_hub._download_artifact(
                _SessBad(),  # type: ignore[arg-type]
                art,
                dest,
                tmp_path,
            )
        assert not dest.exists()

    def test_offline_mode_blocks_pull(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GOLDPAN_OFFLINE", "1")
        assert model_hub.is_offline_mode() is True
        with pytest.raises((RuntimeError, ValueError), match="[Oo]ffline"):
            model_hub.pull_model(
                model_hub.DEFAULT_EMBEDDER_MODEL_ID,
                variant="int8",
                models_dir=tmp_path,
            )

    def test_oversize_content_length_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        payload = b"hello world"
        art = self._artifact(payload)
        dest = tmp_path / "m" / "int8" / "model.onnx"
        monkeypatch.setattr(
            model_hub,
            "_request_with_safe_redirects",
            lambda *_a, **_kw: _FakeResponse(
                200,
                body=payload,
                headers={"Content-Length": str(len(payload) + 1024)},
            ),
        )
        with pytest.raises((ValueError, RuntimeError), match="size|bytes|mismatch|exceed"):
            model_hub._download_artifact(
                requests.Session(), art, dest, tmp_path
            )
        assert not dest.exists()


class TestModelsStatusVerifyCLIAndDoctor:
    def test_mcp_models_status_fast_zero_ort(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GOLDPAN_MODELS_DIR", str(tmp_path))
        t0 = time.perf_counter()
        res = handle_models_status({})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sc = res["structuredContent"]
        assert res.get("isError") is not True
        assert sc["session_loaded"] is False
        assert "models" in sc and len(sc["models"]) >= 2
        assert elapsed_ms < 500.0

    def test_embedder_force_deterministic_and_doctor_mismatch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        empty_models = tmp_path / "empty_models"
        monkeypatch.setenv("GOLDPAN_MODELS_DIR", str(empty_models))
        ef = MultilingualE5EmbeddingFunction(
            models_dir=empty_models,
            force_deterministic=True,
        )
        assert ef.embedding_backend == "deterministic_fallback"
        assert ef.backend_status_reason == "forced_deterministic_profile"
        assert ef.loaded_variant is None
        vecs = ef(["hello world"])
        assert len(vecs) == 1 and len(vecs[0]) == 384

        # Doctor single-source-of-truth + workspaces reporting
        kb_dir = tmp_path / "chroma"
        cm = ChromaManager(
            persist_dir=str(kb_dir),
            models_dir=empty_models,
            force_deterministic=True,
        )
        cm.add_document(
            text="Sample document indexed with deterministic fallback backend.",
            source_name="det_doc",
        )
        diag = collect_doctor_diagnostics(persist_dir=str(kb_dir))
        assert diag["embedding_backend"] == "deterministic_fallback"
        assert "workspaces" in diag
        assert "default" in diag["workspaces"]

    def test_cli_models_list_and_verify_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GOLDPAN_MODELS_DIR", str(tmp_path / "models"))
        runner = CliRunner()
        r_list = runner.invoke(cli_app, ["models", "list", "--json"])
        assert r_list.exit_code == 0, r_list.stdout
        data = json.loads(r_list.stdout)
        assert "models" in data

        r_ver = runner.invoke(cli_app, ["models", "verify"])
        assert r_ver.exit_code == 0

    def test_verify_detects_one_byte_tamper_and_remove(
        self, tmp_path: Path
    ) -> None:
        spec = model_hub.MODEL_CATALOG[model_hub.DEFAULT_EMBEDDER_MODEL_ID]
        variant = "int8"
        vspec = spec.variants[variant]
        vdir = tmp_path / spec.model_id / variant
        vdir.mkdir(parents=True, exist_ok=True)
        manifest_files: dict[str, Any] = {}
        for art in vspec.files_for_machine():
            p = vdir / art.filename
            p.write_bytes(b"A" * 16)
            manifest_files[art.filename] = {
                "expected_bytes": 16,
                "sha256": hashlib.sha256(b"A" * 16).hexdigest(),
            }
        model_hub._save_manifest_atomic(
            tmp_path,
            {
                "schema_version": model_hub.MANIFEST_SCHEMA_VERSION,
                "models": {
                    spec.model_id: {
                        variant: {
                            "status": "installed",
                            "files": manifest_files,
                        }
                    }
                },
            },
        )
        # Tamper 1 byte -> verify must report integrity failure
        first_art = vspec.files_for_machine()[0]
        target = vdir / first_art.filename
        raw = bytearray(target.read_bytes())
        raw[0] ^= 0xFF
        target.write_bytes(bytes(raw))
        ver = model_hub.verify_models(models_dir=tmp_path, full=True)
        assert ver["ok"] is False

        rem = model_hub.remove_model(
            spec.model_id, variant=variant, models_dir=tmp_path
        )
        assert rem["removed"]
        assert not vdir.exists()

    @pytest.mark.parametrize(
        "bad_variant",
        [
            "..",
            ".",
            f"../{model_hub.DEFAULT_RERANKER_MODEL_ID}",
            "../..",
            "",
            "unknown-variant",
        ],
    )
    def test_remove_model_rejects_traversal_and_unknown_variants(
        self, tmp_path: Path, bad_variant: str
    ) -> None:
        models_dir = tmp_path / "models"
        target_model = model_hub.DEFAULT_EMBEDDER_MODEL_ID
        other_model = model_hub.DEFAULT_RERANKER_MODEL_ID

        target_file = models_dir / target_model / "int8" / "keep.bin"
        other_file = models_dir / other_model / "int8" / "sentinel.bin"
        target_file.parent.mkdir(parents=True, exist_ok=True)
        other_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.write_bytes(b"keep-target")
        other_file.write_bytes(b"keep-other")

        model_hub._save_manifest_atomic(
            models_dir,
            {
                "schema_version": model_hub.MANIFEST_SCHEMA_VERSION,
                "models": {
                    target_model: {"int8": {"status": "installed", "files": {}}},
                    other_model: {"int8": {"status": "installed", "files": {}}},
                },
            },
        )
        manifest_path = models_dir / model_hub.MANIFEST_FILENAME
        manifest_before = manifest_path.read_bytes()

        with pytest.raises(ValueError, match="Unknown variant|Invalid variant"):
            model_hub.remove_model(
                target_model, variant=bad_variant, models_dir=models_dir
            )

        assert target_file.read_bytes() == b"keep-target"
        assert other_file.read_bytes() == b"keep-other"
        assert manifest_path.read_bytes() == manifest_before

        cli = CliRunner().invoke(
            cli_app,
            [
                "models",
                "remove",
                target_model,
                "--variant",
                bad_variant,
                "--yes",
                "--models-dir",
                str(models_dir),
            ],
        )
        assert cli.exit_code == 2
        assert target_file.read_bytes() == b"keep-target"
        assert other_file.read_bytes() == b"keep-other"
        assert manifest_path.read_bytes() == manifest_before

    def test_legacy_cache_rejects_tampered_same_size_file_when_verify_false(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dataclasses import replace

        model_id = model_hub.DEFAULT_EMBEDDER_MODEL_ID
        orig_spec = model_hub.MODEL_CATALOG[model_id]
        orig_var = orig_spec.variants["int8"]
        good_bytes = b"valid-onnx-bytes"
        bad_bytes = b"tampr-onnx-bytes"
        assert len(good_bytes) == len(bad_bytes)

        fake_art = replace(
            orig_var.files[0],
            filename="model_int8.onnx",
            sha256=hashlib.sha256(good_bytes).hexdigest(),
            expected_bytes=len(good_bytes),
        )
        fake_var = replace(orig_var, files=(fake_art,), arch_files=None)
        fake_spec = replace(orig_spec, variants={"int8": fake_var})
        monkeypatch.setitem(model_hub.MODEL_CATALOG, model_id, fake_spec)

        legacy_dir = tmp_path / "legacy_flat"
        legacy_dir.mkdir()
        (legacy_dir / "model_int8.onnx").write_bytes(bad_bytes)

        variant, files_map, reason = model_hub.resolve_verified_model_files(
            model_id,
            ("int8",),
            models_dir=tmp_path / "empty_managed",
            legacy_cache_dir=legacy_dir,
            verify_sha256=False,
        )
        assert variant is None
        assert files_map is None
        assert reason == "checksum_mismatch"

        (legacy_dir / "model_int8.onnx").write_bytes(good_bytes)
        variant, files_map, reason = model_hub.resolve_verified_model_files(
            model_id,
            ("int8",),
            models_dir=tmp_path / "empty_managed",
            legacy_cache_dir=legacy_dir,
            verify_sha256=False,
        )
        assert variant == "int8"
        assert files_map is not None
        assert reason == "ok"


class TestChromaEmbeddingFunctionContract:
    def test_chroma_manager_emits_zero_legacy_ef_deprecation_warnings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        empty_models = tmp_path / "empty_models"
        monkeypatch.setenv("GOLDPAN_MODELS_DIR", str(empty_models))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cm_e5 = ChromaManager(
                persist_dir=str(tmp_path / "chroma_e5"),
                models_dir=empty_models,
                force_deterministic=True,
            )
            cm_e5.add_document(
                text="E5 v3 native ChromaDB 1.x embedding function check.",
                source_name="e5_native",
            )
            cm_legacy = ChromaManager(
                persist_dir=str(tmp_path / "chroma_minilm"),
                embedding_model="all-MiniLM-L6-v2",
            )
            cm_legacy.add_document(
                text="Legacy MiniLM native ChromaDB 1.x embedding function check.",
                source_name="minilm_native",
            )

        legacy_warnings = [
            w
            for w in caught
            if issubclass(w.category, DeprecationWarning)
            and "legacy embedding function" in str(w.message).lower()
        ]
        assert legacy_warnings == []

    def test_chroma_configuration_roundtrip_and_l2_space(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import chromadb

        empty_models = tmp_path / "empty_models"
        kb_dir = tmp_path / "chroma_roundtrip"
        monkeypatch.setenv("GOLDPAN_MODELS_DIR", str(empty_models))

        cm = ChromaManager(
            persist_dir=str(kb_dir),
            models_dir=empty_models,
            force_deterministic=True,
        )
        cfg = cm.local_ef.get_config()
        assert cfg["force_deterministic"] is True
        assert "models_dir" not in cfg
        assert "cache_dir" not in cfg
        assert set(cfg.keys()) == {
            "model_name",
            "dimension",
            "active_provider",
            "precision",
            "batch_size",
            "embedding_backend",
            "loaded_variant",
            "force_deterministic",
        }

        def _forbid(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("Eager ORT/provider probing during build_from_config")

        with monkeypatch.context() as mp:
            mp.setattr(onnx_embedder, "select_onnx_providers", _forbid)
            mp.setattr(onnx_embedder, "resolve_default_models_dir", _forbid)
            mp.setattr(
                MultilingualE5EmbeddingFunction,
                "_try_load_cached_onnx_session",
                _forbid,
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fresh_client = chromadb.PersistentClient(path=str(kb_dir))
                col = fresh_client.get_collection(ChromaManager.COLLECTION_V3)
                direct_ef = MultilingualE5EmbeddingFunction.build_from_config(cfg)

            assert col.configuration["hnsw"]["space"] == "l2"
            rehydrated = col.configuration["embedding_function"]
            assert rehydrated.name() == "multilingual_e5_small_v3"
            assert rehydrated.get_config() == cfg
            assert direct_ef.get_config() == cfg
            assert [
                w
                for w in caught
                if issubclass(w.category, DeprecationWarning)
            ] == []

        # Lazy runtime init runs on first encode after deferred rehydration.
        vecs = direct_ef(["hello deferred"])
        assert len(vecs) == 1 and len(vecs[0]) == 384
        assert direct_ef._initialized is True

        # Strict config validation (E5 + LegacyMiniLM).
        with pytest.raises(ValueError):
            MultilingualE5EmbeddingFunction.validate_config("not-a-dict")  # type: ignore[arg-type]
        for bad_bool in ("false", "true", 0, 1, None):
            with pytest.raises(ValueError):
                MultilingualE5EmbeddingFunction.validate_config(
                    {"force_deterministic": bad_bool}
                )
            with pytest.raises(ValueError):
                MultilingualE5EmbeddingFunction.build_from_config(
                    {"force_deterministic": bad_bool}
                )
        for bad_dim in (True, False, "384", 384.0, None):
            with pytest.raises(ValueError):
                MultilingualE5EmbeddingFunction.validate_config({"dimension": bad_dim})
            with pytest.raises(ValueError):
                LegacyMiniLMEmbeddingFunction.validate_config({"dimension": bad_dim})

        with pytest.raises(ValueError):
            cm.local_ef.validate_config_update({"dimension": 384}, {"dimension": 768})
        cm.local_ef.validate_config_update({"dimension": 384}, {"dimension": 384})
        with pytest.raises(ValueError):
            cm.local_ef.validate_config_update("bad", {"dimension": 384})  # type: ignore[arg-type]

        legacy_ef = LegacyMiniLMEmbeddingFunction()
        assert legacy_ef.is_legacy() is False
        assert legacy_ef.default_space() == "l2"
        assert legacy_ef.supported_spaces() == ["l2", "cosine", "ip"]
        assert legacy_ef.get_config() == {"dimension": 384}
        assert LegacyMiniLMEmbeddingFunction.build_from_config({"dimension": 384}).get_config() == {
            "dimension": 384
        }
        with pytest.raises(ValueError):
            legacy_ef.validate_config_update({"dimension": 384}, {"dimension": 768})

    def test_reopen_legacy_v361_collection_without_conflict(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import chromadb

        empty_models = tmp_path / "empty_models"
        kb_dir = tmp_path / "chroma_v361"
        monkeypatch.setenv("GOLDPAN_MODELS_DIR", str(empty_models))

        backing_ef = MultilingualE5EmbeddingFunction(
            models_dir=empty_models, force_deterministic=True
        )

        class _LegacyV361EF:
            def name(self) -> str:
                return "multilingual_e5_small_v3"

            def __call__(self, input: list[str]) -> list[list[float]]:
                return backing_ef(input)

            def embed_query(self, input: Any) -> Any:
                return backing_ef.embed_query(input)

        client = chromadb.PersistentClient(path=str(kb_dir))
        with pytest.warns(DeprecationWarning, match="legacy embedding function"):
            legacy_col = client.get_or_create_collection(
                name=ChromaManager.COLLECTION_V3,
                embedding_function=_LegacyV361EF(),
            )
        legacy_col.add(
            ids=["legacy-doc-1"],
            documents=["GoldPan v3.6.1 legacy persisted collection record."],
            metadatas=[{"document_id": "legacy-doc-1", "source": "v361_test"}],
        )

        with warnings.catch_warnings(record=True) as reopen_warnings:
            warnings.simplefilter("always")
            cm = ChromaManager(
                persist_dir=str(kb_dir),
                models_dir=empty_models,
                force_deterministic=True,
            )
        assert [
            w for w in reopen_warnings if issubclass(w.category, DeprecationWarning)
        ] == []
        with pytest.warns(DeprecationWarning, match="legacy embedding function"):
            reopened_cfg = cm.local_collection.configuration
        assert reopened_cfg["embedding_function"] is None
        res = cm.local_collection.query(
            query_texts=["GoldPan v3.6.1 legacy persisted"],
            n_results=1,
        )
        assert res["ids"][0] == ["legacy-doc-1"]

    def test_onnx_embedder_import_stays_bare_wheel_clean(self) -> None:
        backend_dir = str(Path(__file__).resolve().parents[2] / "backend")
        env = dict(os.environ)
        env["PYTHONPATH"] = backend_dir
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, goldpan.kb.onnx_embedder; assert 'chromadb' not in sys.modules",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
