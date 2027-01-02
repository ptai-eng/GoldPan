"""Managed Local ONNX Model Hub with pinned commits, SHA-256 verification, and fail-closed SSRF guards.

Pure stdlib + ``requests`` (core dependency). Zero eager imports of ``onnxruntime``,
``tokenizers``, or ``chromadb`` so bare-wheel ``uvx`` installs work cleanly.
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import logging
import os
import platform
import shutil
import socket
import tempfile
import threading
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from .. import __version__
from ..core.paths import is_legacy_model_cache_env, resolve_default_models_dir

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 1
TMP_DIRNAME = ".tmp"
MAX_REDIRECTS = 5
STREAM_CHUNK_BYTES = 64 * 1024
DEFAULT_TIMEOUT_SEC = 30.0
DEFAULT_EMBEDDER_MODEL_ID = "multilingual-e5-small"
DEFAULT_RERANKER_MODEL_ID = "mmarco-minilm-v2"

EXCLUDED_MODELS: dict[str, str] = {
    "jinaai/jina-reranker-v2-base-multilingual": (
        "Excluded due to CC-BY-NC-4.0 (Non-Commercial) license incompatibility with MIT."
    )
}

_ALLOWED_EXACT_HOSTS = frozenset({"huggingface.co", "hf.co"})
_ALLOWED_HOST_SUFFIXES = (".huggingface.co", ".hf.co", ".xethub.hf.co")

_manifest_lock = threading.Lock()


@dataclass(frozen=True)
class ArtifactSpec:
    """Immutable remote artifact pinned to a Hugging Face commit SHA."""

    filename: str
    repo_id: str
    commit: str
    repo_path: str
    sha256: str
    expected_bytes: int

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}/resolve/{self.commit}/{self.repo_path}"


@dataclass(frozen=True)
class VariantSpec:
    """Artifact bundle for one precision/quantization variant (supports multi-file & arch overrides)."""

    variant: str
    files: tuple[ArtifactSpec, ...]
    arch_files: dict[str, tuple[ArtifactSpec, ...]] | None = None
    notes: str = ""

    def files_for_machine(self, machine: str | None = None) -> tuple[ArtifactSpec, ...]:
        if not self.arch_files:
            return self.files
        arch = (machine if machine is not None else platform.machine()).strip().lower()
        if arch in ("arm64", "aarch64") and "arm64" in self.arch_files:
            return self.arch_files["arm64"]
        return self.files


@dataclass(frozen=True)
class ModelSpec:
    """Catalog metadata for a supported ONNX model."""

    model_id: str
    role: str  # "embedder" | "reranker"
    display_name: str
    license: str
    max_length: int
    pad_id: int
    variants: dict[str, VariantSpec]
    dimension: int | None = None
    score_activation: str | None = None
    description: str = ""


# Verified via Hugging Face root + /onnx tree API and live HTTP redirect trace (VERIFY_AT_IMPL).
_E5_INTFLOAT_COMMIT = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
_E5_XENOVA_COMMIT = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
_MMARCO_COMMIT = "1427fd652930e4ba29e8149678df786c240d8825"
_BGE_M3_COMMIT = "6f5ff65298512715a1e669753bc754d2bc8f367b"

_E5_TOK_SHA256 = "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
_E5_TOK_BYTES = 17082730

_MMARCO_TOK_SHA256 = "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626"
_MMARCO_TOK_BYTES = 17082660

_BGE_M3_TOK_SHA256 = "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3"
_BGE_M3_TOK_BYTES = 17082900

MODEL_CATALOG: dict[str, ModelSpec] = {
    "multilingual-e5-small": ModelSpec(
        model_id="multilingual-e5-small",
        role="embedder",
        display_name="Multilingual E5 Small (384-d)",
        license="MIT",
        dimension=384,
        max_length=512,
        pad_id=1,
        description="Hybrid catalog: intfloat fp32 + tokenizer, Xenova portable int8/fp16.",
        variants={
            "fp32": VariantSpec(
                variant="fp32",
                notes="First-party intfloat FP32 (recommended for AMD DirectML & universal fallback).",
                files=(
                    ArtifactSpec(
                        filename="model.onnx",
                        repo_id="intfloat/multilingual-e5-small",
                        commit=_E5_INTFLOAT_COMMIT,
                        repo_path="onnx/model.onnx",
                        sha256="ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
                        expected_bytes=470268510,
                    ),
                    ArtifactSpec(
                        filename="tokenizer.json",
                        repo_id="intfloat/multilingual-e5-small",
                        commit=_E5_INTFLOAT_COMMIT,
                        repo_path="onnx/tokenizer.json",
                        sha256=_E5_TOK_SHA256,
                        expected_bytes=_E5_TOK_BYTES,
                    ),
                ),
            ),
            "int8": VariantSpec(
                variant="int8",
                notes="Portable Xenova INT8 (per_channel=true, reduce_range=true; CPU AVX2/ARM64/AVX512).",
                files=(
                    ArtifactSpec(
                        filename="model_int8.onnx",
                        repo_id="Xenova/multilingual-e5-small",
                        commit=_E5_XENOVA_COMMIT,
                        repo_path="onnx/model_int8.onnx",
                        sha256="4d24e2bc01a447951524466ef533e52944bf48509e6552810bcee1a2711cb02c",
                        expected_bytes=118054593,
                    ),
                    ArtifactSpec(
                        filename="tokenizer.json",
                        repo_id="Xenova/multilingual-e5-small",
                        commit=_E5_XENOVA_COMMIT,
                        repo_path="tokenizer.json",
                        sha256=_E5_TOK_SHA256,
                        expected_bytes=_E5_TOK_BYTES,
                    ),
                ),
            ),
            "fp16": VariantSpec(
                variant="fp16",
                notes="Xenova FP16 (recommended for CoreML/OpenVINO/CUDA).",
                files=(
                    ArtifactSpec(
                        filename="model_fp16.onnx",
                        repo_id="Xenova/multilingual-e5-small",
                        commit=_E5_XENOVA_COMMIT,
                        repo_path="onnx/model_fp16.onnx",
                        sha256="0e0fe349c99ea21c6f3aa273af21f7fb753c1e1174ef1647032029c2be3251c3",
                        expected_bytes=235336732,
                    ),
                    ArtifactSpec(
                        filename="tokenizer.json",
                        repo_id="Xenova/multilingual-e5-small",
                        commit=_E5_XENOVA_COMMIT,
                        repo_path="tokenizer.json",
                        sha256=_E5_TOK_SHA256,
                        expected_bytes=_E5_TOK_BYTES,
                    ),
                ),
            ),
        },
    ),
    "mmarco-minilm-v2": ModelSpec(
        model_id="mmarco-minilm-v2",
        role="reranker",
        display_name="mMARCO mMiniLMv2 L12-H384 Cross-Encoder",
        license="Apache-2.0",
        max_length=512,
        pad_id=1,
        score_activation="sigmoid",
        description="Default lightweight multilingual cross-encoder reranker (~118.6 MB INT8).",
        variants={
            "int8": VariantSpec(
                variant="int8",
                notes="Arch-aware INT8: quint8_avx2 on x86_64, qint8_arm64 on ARM64.",
                files=(
                    ArtifactSpec(
                        filename="model_quint8_avx2.onnx",
                        repo_id="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                        commit=_MMARCO_COMMIT,
                        repo_path="onnx/model_quint8_avx2.onnx",
                        sha256="6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
                        expected_bytes=118620016,
                    ),
                    ArtifactSpec(
                        filename="tokenizer.json",
                        repo_id="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                        commit=_MMARCO_COMMIT,
                        repo_path="tokenizer.json",
                        sha256=_MMARCO_TOK_SHA256,
                        expected_bytes=_MMARCO_TOK_BYTES,
                    ),
                ),
                arch_files={
                    "arm64": (
                        ArtifactSpec(
                            filename="model_qint8_arm64.onnx",
                            repo_id="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                            commit=_MMARCO_COMMIT,
                            repo_path="onnx/model_qint8_arm64.onnx",
                            sha256="1825907d6c1a9001ff78124780bbde20a614a8c3df3b63409cf3c72c6fe5c8b4",
                            expected_bytes=118620017,
                        ),
                        ArtifactSpec(
                            filename="tokenizer.json",
                            repo_id="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                            commit=_MMARCO_COMMIT,
                            repo_path="tokenizer.json",
                            sha256=_MMARCO_TOK_SHA256,
                            expected_bytes=_MMARCO_TOK_BYTES,
                        ),
                    ),
                },
            ),
            "fp16": VariantSpec(
                variant="fp16",
                notes="Optimized O4 FP16 (CUDA; verify op support on CoreML/OpenVINO, else fp32).",
                files=(
                    ArtifactSpec(
                        filename="model_O4.onnx",
                        repo_id="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                        commit=_MMARCO_COMMIT,
                        repo_path="onnx/model_O4.onnx",
                        sha256="613b96ad598e707de925349280296d3fe0f792a03bb17ff4661b11781380a0c3",
                        expected_bytes=235460006,
                    ),
                    ArtifactSpec(
                        filename="tokenizer.json",
                        repo_id="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                        commit=_MMARCO_COMMIT,
                        repo_path="tokenizer.json",
                        sha256=_MMARCO_TOK_SHA256,
                        expected_bytes=_MMARCO_TOK_BYTES,
                    ),
                ),
            ),
            "fp32": VariantSpec(
                variant="fp32",
                notes="Full FP32 (recommended for AMD DirectML & universal fallback).",
                files=(
                    ArtifactSpec(
                        filename="model.onnx",
                        repo_id="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                        commit=_MMARCO_COMMIT,
                        repo_path="onnx/model.onnx",
                        sha256="3e9a03ed1e966f7c5288dd4230e3d6a9bf5e3a170a06f1f4241c5bca12c6487c",
                        expected_bytes=470883696,
                    ),
                    ArtifactSpec(
                        filename="tokenizer.json",
                        repo_id="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                        commit=_MMARCO_COMMIT,
                        repo_path="tokenizer.json",
                        sha256=_MMARCO_TOK_SHA256,
                        expected_bytes=_MMARCO_TOK_BYTES,
                    ),
                ),
            ),
        },
    ),
    "bge-reranker-v2-m3": ModelSpec(
        model_id="bge-reranker-v2-m3",
        role="reranker",
        display_name="BGE Reranker v2 M3 (Optional Heavy)",
        license="Apache-2.0",
        max_length=512,
        pad_id=1,
        score_activation="sigmoid",
        description="Optional high-accuracy multilingual reranker (570.7 MB INT8, 2.27 GB FP32).",
        variants={
            "int8": VariantSpec(
                variant="int8",
                notes="Single-file INT8 (~570.7 MB).",
                files=(
                    ArtifactSpec(
                        filename="model_int8.onnx",
                        repo_id="onnx-community/bge-reranker-v2-m3-ONNX",
                        commit=_BGE_M3_COMMIT,
                        repo_path="onnx/model_int8.onnx",
                        sha256="912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d",
                        expected_bytes=570727094,
                    ),
                    ArtifactSpec(
                        filename="tokenizer.json",
                        repo_id="onnx-community/bge-reranker-v2-m3-ONNX",
                        commit=_BGE_M3_COMMIT,
                        repo_path="tokenizer.json",
                        sha256=_BGE_M3_TOK_SHA256,
                        expected_bytes=_BGE_M3_TOK_BYTES,
                    ),
                ),
            ),
            "fp16": VariantSpec(
                variant="fp16",
                notes="Single-file FP16 (~1.14 GB).",
                files=(
                    ArtifactSpec(
                        filename="model_fp16.onnx",
                        repo_id="onnx-community/bge-reranker-v2-m3-ONNX",
                        commit=_BGE_M3_COMMIT,
                        repo_path="onnx/model_fp16.onnx",
                        sha256="9b26f9185d2d26051f724c9fc3565e5d9614a9dd459b784c806c246232a70fe3",
                        expected_bytes=1136209678,
                    ),
                    ArtifactSpec(
                        filename="tokenizer.json",
                        repo_id="onnx-community/bge-reranker-v2-m3-ONNX",
                        commit=_BGE_M3_COMMIT,
                        repo_path="tokenizer.json",
                        sha256=_BGE_M3_TOK_SHA256,
                        expected_bytes=_BGE_M3_TOK_BYTES,
                    ),
                ),
            ),
            "fp32": VariantSpec(
                variant="fp32",
                notes="2-file FP32 with external weights (~2.27 GB total).",
                files=(
                    ArtifactSpec(
                        filename="model.onnx",
                        repo_id="onnx-community/bge-reranker-v2-m3-ONNX",
                        commit=_BGE_M3_COMMIT,
                        repo_path="onnx/model.onnx",
                        sha256="faae32b124a9d54afb7e89b5e9896e03c18a9552d56d1d6b273a709a83012486",
                        expected_bytes=656891,
                    ),
                    ArtifactSpec(
                        filename="model.onnx_data",
                        repo_id="onnx-community/bge-reranker-v2-m3-ONNX",
                        commit=_BGE_M3_COMMIT,
                        repo_path="onnx/model.onnx_data",
                        sha256="f009aa6c6cf21986fd7e0021fa66b20ccce27abc6900a57c7109c8496811bcbe",
                        expected_bytes=2271088656,
                    ),
                    ArtifactSpec(
                        filename="tokenizer.json",
                        repo_id="onnx-community/bge-reranker-v2-m3-ONNX",
                        commit=_BGE_M3_COMMIT,
                        repo_path="tokenizer.json",
                        sha256=_BGE_M3_TOK_SHA256,
                        expected_bytes=_BGE_M3_TOK_BYTES,
                    ),
                ),
            ),
        },
    ),
}


def _is_path_within_dir(target: Path, base_dir: Path) -> bool:
    try:
        real_target = os.path.realpath(str(target))
        real_base = os.path.realpath(str(base_dir))
        return os.path.commonpath([real_base, real_target]) == real_base
    except ValueError:
        return False


def is_offline_mode(offline: bool = False) -> bool:
    """Return True if offline mode is explicitly requested or ``GOLDPAN_OFFLINE=1``."""
    return bool(offline) or os.environ.get("GOLDPAN_OFFLINE", "").strip() in (
        "1",
        "true",
        "yes",
    )


def is_allowed_hf_host(hostname: str | None) -> bool:
    """Strict Hugging Face HTTPS host allowlist (supports HF CDN & XetHub)."""
    if not hostname:
        return False
    host = hostname.strip().lower().rstrip(".")
    if not host or any(c.isspace() for c in host):
        return False
    if host in _ALLOWED_EXACT_HOSTS:
        return True
    return any(host.endswith(suffix) and len(host) > len(suffix) for suffix in _ALLOWED_HOST_SUFFIXES)


def _validate_download_url_fail_closed(url: str) -> str:
    """Validate HTTPS scheme, HF host allowlist, and public-only DNS resolution (fail-closed)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise RuntimeError(f"Blocked non-HTTPS model download URL: {url!r}")
    host = parsed.hostname
    if not host or not is_allowed_hf_host(host):
        raise RuntimeError(f"Blocked model download host outside HF allowlist: {host!r}")
    port = parsed.port or 443
    if parsed.port is not None and parsed.port != 443:
        raise RuntimeError(f"Blocked non-443 model download port: {parsed.port}")

    # Fail closed on DNS errors or private/loopback/link-local/reserved/multicast IPs.
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise RuntimeError(f"DNS resolution failed (fail-closed) for {host!r}: {exc}") from exc
    if not infos:
        raise RuntimeError(f"DNS resolution returned no addresses for {host!r}")

    for info in infos:
        ip_str = info[4][0]
        try:
            addr = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise RuntimeError(f"Invalid resolved IP {ip_str!r} for {host!r}") from exc
        if (
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_reserved
            or addr.is_multicast
            or addr.is_unspecified
        ):
            raise RuntimeError(
                f"Blocked model download IP {ip_str!r} for {host!r} (non-public address)."
            )
    return url


def _build_http_session() -> requests.Session:
    """Create a hardened requests.Session with verify=True, Accept-Encoding: identity, trust_env=False default."""
    session = requests.Session()
    session.verify = True
    trust_env = os.environ.get("GOLDPAN_MODELS_TRUST_ENV", "").strip() == "1"
    session.trust_env = trust_env
    if trust_env:
        logger.warning(
            "GOLDPAN_MODELS_TRUST_ENV=1 enabled: env proxy settings are trusted and may bypass local IP checks."
        )
    session.headers.update(
        {
            "Accept-Encoding": "identity",
            "User-Agent": f"GoldPan-ModelHub/{__version__}",
        }
    )
    return session


def _request_with_safe_redirects(
    session: requests.Session,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> requests.Response:
    """Follow at most MAX_REDIRECTS hops manually using urljoin + fail-closed SSRF check per hop."""
    current = url
    req_headers = dict(headers or {})
    req_headers["Accept-Encoding"] = "identity"

    for hop in range(MAX_REDIRECTS + 1):
        _validate_download_url_fail_closed(current)
        resp = session.get(
            current,
            headers=req_headers,
            stream=True,
            allow_redirects=False,
            timeout=timeout,
        )
        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location")
            resp.close()
            if not location:
                raise RuntimeError(f"Redirect response ({resp.status_code}) missing Location header.")
            if hop >= MAX_REDIRECTS:
                raise RuntimeError(f"Exceeded max redirects ({MAX_REDIRECTS}) downloading {url!r}.")
            current = urllib.parse.urljoin(current, location)
            continue
        return resp
    raise RuntimeError(f"Exceeded max redirects ({MAX_REDIRECTS}) downloading {url!r}.")


def compute_sha256(path: Path) -> str:
    """Compute streaming SHA-256 hex digest (lowercase) for a file on disk."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_path(models_dir: Path) -> Path:
    return models_dir / MANIFEST_FILENAME


def _load_manifest(models_dir: Path) -> dict[str, Any]:
    path = _manifest_path(models_dir)
    if not path.is_file():
        return {"schema_version": MANIFEST_SCHEMA_VERSION, "models": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"schema_version": MANIFEST_SCHEMA_VERSION, "models": {}}
    if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
        return {"schema_version": MANIFEST_SCHEMA_VERSION, "models": {}}
    return data


def _save_manifest_atomic(models_dir: Path, data: dict[str, Any]) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    target = _manifest_path(models_dir)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(models_dir), prefix=".manifest.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def recommended_variants_for_provider(
    model_id: str, active_provider: str
) -> tuple[str, ...]:
    """Return ordered variant preference for a given ONNX Runtime Execution Provider."""
    spec = MODEL_CATALOG.get(model_id)
    if spec is None:
        raise ValueError(f"Unknown model_id {model_id!r}.")
    ep = (active_provider or "CPUExecutionProvider").strip()
    if ep == "DmlExecutionProvider":
        # AMD RX 6600 DirectML: prefer FP32 for numerical & operator stability.
        order = ("fp32",)
    elif ep in ("CoreMLExecutionProvider", "CUDAExecutionProvider"):
        order = ("fp16", "fp32")
    elif ep == "OpenVINOExecutionProvider":
        order = ("fp16", "int8", "fp32")
    else:
        order = ("int8", "fp32")
    return tuple(v for v in order if v in spec.variants)


def recommended_variant_for_provider(model_id: str, active_provider: str) -> str:
    """Return single top recommended variant for ``active_provider``."""
    return recommended_variants_for_provider(model_id, active_provider)[0]


def _artifact_dest(models_dir: Path, model_id: str, variant: str, filename: str) -> Path:
    dest = models_dir / model_id / variant / filename
    if not _is_path_within_dir(dest, models_dir):
        raise ValueError(f"Path traversal detected for model artifact: {dest}")
    return dest


def _download_artifact(
    session: requests.Session,
    artifact: ArtifactSpec,
    dest: Path,
    models_dir: Path,
    *,
    force: bool = False,
    resume: bool = True,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Download one artifact to .tmp/*.part, verify exact bytes & SHA-256, then atomic os.replace."""
    if not force and dest.is_file() and dest.stat().st_size == artifact.expected_bytes:
        actual_sha = compute_sha256(dest)
        if actual_sha == artifact.sha256:
            if progress_cb is not None:
                progress_cb(artifact.filename, artifact.expected_bytes, artifact.expected_bytes)
            return {
                "filename": artifact.filename,
                "sha256": actual_sha,
                "size": artifact.expected_bytes,
                "mtime_ns": dest.stat().st_mtime_ns,
                "skipped_existing": True,
            }

    tmp_dir = models_dir / TMP_DIRNAME
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_path = tmp_dir / f"{artifact.sha256[:16]}_{artifact.filename}.part"
    if not _is_path_within_dir(part_path, models_dir):
        raise ValueError(f"Invalid temporary part path: {part_path}")

    if force and part_path.exists():
        part_path.unlink()

    offset = 0
    if resume and part_path.is_file():
        offset = part_path.stat().st_size
        if offset >= artifact.expected_bytes:
            # Corrupt/oversized leftover .part — discard cleanly.
            part_path.unlink()
            offset = 0

    headers: dict[str, str] = {}
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"

    resp: requests.Response | None = None
    try:
        resp = _request_with_safe_redirects(session, artifact.url, headers=headers)
        content_enc = (resp.headers.get("Content-Encoding") or "").strip().lower()
        if content_enc and content_enc != "identity":
            raise RuntimeError(
                f"Unexpected Content-Encoding {content_enc!r} for {artifact.filename} "
                "(expected identity framing)."
            )

        if offset > 0 and resp.status_code == 206:
            content_range = (resp.headers.get("Content-Range") or "").strip()
            expected_prefix = f"bytes {offset}-{artifact.expected_bytes - 1}/{artifact.expected_bytes}"
            if not content_range.startswith(expected_prefix):
                raise RuntimeError(
                    f"Range response mismatch for {artifact.filename}: "
                    f"got {content_range!r}, expected {expected_prefix!r}."
                )
            open_mode = "ab"
            expected_stream_len = artifact.expected_bytes - offset
        elif resp.status_code == 200:
            if offset > 0:
                offset = 0
                with contextlib.suppress(OSError):
                    part_path.unlink()
            open_mode = "wb"
            expected_stream_len = artifact.expected_bytes
        else:
            raise RuntimeError(
                f"HTTP {resp.status_code} downloading {artifact.url!r}"
            )

        raw_cl = resp.headers.get("Content-Length")
        if raw_cl is not None:
            try:
                cl = int(raw_cl)
            except ValueError as exc:
                raise RuntimeError(f"Invalid Content-Length header {raw_cl!r}.") from exc
            if cl != expected_stream_len:
                raise RuntimeError(
                    f"Content-Length mismatch for {artifact.filename}: "
                    f"got {cl}, expected {expected_stream_len}."
                )

        written = offset
        with open(part_path, open_mode) as fh:
            for chunk in resp.iter_content(chunk_size=STREAM_CHUNK_BYTES):
                if not chunk:
                    continue
                written += len(chunk)
                if written > artifact.expected_bytes:
                    fh.close()
                    with contextlib.suppress(OSError):
                        part_path.unlink()
                    raise RuntimeError(
                        f"Download exceeded expected_bytes ({artifact.expected_bytes}) "
                        f"for {artifact.filename}; discarded .part file."
                    )
                fh.write(chunk)
                if progress_cb is not None:
                    progress_cb(artifact.filename, written, artifact.expected_bytes)
            fh.flush()
            os.fsync(fh.fileno())
    except requests.RequestException:
        # Preserve partial file for resume only when resume=True and size < expected_bytes.
        if not resume and part_path.exists():
            with contextlib.suppress(OSError):
                part_path.unlink()
        raise
    except Exception:
        if part_path.exists() and (
            not resume or part_path.stat().st_size >= artifact.expected_bytes
        ):
            with contextlib.suppress(OSError):
                part_path.unlink()
        raise
    finally:
        if resp is not None:
            resp.close()

    actual_bytes = part_path.stat().st_size
    if actual_bytes != artifact.expected_bytes:
        if not resume or actual_bytes > artifact.expected_bytes:
            with contextlib.suppress(OSError):
                part_path.unlink()
        raise RuntimeError(
            f"Incomplete download for {artifact.filename}: got {actual_bytes} bytes, "
            f"expected {artifact.expected_bytes}."
        )

    actual_sha = compute_sha256(part_path)
    if actual_sha != artifact.sha256:
        with contextlib.suppress(OSError):
            part_path.unlink()
        raise RuntimeError(
            f"SHA-256 mismatch for {artifact.filename}: expected {artifact.sha256}, "
            f"got {actual_sha}. Removed corrupt .part file."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(part_path, dest)
    return {
        "filename": artifact.filename,
        "sha256": actual_sha,
        "size": actual_bytes,
        "mtime_ns": dest.stat().st_mtime_ns,
        "skipped_existing": False,
    }


def pull_model(
    model_id: str,
    *,
    variant: str = "auto",
    active_provider: str = "CPUExecutionProvider",
    models_dir: str | Path | None = None,
    force: bool = False,
    resume: bool = True,
    offline: bool = False,
    session: requests.Session | None = None,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Download and SHA-256-verify a pinned catalog model variant."""
    if model_id in EXCLUDED_MODELS:
        raise ValueError(f"Model {model_id!r} is disallowed: {EXCLUDED_MODELS[model_id]}")
    spec = MODEL_CATALOG.get(model_id)
    if spec is None:
        raise ValueError(
            f"Unknown model_id {model_id!r}. Available: {', '.join(sorted(MODEL_CATALOG))}."
        )
    if is_offline_mode(offline):
        raise RuntimeError(
            "Offline mode active (GOLDPAN_OFFLINE=1 or --offline). Refusing to open network sockets."
        )

    resolved_variant = (
        recommended_variant_for_provider(model_id, active_provider)
        if variant == "auto"
        else variant.strip().lower()
    )
    variant_spec = spec.variants.get(resolved_variant)
    if variant_spec is None:
        raise ValueError(
            f"Unknown variant {resolved_variant!r} for {model_id!r}. "
            f"Available: {', '.join(sorted(spec.variants))}."
        )

    target_dir = resolve_default_models_dir(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    artifacts = variant_spec.files_for_machine()

    own_session = session is None
    http = session if session is not None else _build_http_session()
    downloaded_entries: dict[str, dict[str, Any]] = {}
    try:
        for art in artifacts:
            dest = _artifact_dest(target_dir, model_id, resolved_variant, art.filename)
            info = _download_artifact(
                http,
                art,
                dest,
                target_dir,
                force=force,
                resume=resume,
                progress_cb=progress_cb,
            )
            downloaded_entries[art.filename] = info
    finally:
        if own_session:
            http.close()

    # Clean empty .tmp dir best-effort
    tmp_dir = target_dir / TMP_DIRNAME
    if tmp_dir.is_dir():
        with contextlib.suppress(OSError):
            if not any(tmp_dir.iterdir()):
                tmp_dir.rmdir()

    with _manifest_lock:
        manifest = _load_manifest(target_dir)
        models_map = manifest.setdefault("models", {})
        model_entry = models_map.setdefault(model_id, {})
        model_entry[resolved_variant] = {
            "role": spec.role,
            "license": spec.license,
            "pulled_at": datetime.now(timezone.utc).isoformat(),
            "files": downloaded_entries,
        }
        _save_manifest_atomic(target_dir, manifest)

    return {
        "model_id": model_id,
        "role": spec.role,
        "variant": resolved_variant,
        "models_dir": str(target_dir),
        "license": spec.license,
        "files": downloaded_entries,
    }


def _check_variant_on_disk(
    models_dir: Path,
    model_id: str,
    variant: str,
    manifest_entry: dict[str, Any] | None,
    *,
    verify_checksums: bool = False,
) -> dict[str, Any]:
    spec = MODEL_CATALOG[model_id]
    artifacts = spec.variants[variant].files_for_machine()
    total_expected = sum(a.expected_bytes for a in artifacts)
    file_statuses: list[dict[str, Any]] = []
    all_present = True
    all_valid = True
    manifest_files = (
        manifest_entry.get("files", {}) if isinstance(manifest_entry, dict) else {}
    )

    for art in artifacts:
        dest = _artifact_dest(models_dir, model_id, variant, art.filename)
        if not dest.is_file():
            all_present = False
            all_valid = False
            file_statuses.append(
                {
                    "filename": art.filename,
                    "present": False,
                    "valid": False,
                    "expected_bytes": art.expected_bytes,
                    "actual_bytes": 0,
                    "reason": "missing",
                }
            )
            continue
        actual_bytes = dest.stat().st_size
        if actual_bytes != art.expected_bytes:
            all_valid = False
            file_statuses.append(
                {
                    "filename": art.filename,
                    "present": True,
                    "valid": False,
                    "expected_bytes": art.expected_bytes,
                    "actual_bytes": actual_bytes,
                    "reason": "size_mismatch",
                }
            )
            continue

        if verify_checksums:
            actual_sha = compute_sha256(dest)
            ok = actual_sha == art.sha256
            if not ok:
                all_valid = False
            file_statuses.append(
                {
                    "filename": art.filename,
                    "present": True,
                    "valid": ok,
                    "expected_bytes": art.expected_bytes,
                    "actual_bytes": actual_bytes,
                    "sha256": actual_sha,
                    "reason": "ok" if ok else "checksum_mismatch",
                }
            )
        else:
            mf = manifest_files.get(art.filename)
            if isinstance(mf, dict) and mf.get("sha256") != art.sha256:
                all_valid = False
                reason = "manifest_checksum_mismatch"
            elif isinstance(mf, dict) and mf.get("size") == art.expected_bytes:
                reason = "ok"
            else:
                reason = "unregistered_in_manifest"
            file_statuses.append(
                {
                    "filename": art.filename,
                    "present": True,
                    "valid": reason in ("ok", "unregistered_in_manifest"),
                    "expected_bytes": art.expected_bytes,
                    "actual_bytes": actual_bytes,
                    "reason": reason,
                }
            )

    return {
        "variant": variant,
        "installed": all_present,
        "valid": all_present and all_valid,
        "expected_bytes": total_expected,
        "files": file_statuses,
    }


def list_models_status(
    *,
    models_dir: str | Path | None = None,
    model_id: str | None = None,
    verify_checksums: bool = False,
) -> dict[str, Any]:
    """Return offline status of all catalog models (or a single model)."""
    if model_id is not None and model_id not in MODEL_CATALOG:
        raise ValueError(
            f"Unknown model_id {model_id!r}. Available: {', '.join(sorted(MODEL_CATALOG))}."
        )
    target_dir = resolve_default_models_dir(models_dir)
    manifest = _load_manifest(target_dir)
    models_map = manifest.get("models", {})
    ids = [model_id] if model_id is not None else list(MODEL_CATALOG.keys())

    items: list[dict[str, Any]] = []
    for mid in ids:
        spec = MODEL_CATALOG[mid]
        m_entry = models_map.get(mid, {}) if isinstance(models_map, dict) else {}
        variants_status = [
            _check_variant_on_disk(
                target_dir,
                mid,
                v,
                m_entry.get(v) if isinstance(m_entry, dict) else None,
                verify_checksums=verify_checksums,
            )
            for v in spec.variants
        ]
        installed_variants = [v["variant"] for v in variants_status if v["installed"]]
        valid_variants = [v["variant"] for v in variants_status if v["valid"]]
        items.append(
            {
                "model_id": mid,
                "role": spec.role,
                "display_name": spec.display_name,
                "license": spec.license,
                "installed": bool(installed_variants),
                "installed_variants": installed_variants,
                "valid_variants": valid_variants,
                "variants": variants_status,
            }
        )

    return {
        "models_dir": str(target_dir),
        "legacy_model_cache_env": is_legacy_model_cache_env(),
        "offline_mode": is_offline_mode(),
        "checksum_mode": "full_sha256" if verify_checksums else "manifest_and_size",
        "models": items,
    }


def verify_models(
    *,
    model_id: str | None = None,
    models_dir: str | Path | None = None,
    full: bool = True,
) -> dict[str, Any]:
    """Verify installed catalog models; returns ``ok=False`` if any installed or requested model fails."""
    status = list_models_status(
        models_dir=models_dir,
        model_id=model_id,
        verify_checksums=full,
    )
    failures: list[str] = []
    checked = 0
    for item in status["models"]:
        mid = item["model_id"]
        if model_id is not None and not item["installed"]:
            failures.append(f"{mid}: not installed")
            continue
        for v in item["variants"]:
            if not v["installed"] and model_id is None:
                # Skip uninstalled optional variants unless explicitly targeted
                if any(f["present"] for f in v["files"]):
                    checked += 1
                    failures.append(f"{mid}/{v['variant']}: incomplete files")
                continue
            checked += 1
            if not v["valid"]:
                bad = [
                    f"{f['filename']} ({f['reason']})"
                    for f in v["files"]
                    if not f["valid"]
                ]
                failures.append(f"{mid}/{v['variant']}: {', '.join(bad)}")

    return {
        **status,
        "checked_variants": checked,
        "failures": failures,
        "ok": len(failures) == 0 and (checked > 0 or model_id is None),
    }


def remove_model(
    model_id: str,
    *,
    variant: str | None = None,
    all_variants: bool = False,
    models_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Remove downloaded weights for a model (single variant or all variants)."""
    spec = MODEL_CATALOG.get(model_id)
    if spec is None:
        raise ValueError(f"Unknown model_id {model_id!r}.")
    target_dir = resolve_default_models_dir(models_dir)
    model_root = target_dir / model_id
    if (
        model_root.resolve() == target_dir.resolve()
        or not _is_path_within_dir(model_root, target_dir)
    ):
        raise ValueError(f"Invalid model directory path: {model_root}")

    v_norm: str | None = None
    v_dir: Path | None = None
    if not (all_variants or variant is None):
        v_norm = variant.strip().lower()
        if v_norm not in spec.variants:
            raise ValueError(
                f"Unknown variant {variant!r} for model {model_id!r}. "
                f"Valid variants: {sorted(spec.variants)}."
            )
        v_dir = model_root / v_norm
        if (
            v_dir.resolve() == model_root.resolve()
            or not _is_path_within_dir(v_dir, model_root)
        ):
            raise ValueError(f"Invalid variant path: {v_dir}")

    removed: list[str] = []
    with _manifest_lock:
        manifest = _load_manifest(target_dir)
        models_map = manifest.setdefault("models", {})
        if all_variants or variant is None:
            if model_root.exists():
                shutil.rmtree(model_root)
                removed.append(str(model_root))
            models_map.pop(model_id, None)
        else:
            assert v_norm is not None and v_dir is not None
            if v_dir.exists():
                shutil.rmtree(v_dir)
                removed.append(str(v_dir))
            if model_id in models_map and isinstance(models_map[model_id], dict):
                models_map[model_id].pop(v_norm, None)
                if not models_map[model_id]:
                    models_map.pop(model_id, None)
            if model_root.is_dir() and not any(model_root.iterdir()):
                with contextlib.suppress(OSError):
                    model_root.rmdir()
        if _manifest_path(target_dir).exists() or models_map:
            _save_manifest_atomic(target_dir, manifest)

    return {
        "model_id": model_id,
        "variant": "all" if (all_variants or variant is None) else v_norm,
        "removed_paths": removed,
        "removed": bool(removed),
        "models_dir": str(target_dir),
    }


def resolve_verified_model_files(
    model_id: str,
    preferred_variants: tuple[str, ...],
    *,
    models_dir: str | Path | None = None,
    legacy_cache_dir: str | Path | None = None,
    verify_sha256: bool = True,
) -> tuple[str | None, dict[str, Path] | None, str]:
    """Resolve verified ONNX + tokenizer file paths for ``model_id``.

    Returns ``(variant, {filename: Path}, status_reason)``.
    Status reasons: ``"ok"``, ``"model_not_pulled"``, ``"checksum_mismatch"``,
    ``"size_mismatch"``.
    """
    spec = MODEL_CATALOG.get(model_id)
    if spec is None:
        return (None, None, f"unknown_model:{model_id}")

    target_dir = resolve_default_models_dir(models_dir)
    manifest = _load_manifest(target_dir)
    m_entry = manifest.get("models", {}).get(model_id, {})

    saw_corrupt: str | None = None
    for variant in preferred_variants:
        v_spec = spec.variants.get(variant)
        if v_spec is None:
            continue
        artifacts = v_spec.files_for_machine()
        paths_map: dict[str, Path] = {}
        present_all = True
        for art in artifacts:
            p = _artifact_dest(target_dir, model_id, variant, art.filename)
            if not p.is_file():
                present_all = False
                break
            paths_map[art.filename] = p
        if not present_all:
            continue

        # Size check first
        bad_size = False
        for art in artifacts:
            if paths_map[art.filename].stat().st_size != art.expected_bytes:
                bad_size = True
                saw_corrupt = "size_mismatch"
                break
        if bad_size:
            continue

        if verify_sha256:
            bad_sha = False
            for art in artifacts:
                if compute_sha256(paths_map[art.filename]) != art.sha256:
                    bad_sha = True
                    saw_corrupt = "checksum_mismatch"
                    break
            if bad_sha:
                continue
        else:
            # Lightweight probe mode: require exact size + manifest entry matching catalog SHA-256
            vf = m_entry.get(variant, {}).get("files", {}) if isinstance(m_entry, dict) else {}
            if any(
                not isinstance(vf.get(art.filename), dict)
                or vf[art.filename].get("sha256") != art.sha256
                for art in artifacts
            ):
                saw_corrupt = "checksum_mismatch"
                continue

        return (variant, paths_map, "ok")

    # Legacy flat cache dir compatibility (GOLDPAN_MODEL_CACHE or explicit cache_dir)
    legacy_dir = Path(legacy_cache_dir) if legacy_cache_dir is not None else None
    if legacy_dir is not None and legacy_dir.is_dir():
        for variant in preferred_variants:
            v_spec = spec.variants.get(variant)
            if v_spec is None:
                continue
            artifacts = v_spec.files_for_machine()
            paths_map = {art.filename: legacy_dir / art.filename for art in artifacts}
            if not all(p.is_file() for p in paths_map.values()):
                continue
            if any(paths_map[art.filename].stat().st_size != art.expected_bytes for art in artifacts):
                saw_corrupt = "size_mismatch"
                continue
            if any(
                compute_sha256(paths_map[art.filename]) != art.sha256
                for art in artifacts
            ):
                # Legacy flat caches have no manifest.json; always verify SHA-256 (fail-closed).
                saw_corrupt = "checksum_mismatch"
                continue
            return (variant, paths_map, "ok")

    return (None, None, saw_corrupt or "model_not_pulled")
