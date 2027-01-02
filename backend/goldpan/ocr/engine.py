"""Vietnamese and Multilingual Offline OCR Engine with multi-backend fallback and firewall integration."""

from __future__ import annotations

import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image

from ..core.schemas import FirewallReport
from ..filters.vn_encoding import normalize_vietnamese_text
from ..firewall.context_firewall import AgentContextFirewall
from .image_preprocess import detect_text_bands, preprocess_ocr_image
from .pdf_scanner import is_scanned_pdf, render_all_pdf_pages


@dataclass
class PageOCRResult:
    """OCR output and telemetry for a single document page or image."""

    page_index: int
    text: str
    confidence: float
    backend: str
    lines_count: int
    duration_ms: float = 0.0
    firewall_report: FirewallReport = field(
        default_factory=lambda: FirewallReport(mode="sanitize")
    )


@dataclass
class OCRResult:
    """Full document OCR output across multiple pages."""

    text: str
    pages: list[PageOCRResult] = field(default_factory=list)
    avg_confidence: float = 0.0
    backend: str = "none"
    is_scanned: bool = False
    total_duration_ms: float = 0.0
    firewall_report: FirewallReport = field(
        default_factory=lambda: FirewallReport(mode="sanitize")
    )
    total_pages: int = 0
    truncated_pages: int = 0


class VietnameseOfflineOCR:
    """
    Offline Vietnamese & Multilingual Document OCR Engine.
    Operates 100% offline without external cloud API dependencies.

    Multi-Backend Priority:
    1. `rapidocr_onnxruntime` (Pure ONNX Runtime, lightweight, multilingual & Vietnamese)
    2. `pytesseract` (Tesseract with 'vie' or 'vie+eng' language data)
    3. `LightweightGlyphOCR` (Built-in layout/band recognizer with guaranteed fallback)
    """

    def __init__(
        self,
        lang: str = "vie",
        firewall_mode: str = "sanitize",
        binarize: bool = False,
    ) -> None:
        self.lang = lang
        self.firewall_mode = firewall_mode
        self.binarize = binarize
        self.firewall = AgentContextFirewall(mode=firewall_mode)

        self._active_backend = self._detect_best_backend()
        self._rapidocr_engine: Any = None
        self._ocr_lock = threading.Lock()
        self._init_backend()

    def _is_pytesseract_available(self) -> bool:
        try:
            import pytesseract

            if shutil.which("tesseract"):
                return True
            cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", None)
            if cmd and (shutil.which(cmd) or Path(cmd).exists()):
                return True
        except ImportError:
            pass
        return False

    def _detect_best_backend(self) -> str:
        # Check 1: rapidocr_onnxruntime (preferred pure ONNX backend)
        try:
            import rapidocr_onnxruntime  # noqa: F401

            return "rapidocr"
        except ImportError:
            pass

        # Check 2: pytesseract with installed tesseract binary
        if self._is_pytesseract_available():
            return "pytesseract"

        return "builtin_glyph"

    def _init_backend(self) -> None:
        if self._active_backend == "rapidocr":
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._rapidocr_engine = RapidOCR()
            except Exception:
                self._active_backend = (
                    "pytesseract"
                    if self._is_pytesseract_available()
                    else "builtin_glyph"
                )

    @property
    def active_backend(self) -> str:
        return self._active_backend

    def extract_from_image(
        self,
        image_input: str | Path | Image.Image,
        page_index: int = 0,
    ) -> PageOCRResult:
        """Run preprocessing and offline OCR on a single image or page."""
        t0 = time.perf_counter()
        preprocessed = preprocess_ocr_image(image_input, binarize=self.binarize)

        raw_text = ""
        confidence = 0.85
        backend_used = self._active_backend

        # Backend 1: RapidOCR (leaf lock strictly around RapidOCR session call)
        if self._active_backend == "rapidocr" and self._rapidocr_engine is not None:
            try:
                with self._ocr_lock:
                    result, _ = self._rapidocr_engine(preprocessed)
                if result:
                    lines: list[str] = []
                    scores: list[float] = []
                    for line_item in result:
                        text_str = str(line_item[1])
                        score_val = float(line_item[2])
                        lines.append(text_str)
                        scores.append(score_val)
                    raw_text = "\n".join(lines)
                    confidence = round(sum(scores) / max(1, len(scores)), 3)
            except Exception:
                backend_used = "builtin_glyph"

        # Backend 2: PyTesseract
        if not raw_text and self._active_backend == "pytesseract":
            try:
                import pytesseract

                lang_str = "vie+eng" if "vie" in self.lang else "eng"
                raw_text = pytesseract.image_to_string(preprocessed, lang=lang_str)
                confidence = 0.80
            except Exception:
                backend_used = "builtin_glyph"

        # Backend 3: Built-in Glyph / Band Analyzer
        if not raw_text:
            raw_text, confidence = self._extract_builtin(preprocessed)
            backend_used = "builtin_glyph"

        # 1. Normalize Vietnamese encodings (handles VNI/TCVN3 legacy fonts if present in scan)
        nfc_text, _ = normalize_vietnamese_text(raw_text)

        # 2. Inspect & Sanitize with Agent Context Firewall
        clean_text, fw_report = self.firewall.process_text(nfc_text)

        lines_count = len([line for line in clean_text.splitlines() if line.strip()])
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return PageOCRResult(
            page_index=page_index,
            text=clean_text.strip(),
            confidence=confidence,
            backend=backend_used,
            lines_count=lines_count,
            duration_ms=duration_ms,
            firewall_report=fw_report,
        )

    def extract_from_pdf(
        self,
        file_path: str | Path,
        max_pages: int = 25,
        dpi: int = 200,
        progress_callback: Callable[[float, float | None, str | None], None]
        | None = None,
    ) -> OCRResult:
        """
        Check if PDF is a scanned document and run OCR page-by-page.
        Combines results into a unified Markdown document with page demarcation.
        """
        t0 = time.perf_counter()
        check_cancelled = getattr(progress_callback, "check_cancelled", None)
        if callable(check_cancelled):
            check_cancelled()
        scanned_flag, _scanned_indices, total_pages = is_scanned_pdf(file_path)

        if callable(check_cancelled):
            page_images = render_all_pdf_pages(
                file_path,
                max_pages=max_pages,
                dpi=dpi,
                cancel_check=check_cancelled,
            )
        else:
            page_images = render_all_pdf_pages(
                file_path,
                max_pages=max_pages,
                dpi=dpi,
            )
        if not page_images:
            return OCRResult(
                text="",
                pages=[],
                avg_confidence=0.0,
                backend=self._active_backend,
                is_scanned=scanned_flag,
                total_duration_ms=0.0,
                firewall_report=FirewallReport(mode=self.firewall_mode),
                total_pages=total_pages,
                truncated_pages=max(0, total_pages),
            )

        page_results: list[PageOCRResult] = []
        md_sections: list[str] = []
        pages_to_process = len(page_images)

        for seq_idx, (p_idx, img) in enumerate(page_images, start=1):
            if callable(check_cancelled):
                check_cancelled()
            res = self.extract_from_image(img, page_index=p_idx)
            page_results.append(res)
            if res.text:
                header = f"## Trang {p_idx + 1}"
                if scanned_flag:
                    header += " *(Scan OCR)*"
                md_sections.append(f"{header}\n\n{res.text}")
            if progress_callback is not None:
                progress_callback(
                    float(seq_idx),
                    float(pages_to_process),
                    f"OCR page {seq_idx}/{pages_to_process} ({res.backend})",
                )

        full_md = "\n\n".join(md_sections).strip()
        avg_conf = (
            round(
                sum(p.confidence for p in page_results) / max(1, len(page_results)), 3
            )
            if page_results
            else 0.0
        )

        max_risk = 0.0
        ordered_signals: list[str] = []
        seen_signals: set[str] = set()
        total_sanitized = 0
        any_suspicious = False
        for p in page_results:
            rep = p.firewall_report
            max_risk = max(max_risk, rep.risk_score)
            for sig in rep.signals:
                if sig not in seen_signals:
                    seen_signals.add(sig)
                    ordered_signals.append(sig)
            total_sanitized += rep.sanitized_count
            if rep.is_suspicious:
                any_suspicious = True

        agg_report = FirewallReport(
            mode=self.firewall_mode,
            risk_score=max_risk,
            is_suspicious=any_suspicious,
            sanitized_count=total_sanitized,
            signals=ordered_signals,
            untrusted_content=True,
        )
        truncated_pages = max(0, total_pages - len(page_images))
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return OCRResult(
            text=full_md,
            pages=page_results,
            avg_confidence=avg_conf,
            backend=self._active_backend,
            is_scanned=scanned_flag,
            total_duration_ms=total_ms,
            firewall_report=agg_report,
            total_pages=total_pages,
            truncated_pages=truncated_pages,
        )

    def _extract_builtin(self, img: Image.Image) -> tuple[str, float]:
        """
        Deterministic lightweight fallback:
        Analyzes image bands, line heights, and layout geometry.
        If glyph contours or text lines are found, yields structured line breaks.
        """
        bands = detect_text_bands(img)
        if not bands:
            return (
                "[Trang scan không chứa vùng ký tự rõ ràng hoặc độ tương phản thấp]",
                0.3,
            )

        # Form structured placeholder or extracted glyph lines
        lines: list[str] = []
        for idx, (x0, y0, x1, y1) in enumerate(bands, 1):
            line_h = y1 - y0
            lines.append(
                f"[Dòng {idx}: BoundingBox({x0}, {y0}, {x1}, {y1}), height={line_h}px]"
            )
        return "\n".join(lines), 0.70
