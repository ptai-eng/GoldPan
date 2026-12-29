"""GoldPan AI v3.1 Offline Vietnamese & Multilingual OCR Module (lazy PEP-562 exports)."""

from typing import Any

__all__ = [
    "OCRResult",
    "PageOCRResult",
    "VietnameseOfflineOCR",
    "is_scanned_pdf",
    "preprocess_ocr_image",
    "render_pdf_page_to_image",
]


def __getattr__(name: str) -> Any:
    if name in ("OCRResult", "PageOCRResult", "VietnameseOfflineOCR"):
        from . import engine

        return getattr(engine, name)
    if name == "preprocess_ocr_image":
        from . import image_preprocess

        return image_preprocess.preprocess_ocr_image
    if name in ("is_scanned_pdf", "render_pdf_page_to_image"):
        from . import pdf_scanner

        return getattr(pdf_scanner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
