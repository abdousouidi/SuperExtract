"""Extraction backend registry and shared internal backend utilities."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

from .base import BaseBackend, ExtractionResult, PageStats
from ..utils.pages import parse_page_ranges

_CID_RE = re.compile(r"\(cid:\d+\)")


def _import_pymupdf():
    """Import ``pymupdf`` lazily without triggering ``fitz`` deprecation warnings."""
    try:
        import pymupdf

        return pymupdf
    except ImportError:
        import fitz

        return fitz


def _clean_table_rows(raw_rows: list[list[Any]] | None) -> list[list[str]]:
    """Convert raw extracted table cells into cleaned strings without SI normalization."""
    if not raw_rows:
        return []
    return [
        ["" if cell is None else " ".join(str(cell).split()) for cell in row]
        for row in raw_rows
    ]


def _compute_page_stats(
    page_num: int,
    backend: str,
    text: str,
    *,
    ocr_triggered: bool = False,
    table_count: int = 0,
    image_count: int = 0,
    columns_detected: int = 1,
) -> PageStats:
    """Compute quality and layout statistics for one extracted page."""
    char_count = len(text)
    if char_count == 0:
        return PageStats(
            page=page_num,
            backend=backend,
            char_count=0,
            printable_ratio=0.0,
            garbage_ratio=0.0,
            ocr_triggered=ocr_triggered,
            table_count=table_count,
            image_count=image_count,
            columns_detected=columns_detected,
        )

    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    control_or_repl = sum(
        1
        for ch in text
        if ch == "\ufffd" or (unicodedata.category(ch) == "Cc" and ch not in "\n\r\t")
    )
    cid_chars = sum(len(m.group(0)) for m in _CID_RE.finditer(text))
    garbage_chars = min(char_count, control_or_repl + cid_chars)
    return PageStats(
        page=page_num,
        backend=backend,
        char_count=char_count,
        printable_ratio=printable / char_count,
        garbage_ratio=garbage_chars / char_count,
        ocr_triggered=ocr_triggered,
        table_count=table_count,
        image_count=image_count,
        columns_detected=columns_detected,
    )


def _slice_pdf_pages(
    path: str | Path, pages: str | None, tmp_dir: Path
) -> tuple[Path, list[int] | None]:
    """Slice requested ``pages`` into a temporary sub-PDF inside ``tmp_dir`` if possible."""
    src_path = Path(path)
    if pages is None or not str(pages).strip():
        return src_path, None

    try:
        pymupdf = _import_pymupdf()
    except Exception:
        return src_path, None

    with pymupdf.open(str(src_path)) as src_doc:
        page_indices = parse_page_ranges(pages, len(src_doc))
        sub_pdf = tmp_dir / f"{src_path.stem}_pages.pdf"
        with pymupdf.open() as dst_doc:
            for idx in page_indices:
                dst_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
            dst_doc.save(str(sub_pdf))
    return sub_pdf, page_indices


def _collect_sorted_markdown(out_dir: Path) -> tuple[str, int]:
    """Read and join all Markdown files under ``out_dir`` in deterministic sorted order."""
    mds = sorted(out_dir.rglob("*.md"))
    parts: list[str] = []
    for md_path in mds:
        content = md_path.read_text(encoding="utf-8", errors="replace").strip()
        if content:
            parts.append(content)
    merged = ("\n\n".join(parts) + "\n") if parts else ""
    return merged, len(mds)


from .pymupdf_backend import PyMuPDFBackend  # noqa: E402
from .pdfplumber_backend import PdfPlumberBackend  # noqa: E402
from .pdftotext_backend import PdfToTextBackend  # noqa: E402
from .mineru_backend import MinerUBackend  # noqa: E402
from .docling_backend import DoclingBackend  # noqa: E402
from .ocr_backend import OCRBackend  # noqa: E402

ALL_BACKENDS = [
    MinerUBackend,
    DoclingBackend,
    PyMuPDFBackend,
    PdfPlumberBackend,
    PdfToTextBackend,
    OCRBackend,
]


def available_backends() -> list[BaseBackend]:
    """Return instances of all currently available backends."""
    out: list[BaseBackend] = []
    for cls in ALL_BACKENDS:
        backend = cls()
        if backend.available():
            out.append(backend)
    return out


def get_backend(name: str) -> BaseBackend:
    """Instantiate and return the requested backend if available."""
    for cls in ALL_BACKENDS:
        if cls.name == name:
            backend = cls()
            if not backend.available():
                raise RuntimeError(f"Backend not available: {name}")
            return backend
    raise ValueError(f"Unknown backend: {name}")


__all__ = ["BaseBackend", "ExtractionResult", "available_backends", "get_backend", "ALL_BACKENDS"]
