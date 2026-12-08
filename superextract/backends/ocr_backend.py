"""Column-aware OCR backend using PyMuPDF rasterization and Tesseract."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compute_page_stats, _import_pymupdf
from .base import BaseBackend, ExtractionResult, PageExtraction, PageStats
from ..utils.pages import parse_page_ranges

if TYPE_CHECKING:
    from PIL import Image


def _preprocess_ocr_image(img: "Image.Image") -> "Image.Image":
    """Convert rasterized page to autocontrasted grayscale for cleaner OCR."""
    from PIL import ImageOps

    gray = ImageOps.grayscale(img)
    return ImageOps.autocontrast(gray)


def _segment_scanned_columns_with_offsets(
    img: "Image.Image",
) -> tuple[list[tuple["Image.Image", int, int, bool]], int]:
    """Segment a rasterized page into crops with exact ``(offset_x_px, offset_y_px, is_header_banner)``."""
    from PIL import Image, ImageOps

    gray = img if img.mode == "L" else ImageOps.grayscale(img)
    w, h = gray.size
    if w < 100 or h < 50:
        return [(img, 0, 0, False)], 1

    bin_img = gray.point(lambda p: 1 if p < 200 else 0)
    raw = bin_img.tobytes()
    row_counts = [raw[y * w : (y + 1) * w].count(1) for y in range(h)]
    if not any(row_counts):
        return [(img, 0, 0, False)], 1

    # Step 1: Detect a full-width top header/title band crossing the center 45%..55% width.
    center_x0 = int(0.45 * w)
    center_x1 = max(center_x0 + 1, int(0.55 * w))
    center_w = center_x1 - center_x0
    header_limit = int(0.40 * h)
    last_center_y: int | None = None
    for y in range(header_limit - 1, -1, -1):
        if raw[y * w + center_x0 : y * w + center_x1].count(1) > 0.005 * center_w:
            last_center_y = y
            break

    body_y0 = 0
    if last_center_y is not None:
        min_blank_h = max(6, int(0.008 * h))
        blank_thresh = 0.002 * w
        y = last_center_y + 1
        while y < h:
            if row_counts[y] < blank_thresh:
                gap_start = y
                while y < h and row_counts[y] < blank_thresh:
                    y += 1
                gap_end = y
                if (gap_end - gap_start) >= min_blank_h and (h - gap_end) >= 50:
                    body_y0 = (gap_start + gap_end) // 2
                    break
            else:
                y += 1

    # Step 2: Vertical ink projection on the body band across central zone [30%..70%].
    body_h = h - body_y0
    active_indices = [y for y in range(body_y0, h) if row_counts[y] > 0]
    if not active_indices:
        return [(img, 0, 0, False)], 1

    act_y0, act_y1 = active_indices[0], active_indices[-1] + 1
    act_h = act_y1 - act_y0
    t_raw = bin_img.crop((0, act_y0, w, act_y1)).transpose(Image.Transpose.TRANSPOSE).tobytes()
    col_counts = [t_raw[x * act_h : (x + 1) * act_h].count(1) for x in range(w)]

    z0 = int(0.30 * w)
    z1 = int(0.70 * w)
    col_blank_thresh = 0.005 * act_h

    best_start = best_end = best_len = 0
    cur_start: int | None = None
    for x in range(z0, z1):
        if col_counts[x] < col_blank_thresh:
            if cur_start is None:
                cur_start = x
        else:
            if cur_start is not None:
                if x - cur_start > best_len:
                    best_len, best_start, best_end = x - cur_start, cur_start, x
                cur_start = None
    if cur_start is not None and z1 - cur_start > best_len:
        best_len, best_start, best_end = z1 - cur_start, cur_start, z1

    min_valley_w = max(8, int(0.02 * w))
    if best_len < min_valley_w:
        return [(img, 0, 0, False)], 1

    cut_x = (best_start + best_end) // 2
    if cut_x <= 0 or cut_x >= w:
        return [(img, 0, 0, False)], 1

    left_ink = sum(col_counts[:cut_x])
    right_ink = sum(col_counts[cut_x:])
    left_bin = bin_img.crop((0, act_y0, cut_x, act_y1)).tobytes()
    right_bin = bin_img.crop((cut_x, act_y0, w, act_y1)).tobytes()
    rw = w - cut_x
    left_rows = [y for y in range(act_h) if 1 in left_bin[y * cut_x : (y + 1) * cut_x]]
    right_rows = [y for y in range(act_h) if 1 in right_bin[y * rw : (y + 1) * rw]]
    if not left_rows or not right_rows:
        return [(img, 0, 0, False)], 1

    left_span = left_rows[-1] - left_rows[0] + 1
    right_span = right_rows[-1] - right_rows[0] + 1

    if (
        (left_ink / (act_h * cut_x)) >= 0.003
        and (right_ink / (act_h * rw)) >= 0.003
        and left_span >= 0.10 * body_h
        and right_span >= 0.10 * body_h
    ):
        crops: list[tuple[Image.Image, int, int, bool]] = []
        if body_y0 > 0 and any(row_counts[:body_y0]):
            crops.append((img.crop((0, 0, w, body_y0)), 0, 0, True))
        crops.append((img.crop((0, body_y0, cut_x, h)), 0, body_y0, False))
        crops.append((img.crop((cut_x, body_y0, w, h)), cut_x, body_y0, False))
        return crops, 2

    return [(img, 0, 0, False)], 1


def _segment_scanned_columns(img: "Image.Image") -> tuple[list["Image.Image"], int]:
    """Segment a rasterized page into ``[optional header, left_col, right_col]`` when 2-column."""
    crops_with_offsets, cols = _segment_scanned_columns_with_offsets(img)
    return [crop for crop, _, _, _ in crops_with_offsets], cols


class OCRBackend(BaseBackend):
    """Per-page column-aware OCR backend powered by PyMuPDF rasterization and Tesseract."""

    name = "ocr-tesseract"

    def available(self) -> bool:
        if shutil.which("tesseract") is None:
            return False
        try:
            _import_pymupdf()
            return True
        except Exception:
            return False

    def _run_tesseract(
        self, idx: int, img_path: Path, lang: str, psm: int
    ) -> tuple[str, str | None, bool]:
        """Run Tesseract on one crop; returns ``(text, warning, failed)``."""
        cmd = ["tesseract", str(img_path), "stdout", "--psm", str(psm), "-l", lang]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
        except Exception as exc:
            return "", f"page {idx + 1} OCR failed: {exc}", True

        if proc.returncode != 0:
            detail = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
            return "", f"page {idx + 1} OCR failed (rc={proc.returncode}): {detail}", True
        return (proc.stdout or "").strip(), None, False

    def _ocr_image(
        self,
        idx: int,
        img_path: Path,
        lang: str,
        *,
        psm: int = 3,
    ) -> tuple[int, str, str | None, int]:
        """Preprocess, segment columns, and OCR ``img_path``."""
        try:
            from PIL import Image

            with Image.open(img_path) as raw_img:
                pre_img = _preprocess_ocr_image(raw_img)
                crops, cols = _segment_scanned_columns(pre_img)
        except Exception as exc:
            return idx, "", f"page {idx + 1} OCR image preprocessing failed: {exc}", 1

        if len(crops) == 1:
            crops[0].save(str(img_path))
            crop_paths = [img_path]
        else:
            crop_paths = []
            for c_idx, crop in enumerate(crops):
                c_path = img_path.with_name(f"{img_path.stem}_c{c_idx}.png")
                crop.save(str(c_path))
                crop_paths.append(c_path)

        parts: list[str] = []
        warnings_local: list[str] = []
        for c_path in crop_paths:
            txt, warn, failed = self._run_tesseract(idx, c_path, lang, psm)
            if failed:
                if warn:
                    warnings_local.append(warn)
                continue
            if not txt and psm != 6:
                txt_fb, warn_fb, failed_fb = self._run_tesseract(idx, c_path, lang, 6)
                if not failed_fb and txt_fb:
                    txt = txt_fb
                elif failed_fb and warn_fb:
                    warnings_local.append(warn_fb)
            if txt:
                parts.append(txt)

        merged_text = "\n\n".join(parts).strip()
        warning = "; ".join(warnings_local) if warnings_local else None
        return idx, merged_text, warning, cols

    def _open_pdf(self, pymupdf_mod: Any, path: str | Path, password: str | None) -> Any:
        doc = pymupdf_mod.open(str(path))
        if doc.needs_pass:
            if not doc.authenticate(password or "") or doc.is_encrypted:
                doc.close()
                raise ValueError("PDF is encrypted and requires a valid password")
        return doc

    def extract_pages(
        self,
        path: str | Path,
        page_indices: list[int],
        dpi: int = 300,
        lang: str = "eng",
        max_workers: int = 4,
        *,
        psm: int = 3,
        password: str | None = None,
        warnings: list[str] | None = None,
    ) -> dict[int, PageExtraction]:
        """Render and OCR only the requested 0-based ``page_indices``."""
        target_indices = sorted(set(page_indices))
        if not target_indices:
            return {}

        pymupdf_mod = _import_pymupdf()
        tmp_dir = tempfile.mkdtemp(prefix="superextract_ocr_")
        results: dict[int, PageExtraction] = {}

        try:
            rendered: list[tuple[int, Path]] = []
            with self._open_pdf(pymupdf_mod, path, password) as doc:
                total_pages = len(doc)
                for idx in target_indices:
                    if idx < 0 or idx >= total_pages:
                        raise ValueError(
                            f"Page index {idx} out of range for document with {total_pages} page(s)"
                        )
                    pix = None
                    try:
                        pix = doc[idx].get_pixmap(dpi=dpi)
                        img_path = Path(tmp_dir) / f"page_{idx + 1}.png"
                        pix.save(str(img_path))
                        rendered.append((idx, img_path))
                    finally:
                        pix = None

            worker_count = max(1, min(max_workers, len(rendered)))
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                futures = [
                    pool.submit(self._ocr_image, idx, img_path, lang, psm=psm)
                    for idx, img_path in rendered
                ]
                for fut in futures:
                    idx, text, warn, cols = fut.result()
                    if warn and warnings is not None:
                        warnings.append(warn)
                    stats = _compute_page_stats(
                        idx + 1,
                        self.name,
                        text,
                        ocr_triggered=True,
                        columns_detected=cols,
                    )
                    results[idx] = PageExtraction(
                        page=idx + 1,
                        markdown=text,
                        stats=stats,
                    )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        return {idx: results[idx] for idx in target_indices if idx in results}

    def extract(
        self,
        path: str | Path,
        pages: str | None = None,
        dpi: int = 300,
        lang: str = "eng",
        *,
        psm: int = 3,
        password: str | None = None,
    ) -> ExtractionResult:
        pymupdf_mod = _import_pymupdf()
        with self._open_pdf(pymupdf_mod, path, password) as doc:
            page_indices = parse_page_ranges(pages, len(doc))

        warnings: list[str] = []
        per_page = self.extract_pages(
            path,
            page_indices,
            dpi=dpi,
            lang=lang,
            psm=psm,
            password=password,
            warnings=warnings,
        )

        page_list = [per_page[idx] for idx in page_indices if idx in per_page]
        stats_list: list[PageStats] = [p.stats for p in page_list if p.stats is not None]
        markdown = "\n\n".join(p.markdown for p in page_list if p.markdown).strip()
        if markdown:
            markdown += "\n"

        return ExtractionResult(
            backend=self.name,
            markdown=markdown,
            tables=[],
            metadata={
                "pages": len(page_indices),
                "dpi": dpi,
                "lang": lang,
                "psm": psm,
            },
            warnings=warnings,
            pages=page_list,
            page_stats=stats_list,
        )
