"""Layout-aware PyMuPDF PDF extraction backend."""

from __future__ import annotations

import base64
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import _clean_table_rows, _compute_page_stats, _import_pymupdf
from .base import (
    BBox,
    BaseBackend,
    DocumentBlock,
    ExtractionResult,
    ImageAsset,
    PageExtraction,
    PageStats,
    TableBlock,
)
from ..layout.columns import LayoutItem, extract_text_blocks, order_layout_items_xycut
from ..layout.tables import table_quality_score
from ..layout.typography import (
    TextBlock,
    is_margin_candidate,
    is_standalone_page_number,
    render_text_block_with_meta,
)
from ..normalize import markdown_table
from ..utils.pages import parse_page_ranges

_VALID_IMAGE_MODES = {"none", "files", "base64"}


def _bbox_overlaps_table(bbox: BBox, table_bboxes: list[BBox]) -> bool:
    """Return True if ``bbox`` center lies in or >=50% of its area overlaps any table bbox."""
    bx0, by0, bx1, by1 = bbox
    cx = (bx0 + bx1) / 2.0
    cy = (by0 + by1) / 2.0
    b_area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)

    for tx0, ty0, tx1, ty1 in table_bboxes:
        if tx0 <= cx <= tx1 and ty0 <= cy <= ty1:
            return True
        if b_area > 0.0:
            ix0 = max(bx0, tx0)
            iy0 = max(by0, ty0)
            ix1 = min(bx1, tx1)
            iy1 = min(by1, ty1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if inter / b_area >= 0.5:
                return True
    return False


class PyMuPDFBackend(BaseBackend):
    """Layout-aware PDF extraction backend built on PyMuPDF."""

    name = "pymupdf"

    def available(self) -> bool:
        try:
            _import_pymupdf()
            return True
        except Exception:
            return False

    def _find_page_tables(self, page: Any, page_idx: int, warnings: list[str]) -> list[TableBlock]:
        try:
            try:
                finder = page.find_tables(use_layout=False)
            except TypeError as exc:
                if "unexpected keyword argument" in str(exc):
                    finder = page.find_tables()
                else:
                    raise
        except Exception as exc:
            warnings.append(f"page {page_idx + 1} table extraction failed: {exc}")
            return []

        blocks: list[TableBlock] = []
        for tbl in getattr(finder, "tables", []):
            clean_rows = _clean_table_rows(tbl.extract())
            if not clean_rows or not any(cell for row in clean_rows for cell in row):
                continue
            bbox = tuple(float(v) for v in tbl.bbox) if getattr(tbl, "bbox", None) else None
            blocks.append(
                TableBlock(
                    page=page_idx + 1,
                    rows=clean_rows,
                    bbox=bbox,
                    source_backend=self.name,
                    score=table_quality_score(clean_rows),
                )
            )
        return blocks

    def _extract_page_images(
        self,
        doc: Any,
        page: Any,
        page_idx: int,
        pymupdf_mod: Any,
        *,
        image_mode: str,
        images_dir: Path | None,
        seen_xrefs: set[int],
        warnings: list[str],
    ) -> tuple[list[ImageAsset], list[str], int]:
        page_imgs = page.get_images(full=True) or []
        smask_xrefs = {int(info[1]) for info in page_imgs if len(info) > 1 and info[1]}
        assets: list[ImageAsset] = []
        md_links: list[str] = []
        valid_count = 0

        for info in page_imgs:
            xref = int(info[0])
            if xref in smask_xrefs or xref in seen_xrefs:
                continue
            w_meta = int(info[2]) if len(info) > 2 and info[2] else 0
            h_meta = int(info[3]) if len(info) > 3 and info[3] else 0
            if (w_meta and w_meta < 16) or (h_meta and h_meta < 16):
                continue

            seen_xrefs.add(xref)
            if image_mode == "none":
                valid_count += 1
                continue

            pix = None
            converted = None
            try:
                pix = pymupdf_mod.Pixmap(doc, xref)
                if pix.width < 16 or pix.height < 16:
                    continue
                if pix.n - pix.alpha >= 4 or (pix.colorspace and pix.colorspace.n > 3):
                    converted = pymupdf_mod.Pixmap(pymupdf_mod.csRGB, pix)
                    active_pix = converted
                else:
                    active_pix = pix
                png_bytes = active_pix.tobytes("png")
                img_w, img_h = active_pix.width, active_pix.height
            except Exception as exc:
                warnings.append(f"page {page_idx + 1} image xref={xref} extraction failed: {exc}")
                continue
            finally:
                converted = None
                pix = None

            valid_count += 1
            idx = len(assets) + 1
            if image_mode == "files":
                assert images_dir is not None
                images_dir.mkdir(parents=True, exist_ok=True)
                img_path = images_dir / f"p{page_idx + 1}_{idx}.png"
                img_path.write_bytes(png_bytes)
                md_links.append(f"![image p{page_idx + 1}-{idx}]({img_path})")
                assets.append(
                    ImageAsset(
                        page=page_idx + 1,
                        index=idx,
                        xref=xref,
                        width=img_w,
                        height=img_h,
                        mime="image/png",
                        path=str(img_path),
                    )
                )
            else:
                b64 = base64.b64encode(png_bytes).decode("ascii")
                data_uri = f"data:image/png;base64,{b64}"
                md_links.append(f"![image p{page_idx + 1}-{idx}]({data_uri})")
                assets.append(
                    ImageAsset(
                        page=page_idx + 1,
                        index=idx,
                        xref=xref,
                        width=img_w,
                        height=img_h,
                        mime="image/png",
                        data_uri=data_uri,
                    )
                )

        return assets, md_links, valid_count

    def _empty_page_extraction(self, page_idx: int) -> tuple[PageExtraction, PageStats]:
        stats = _compute_page_stats(
            page_idx + 1,
            self.name,
            "",
            ocr_triggered=False,
            table_count=0,
            image_count=0,
            columns_detected=1,
        )
        pe = PageExtraction(
            page=page_idx + 1,
            markdown="",
            tables=[],
            images=[],
            stats=stats,
            blocks=[],
        )
        return pe, stats

    def extract(
        self,
        path: str | Path,
        pages: str | None = None,
        *,
        image_mode: str = "none",
        images_dir: str | Path | None = None,
        extract_tables: bool = True,
        strip_headers_footers: bool = True,
        password: str | None = None,
        preserve_inline_styles: bool = False,
    ) -> ExtractionResult:
        if image_mode not in _VALID_IMAGE_MODES:
            raise ValueError(
                f"Invalid image_mode {image_mode!r}; expected one of {sorted(_VALID_IMAGE_MODES)}"
            )

        pymupdf_mod = _import_pymupdf()
        src_path = Path(path)
        resolved_images_dir: Path | None = None
        if image_mode == "files":
            resolved_images_dir = (
                Path(images_dir)
                if images_dir is not None
                else src_path.parent / f"{src_path.stem}_images"
            )

        warnings: list[str] = []
        all_table_blocks: list[TableBlock] = []
        all_images: list[ImageAsset] = []
        all_blocks: list[DocumentBlock] = []
        page_extractions: list[PageExtraction] = []
        all_stats: list[PageStats] = []
        page_heights: dict[int, float] = {}

        with pymupdf_mod.open(str(src_path)) as doc:
            if doc.needs_pass:
                if not doc.authenticate(password or "") or doc.is_encrypted:
                    raise ValueError("PDF is encrypted and requires a valid password")

            page_indices = parse_page_ranges(pages, len(doc))

            # Pass 1: gather raw blocks, tables, body font statistics, and margin-band frequencies.
            pass1_pages: list[tuple[int, float, float, list[TextBlock], list[TableBlock]]] = []
            failed_pages: set[int] = set()
            font_char_counts: Counter[float] = Counter()
            margin_pages: dict[tuple[str, str], set[int]] = defaultdict(set)

            for i in page_indices:
                try:
                    page = doc[i]
                    page_width = float(page.rect.width)
                    page_height = float(page.rect.height)
                    page_heights[i + 1] = page_height
                    page_tables = (
                        self._find_page_tables(page, i, warnings) if extract_tables else []
                    )
                    table_bboxes = [t.bbox for t in page_tables if t.bbox is not None]
                    page_dict = page.get_text("dict")
                    text_blocks = extract_text_blocks(
                        page_dict,
                        page_width,
                        preserve_inline_styles=preserve_inline_styles,
                    )

                    for blk in text_blocks:
                        if _bbox_overlaps_table(blk.bbox, table_bboxes):
                            continue
                        for ln in blk.lines:
                            for size, weight, _ in ln.char_weights:
                                if size > 0:
                                    font_char_counts[size] += weight
                        if strip_headers_footers and len(page_indices) >= 3:
                            cand = is_margin_candidate(blk, page_height)
                            if cand is not None:
                                band, _, norm_masked = cand
                                margin_pages[(band, norm_masked)].add(i)

                    pass1_pages.append((i, page_width, page_height, text_blocks, page_tables))
                except Exception as exc:
                    warnings.append(f"page {i + 1} extraction failed: {exc}")
                    failed_pages.add(i)
                    page_heights.setdefault(i + 1, 0.0)
                    pass1_pages.append((i, 0.0, 0.0, [], []))

            body_font_size = (
                max(font_char_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                if font_char_counts
                else 11.0
            )
            repeated_margin_keys = {
                key
                for key, pg_set in margin_pages.items()
                if len(pg_set) >= 0.5 * len(page_indices)
            }

            page1_sizes = sorted(
                {
                    blk.dom_size
                    for i, _, _, blks, _ in pass1_pages
                    if i == 0
                    for blk in blks
                    if blk.dom_size >= 1.20 * body_font_size
                },
                reverse=True,
            )
            top_title_state: dict[str, Any] = {
                "emitted_h1": False,
                "second_heading_size": page1_sizes[1] if len(page1_sizes) > 1 else 0.0,
            }

            seen_xrefs: set[int] = set()

            # Pass 2: strip headers/footers, reconstruct layout order, render Markdown & images.
            for i, page_width, page_height, text_blocks, page_tables in pass1_pages:
                if i in failed_pages:
                    pe, stats = self._empty_page_extraction(i)
                    page_extractions.append(pe)
                    all_stats.append(stats)
                    continue

                try:
                    table_bboxes = [t.bbox for t in page_tables if t.bbox is not None]
                    kept_blocks: list[TextBlock] = []
                    for blk in text_blocks:
                        if _bbox_overlaps_table(blk.bbox, table_bboxes):
                            continue
                        if strip_headers_footers and len(page_indices) >= 3:
                            cand = is_margin_candidate(blk, page_height)
                            if cand is not None:
                                band, norm_text, norm_masked = cand
                                if (
                                    (band, norm_masked) in repeated_margin_keys
                                    or is_standalone_page_number(norm_text)
                                ):
                                    continue
                        kept_blocks.append(blk)

                    layout_items: list[LayoutItem] = [
                        LayoutItem(
                            kind="text",
                            bbox=b.bbox,
                            line_count=len(b.lines),
                            payload=b,
                        )
                        for b in kept_blocks
                    ]
                    for tbl in page_tables:
                        layout_items.append(
                            LayoutItem(
                                kind="table",
                                bbox=tbl.bbox if tbl.bbox is not None else (0.0, 0.0, 0.0, 0.0),
                                line_count=max(len(tbl.rows), 1),
                                payload=tbl,
                            )
                        )

                    ordered_items, columns_detected = order_layout_items_xycut(
                        layout_items,
                        page_width,
                        page_height,
                    )

                    core_parts: list[str] = []
                    page_doc_blocks: list[DocumentBlock] = []
                    for item in ordered_items:
                        if item.kind == "text":
                            rendered, block_kind, heading_level = render_text_block_with_meta(
                                item.payload,
                                body_font_size,
                                i,
                                page_width,
                                page_height,
                                top_title_state,
                            )
                            if rendered:
                                core_parts.append(rendered)
                                page_doc_blocks.append(
                                    DocumentBlock(
                                        page=i + 1,
                                        kind=block_kind,
                                        text=rendered,
                                        bbox=item.bbox,
                                        level=heading_level,
                                        column=item.column,
                                    )
                                )
                        else:
                            tbl_md = markdown_table(item.payload.rows)
                            if tbl_md:
                                core_parts.append(tbl_md)
                                page_doc_blocks.append(
                                    DocumentBlock(
                                        page=i + 1,
                                        kind="table",
                                        text=tbl_md,
                                        bbox=item.payload.bbox,
                                        level=None,
                                        column=item.column,
                                    )
                                )

                    core_md = "\n\n".join(core_parts).strip()

                    page = doc[i]
                    page_assets, img_links, valid_img_count = self._extract_page_images(
                        doc,
                        page,
                        i,
                        pymupdf_mod,
                        image_mode=image_mode,
                        images_dir=resolved_images_dir,
                        seen_xrefs=seen_xrefs,
                        warnings=warnings,
                    )

                    for asset, img_link in zip(page_assets, img_links):
                        page_doc_blocks.append(
                            DocumentBlock(
                                page=i + 1,
                                kind="image",
                                text=img_link,
                                bbox=None,
                                level=None,
                                column=None,
                                metadata={
                                    "xref": asset.xref,
                                    "width": asset.width,
                                    "height": asset.height,
                                },
                            )
                        )

                    page_parts = [core_md] if core_md else []
                    page_parts.extend(img_links)
                    page_md = "\n\n".join(page_parts).strip()

                    stats = _compute_page_stats(
                        i + 1,
                        self.name,
                        core_md,
                        ocr_triggered=False,
                        table_count=len(page_tables),
                        image_count=valid_img_count if image_mode == "none" else len(page_assets),
                        columns_detected=columns_detected,
                    )
                    page_extractions.append(
                        PageExtraction(
                            page=i + 1,
                            markdown=page_md,
                            tables=page_tables,
                            images=page_assets,
                            stats=stats,
                            blocks=page_doc_blocks,
                        )
                    )
                    all_stats.append(stats)
                    all_table_blocks.extend(page_tables)
                    all_images.extend(page_assets)
                    all_blocks.extend(page_doc_blocks)
                except Exception as exc:
                    warnings.append(f"page {i + 1} extraction failed: {exc}")
                    pe, stats = self._empty_page_extraction(i)
                    page_extractions.append(pe)
                    all_stats.append(stats)

        doc_markdown = "\n\n".join(pe.markdown for pe in page_extractions if pe.markdown).strip()
        if doc_markdown:
            doc_markdown += "\n"

        return ExtractionResult(
            backend=self.name,
            markdown=doc_markdown,
            tables=[tb.rows for tb in all_table_blocks],
            metadata={
                "pages": len(page_indices),
                "body_font_size": body_font_size,
                "page_numbers": [i + 1 for i in page_indices],
                "page_heights": page_heights,
            },
            warnings=warnings,
            table_blocks=all_table_blocks,
            pages=page_extractions,
            images=all_images,
            page_stats=all_stats,
            blocks=all_blocks,
        )
