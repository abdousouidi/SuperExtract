"""pdfplumber backend (bordered and booktabs table extraction)."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from . import _clean_table_rows, _compute_page_stats
from .base import BBox, BaseBackend, ExtractionResult, PageExtraction, PageStats, TableBlock
from ..normalize import markdown_table
from ..utils.pages import parse_page_ranges

_BOOKTABS_SETTINGS = {
    "vertical_strategy": "text",
    "horizontal_strategy": "lines",
}


def _is_valid_borderless_table(rows: list[list[str]]) -> bool:
    """Filter out spurious prose grids produced by borderless table heuristics."""
    if len(rows) < 2:
        return False
    col_count = max((len(r) for r in rows), default=0)
    if col_count < 2:
        return False
    total_cells = sum(len(r) for r in rows)
    if total_cells == 0:
        return False
    non_empty_lengths = [len(c) for row in rows for c in row if c]
    if len(non_empty_lengths) / total_cells < 0.4:
        return False
    if statistics.median(non_empty_lengths) > 80:
        return False
    return True


def _make_table_exclusion_filter(bboxes: list[BBox]):
    """Return a ``pdfplumber.Page.filter`` predicate excluding objects inside ``bboxes``."""

    def _keep(obj: dict[str, Any]) -> bool:
        if not all(k in obj for k in ("x0", "x1", "top", "bottom")):
            return True
        cx = (float(obj["x0"]) + float(obj["x1"])) / 2.0
        cy = (float(obj["top"]) + float(obj["bottom"])) / 2.0
        return not any(
            tx0 <= cx <= tx1 and ty0 <= cy <= ty1 for tx0, ty0, tx1, ty1 in bboxes
        )

    return _keep


class PdfPlumberBackend(BaseBackend):
    """PDF extraction backend backed by ``pdfplumber``."""

    name = "pdfplumber"

    def available(self) -> bool:
        try:
            import pdfplumber  # noqa: F401

            return True
        except Exception:
            return False

    def _extract_page_tables(
        self, page: Any, page_idx: int, warnings: list[str]
    ) -> list[TableBlock]:
        """Extract bordered tables, falling back to filtered booktabs heuristics."""
        try:
            raw_tables = page.find_tables() or []
            used_fallback = False
            if not raw_tables:
                raw_tables = page.find_tables(table_settings=_BOOKTABS_SETTINGS) or []
                used_fallback = True
        except Exception as exc:
            warnings.append(f"page {page_idx + 1} table extraction failed: {exc}")
            return []

        blocks: list[TableBlock] = []
        for tbl in raw_tables:
            clean_rows = _clean_table_rows(tbl.extract())
            if not clean_rows or not any(cell for row in clean_rows for cell in row):
                continue
            if used_fallback and not _is_valid_borderless_table(clean_rows):
                continue
            bbox = tuple(float(v) for v in tbl.bbox) if getattr(tbl, "bbox", None) else None
            blocks.append(
                TableBlock(
                    page=page_idx + 1,
                    rows=clean_rows,
                    bbox=bbox,
                    source_backend=self.name,
                )
            )
        return blocks

    def extract(
        self,
        path: str | Path,
        pages: str | None = None,
        *,
        password: str | None = None,
    ) -> ExtractionResult:
        import pdfplumber

        warnings: list[str] = []
        all_table_blocks: list[TableBlock] = []
        page_extractions: list[PageExtraction] = []
        all_stats: list[PageStats] = []

        with pdfplumber.open(str(path), password=password) as pdf:
            page_indices = parse_page_ranges(pages, len(pdf.pages))
            for i in page_indices:
                page = pdf.pages[i]
                page_tables = self._extract_page_tables(page, i, warnings)
                table_bboxes = [t.bbox for t in page_tables if t.bbox is not None]

                filtered_page = (
                    page.filter(_make_table_exclusion_filter(table_bboxes))
                    if table_bboxes
                    else page
                )
                prose = (filtered_page.extract_text() or "").strip()

                parts: list[str] = []
                if prose:
                    parts.append(prose)
                for tb in page_tables:
                    md_tbl = markdown_table(tb.rows)
                    if md_tbl:
                        parts.append(md_tbl)
                page_md = "\n\n".join(parts).strip()

                stats = _compute_page_stats(
                    i + 1,
                    self.name,
                    page_md,
                    ocr_triggered=False,
                    table_count=len(page_tables),
                )
                page_extractions.append(
                    PageExtraction(
                        page=i + 1,
                        markdown=page_md,
                        tables=page_tables,
                        stats=stats,
                    )
                )
                all_stats.append(stats)
                all_table_blocks.extend(page_tables)

        doc_markdown = "\n\n".join(pe.markdown for pe in page_extractions if pe.markdown).strip()
        if doc_markdown:
            doc_markdown += "\n"

        return ExtractionResult(
            backend=self.name,
            markdown=doc_markdown,
            tables=[tb.rows for tb in all_table_blocks],
            metadata={
                "pages": len(page_indices),
                "page_numbers": [i + 1 for i in page_indices],
            },
            warnings=warnings,
            table_blocks=all_table_blocks,
            pages=page_extractions,
            page_stats=all_stats,
        )
