"""Deterministic synthetic scientific PDF benchmark corpus generator."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
import pymupdf

_FIXED_META = {
    "creationDate": "D:20260101000000Z",
    "modDate": "D:20260101000000Z",
    "producer": "SuperExtract Synthetic Benchmark Generator",
    "creator": "SuperExtract",
}

_UNICODE_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]

_PIL_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]

_PIL_REGULAR_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def _find_first_existing(paths: list[str]) -> str | None:
    for p in paths:
        if Path(p).exists():
            return p
    return None


def _load_pil_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = _PIL_FONT_CANDIDATES if bold else _PIL_REGULAR_CANDIDATES
    font_path = _find_first_existing(candidates)
    if font_path:
        try:
            return ImageFont.truetype(font_path, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class _PDFWriter:
    """Helper for deterministic PDF layout with Unicode and bold heading support."""

    def __init__(self, width: float = 612.0, height: float = 792.0) -> None:
        self.width = width
        self.height = height
        self.doc = pymupdf.open()
        self.unicode_font_path = _find_first_existing(_UNICODE_FONT_CANDIDATES)
        self._measure_font = (
            pymupdf.Font(fontfile=self.unicode_font_path)
            if self.unicode_font_path
            else pymupdf.Font("helv")
        )
        self._bold_measure_font = pymupdf.Font("hebo")
        self._pages_created = 0

    def new_page(self) -> pymupdf.Page:
        self._pages_created += 1
        return self.doc.new_page(width=self.width, height=self.height)

    def _insert_text(
        self,
        page: pymupdf.Page,
        x: float,
        y: float,
        text: str,
        fontsize: float,
        bold: bool = False,
        color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        is_ascii = text.isascii()
        if bold and is_ascii:
            page.insert_text(
                (x, y),
                text,
                fontname="hebo",
                fontsize=fontsize,
                color=color,
            )
            return

        if self.unicode_font_path:
            page.insert_text(
                (x, y),
                text,
                fontfile=self.unicode_font_path,
                fontname="unifont",
                fontsize=fontsize,
                color=color,
            )
            return

        page.insert_text(
            (x, y),
            text,
            fontname="hebo" if bold else "helv",
            fontsize=fontsize,
            color=color,
        )

    def text_width(self, text: str, fontsize: float, bold: bool = False) -> float:
        font = self._bold_measure_font if (bold and text.isascii()) else self._measure_font
        return float(font.text_length(text, fontsize=fontsize))

    def draw_heading(
        self,
        page: pymupdf.Page,
        x: float,
        y: float,
        max_width: float,
        text: str,
        level: int,
    ) -> float:
        size_map = {1: 20.0, 2: 14.5, 3: 12.0}
        fontsize = size_map.get(level, 11.5)
        return self.draw_paragraph(
            page,
            x,
            y,
            max_width,
            text,
            fontsize=fontsize,
            bold=True,
            line_factor=1.3,
            after_gap=8.0,
        )

    def draw_paragraph(
        self,
        page: pymupdf.Page,
        x: float,
        y: float,
        max_width: float,
        text: str,
        fontsize: float = 10.5,
        bold: bool = False,
        line_factor: float = 1.4,
        after_gap: float = 8.0,
        color: tuple[float, float, float] = (0.0, 0.0, 0.0),
        protected_phrases: list[str] | None = None,
    ) -> float:
        lines = self._wrap_text(
            text,
            max_width=max_width,
            fontsize=fontsize,
            bold=bold,
            protected_phrases=protected_phrases or [],
        )
        cur_y = y
        step = fontsize * line_factor
        for line in lines:
            self._insert_text(page, x, cur_y, line, fontsize=fontsize, bold=bold, color=color)
            cur_y += step
        return cur_y + after_gap

    def draw_explicit_lines(
        self,
        page: pymupdf.Page,
        x: float,
        y: float,
        lines: list[str],
        fontsize: float = 10.5,
        bold: bool = False,
        line_factor: float = 1.4,
        after_gap: float = 8.0,
    ) -> float:
        cur_y = y
        step = fontsize * line_factor
        for line in lines:
            self._insert_text(page, x, cur_y, line, fontsize=fontsize, bold=bold)
            cur_y += step
        return cur_y + after_gap

    def _wrap_text(
        self,
        text: str,
        max_width: float,
        fontsize: float,
        bold: bool,
        protected_phrases: list[str],
    ) -> list[str]:
        # Tokenize while keeping protected multi-word phrases atomic so line wrapping
        # cannot split negative controls like "1,000 kg" or "4,500,000 samples".
        placeholder_map: dict[str, str] = {}
        encoded = text
        for idx, phrase in enumerate(protected_phrases):
            token = f"__PHRASE_{idx}__"
            if phrase in encoded:
                encoded = encoded.replace(phrase, token)
                placeholder_map[token] = phrase

        words = encoded.split()
        lines: list[str] = []
        current: list[str] = []
        for raw_word in words:
            word = placeholder_map.get(raw_word, raw_word)
            for k, v in placeholder_map.items():
                if k in word:
                    word = word.replace(k, v)
            candidate = " ".join(current + [word]) if current else word
            if current and self.text_width(candidate, fontsize=fontsize, bold=bold) > max_width:
                lines.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            lines.append(" ".join(current))
        return lines

    def save(self, path: Path, title: str) -> None:
        meta = dict(_FIXED_META)
        meta["title"] = title
        self.doc.set_metadata(meta)
        self.doc.save(str(path), garbage=0, deflate=True)
        self.doc.close()


def _write_doc_pair(out_dir: Path, stem: str, gt: dict[str, Any]) -> None:
    gt_path = out_dir / f"{stem}.gt.json"
    gt_path.write_text(json.dumps(gt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _build_01_single_col_si(out_dir: Path) -> dict[str, Any]:
    stem = "01_single_col_si"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    neg_controls = [
        "1,000 kg",
        "4,500,000 samples",
        "1st",
        "20th",
        "Section 2A",
        "100TFLOPs",
        "4K video",
        "2020s",
        "H2O",
    ]

    h1 = "Metrology Characterization of Thin-Film Microresonators"
    h2_1 = "1.1 Sample Fabrication and Geometry"
    p1_lines = [
        "Substrate thickness was measured at 12.5 µm across the central wafer region.",
        "Under controlled oscillation, the cantilever achieved 9.81 m/s² reference acceleration.",
        "Thermal annealing was held at 300 K inside a dry nitrogen chamber at 25 °C ambient.",
        "In the 1st calibration run and 20th verification trial, batch mass was 1,000 kg.",
        "Automated telemetry archived 4,500,000 samples during continuous fatigue monitoring.",
    ]

    h2_2 = "1.2 Electrical and Acoustic Response"
    h3_1 = "1.2.1 Impedance and Resonance Bandwidth"
    p2_lines = [
        "Series resistance settled at 4.7 kΩ while the primary harmonic peaked at 100 MHz.",
        "Buffer electrolyte concentration was fixed at 50 mg/L prior to wet etching.",
        "Diagnostics in Section 2A logged 100TFLOPs compute alongside 4K video from the 2020s.",
    ]

    h2_3 = "1.3 Atomic Layer Surface Roughness"
    h3_2 = "1.3.1 X-Ray Reflectometry Summary"
    p3_lines = [
        "Interplanar spacing measured 10 Å using grazing-incidence diffraction.",
        "Final substrate rinsing relied on deionized H2O without surfactant additives.",
    ]

    # Page 1
    page1 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page1, 64.0, y, 484.0, h1, level=1)
    y = writer.draw_heading(page1, 64.0, y + 6.0, 484.0, h2_1, level=2)
    writer.draw_explicit_lines(page1, 64.0, y + 4.0, p1_lines)

    # Page 2
    page2 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page2, 64.0, y, 484.0, h2_2, level=2)
    y = writer.draw_heading(page2, 64.0, y + 4.0, 484.0, h3_1, level=3)
    writer.draw_explicit_lines(page2, 64.0, y + 4.0, p2_lines)

    # Page 3
    page3 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page3, 64.0, y, 484.0, h2_3, level=2)
    y = writer.draw_heading(page3, 64.0, y + 4.0, 484.0, h3_2, level=3)
    writer.draw_explicit_lines(page3, 64.0, y + 4.0, p3_lines)

    writer.save(pdf_path, title=h1)

    headings = [
        [1, h1],
        [2, h2_1],
        [2, h2_2],
        [3, h3_1],
        [2, h2_3],
        [3, h3_2],
    ]
    ref_parts = [h1, h2_1, *p1_lines, h2_2, h3_1, *p2_lines, h2_3, h3_2, *p3_lines]
    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 3,
        "reference_text": "\n".join(ref_parts),
        "ordered_anchors": [
            "Metrology Characterization of Thin-Film Microresonators",
            "1.1 Sample Fabrication and Geometry",
            "12.5 µm across the central wafer region",
            "1.2 Electrical and Acoustic Response",
            "1.2.1 Impedance and Resonance Bandwidth",
            "1.3 Atomic Layer Surface Roughness",
            "deionized H2O without surfactant additives",
        ],
        "headings": headings,
        "tables": [],
        "si_quantities": [
            {"value": 12.5, "unit": "µm"},
            {"value": 9.81, "unit": "m/s²"},
            {"value": 300.0, "unit": "K"},
            {"value": 25.0, "unit": "°C"},
            {"value": 1000.0, "unit": "kg"},
            {"value": 4.7, "unit": "kΩ"},
            {"value": 100.0, "unit": "MHz"},
            {"value": 50.0, "unit": "mg/L"},
            {"value": 10.0, "unit": "Å"},
        ],
        "negative_controls": neg_controls,
        "expected_headers_footers": [],
        "scanned_pages": [],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _build_02_two_column_paper(out_dir: Path) -> dict[str, Any]:
    stem = "02_two_column_paper"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    running_header = "Journal of Scientific Extraction — 2026"
    left_x, right_x = 54.0, 318.0
    col_w = 240.0

    title = "Layout-Aware Column Segmentation in Dense Scientific Manuscripts"
    abs_heading = "Abstract"
    abs_body = (
        "Two-column typesetting frequently misleads naive extraction pipelines into "
        "interleaving horizontally adjacent lines across central column gutters."
    )

    p1_l_head = "1. Introduction"
    p1_l_body = (
        "LEFT_ANCHOR_1 begins the primary narrative column on page one with deterministic "
        "spatial separation from the adjacent column. LEFT_ANCHOR_2 concludes the left "
        "column exposition before reading order transitions rightward."
    )
    p1_r_head = "2. Related Work"
    p1_r_body = (
        "RIGHT_ANCHOR_1 opens the second column on page one after the full-width abstract "
        "banner and left column finish. RIGHT_ANCHOR_2 summarizes baseline text-stream "
        "extractors that fail when gutter gaps shrink below standard margins."
    )

    p2_l_head = "3. Column Topology Algorithm"
    p2_l_body = (
        "LEFT_ANCHOR_3 details recursive XY-cut projection profiles computed in 15.4 ms per "
        "page without requiring neural layout models."
    )
    p2_r_head = "4. Empirical Ablation"
    p2_r_body = (
        "RIGHT_ANCHOR_3 demonstrates how stripping repeating running headers restores "
        "clean reading flow across multi-page IEEE proceedings."
    )

    p3_l_head = "5. Error Analysis"
    p3_l_body = (
        "LEFT_ANCHOR_4 examines residual boundary edge cases near inline figure captions "
        "and narrow multi-panel legends."
    )
    p3_r_head = "6. Conclusion"
    p3_r_body = (
        "RIGHT_ANCHOR_4 closes the benchmark manuscript and confirms consistent column "
        "ordering across all three pages."
    )

    def _add_chrome(page: pymupdf.Page, page_num: int) -> None:
        writer._insert_text(page, 54.0, 32.0, running_header, fontsize=8.5, color=(0.4, 0.4, 0.4))
        writer._insert_text(page, 302.0, 764.0, str(page_num), fontsize=8.5, color=(0.4, 0.4, 0.4))

    # Page 1: Full-width Title + Abstract, then 2 columns
    page1 = writer.new_page()
    _add_chrome(page1, 1)
    y = 66.0
    y = writer.draw_heading(page1, 54.0, y, 504.0, title, level=1)
    y = writer.draw_heading(page1, 54.0, y + 4.0, 504.0, abs_heading, level=2)
    y = writer.draw_paragraph(page1, 54.0, y, 504.0, abs_body, fontsize=10.0)
    col_top = y + 12.0

    yl = writer.draw_heading(page1, left_x, col_top, col_w, p1_l_head, level=2)
    writer.draw_paragraph(page1, left_x, yl, col_w, p1_l_body, fontsize=10.0)

    yr = writer.draw_heading(page1, right_x, col_top, col_w, p1_r_head, level=2)
    writer.draw_paragraph(page1, right_x, yr, col_w, p1_r_body, fontsize=10.0)

    # Page 2: 2 columns
    page2 = writer.new_page()
    _add_chrome(page2, 2)
    yl = writer.draw_heading(page2, left_x, 66.0, col_w, p2_l_head, level=2)
    writer.draw_paragraph(page2, left_x, yl, col_w, p2_l_body, fontsize=10.0)

    yr = writer.draw_heading(page2, right_x, 66.0, col_w, p2_r_head, level=2)
    writer.draw_paragraph(page2, right_x, yr, col_w, p2_r_body, fontsize=10.0)

    # Page 3: 2 columns
    page3 = writer.new_page()
    _add_chrome(page3, 3)
    yl = writer.draw_heading(page3, left_x, 66.0, col_w, p3_l_head, level=2)
    writer.draw_paragraph(page3, left_x, yl, col_w, p3_l_body, fontsize=10.0)

    yr = writer.draw_heading(page3, right_x, 66.0, col_w, p3_r_head, level=2)
    writer.draw_paragraph(page3, right_x, yr, col_w, p3_r_body, fontsize=10.0)

    writer.save(pdf_path, title=title)

    headings = [
        [1, title],
        [2, abs_heading],
        [2, p1_l_head],
        [2, p1_r_head],
        [2, p2_l_head],
        [2, p2_r_head],
        [2, p3_l_head],
        [2, p3_r_head],
    ]
    ref_parts = [
        title,
        abs_heading,
        abs_body,
        p1_l_head,
        p1_l_body,
        p1_r_head,
        p1_r_body,
        p2_l_head,
        p2_l_body,
        p2_r_head,
        p2_r_body,
        p3_l_head,
        p3_l_body,
        p3_r_head,
        p3_r_body,
    ]
    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 3,
        "reference_text": "\n".join(ref_parts),
        "ordered_anchors": [
            "Layout-Aware Column Segmentation",
            "Abstract",
            "LEFT_ANCHOR_1",
            "LEFT_ANCHOR_2",
            "RIGHT_ANCHOR_1",
            "RIGHT_ANCHOR_2",
            "LEFT_ANCHOR_3",
            "RIGHT_ANCHOR_3",
            "LEFT_ANCHOR_4",
            "RIGHT_ANCHOR_4",
        ],
        "headings": headings,
        "tables": [],
        "si_quantities": [{"value": 15.4, "unit": "ms"}],
        "negative_controls": [],
        "expected_headers_footers": [running_header],
        "scanned_pages": [],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _draw_table(
    writer: _PDFWriter,
    page: pymupdf.Page,
    x0: float,
    y0: float,
    col_widths: list[float],
    row_height: float,
    rows: list[list[str]],
    bordered: bool,
) -> float:
    total_w = sum(col_widths)
    n_rows = len(rows)
    total_h = n_rows * row_height

    # Draw cell text
    for r_idx, row in enumerate(rows):
        cur_x = x0
        baseline_y = y0 + r_idx * row_height + row_height * 0.68
        is_header = r_idx == 0
        for c_idx, cell in enumerate(row):
            writer._insert_text(
                page,
                cur_x + 8.0,
                baseline_y,
                cell,
                fontsize=9.5,
                bold=is_header,
            )
            cur_x += col_widths[c_idx]

    if bordered:
        # Full horizontal + vertical grid lines
        for r_idx in range(n_rows + 1):
            ry = y0 + r_idx * row_height
            page.draw_line((x0, ry), (x0 + total_w, ry), color=(0.15, 0.15, 0.15), width=0.8)
        cur_x = x0
        for cw in col_widths:
            page.draw_line((cur_x, y0), (cur_x, y0 + total_h), color=(0.15, 0.15, 0.15), width=0.8)
            cur_x += cw
        page.draw_line((cur_x, y0), (cur_x, y0 + total_h), color=(0.15, 0.15, 0.15), width=0.8)
    else:
        # LaTeX booktabs style: toprule, midrule, bottomrule ONLY (zero vertical lines)
        page.draw_line((x0, y0), (x0 + total_w, y0), color=(0.0, 0.0, 0.0), width=1.6)
        mid_y = y0 + row_height
        page.draw_line((x0, mid_y), (x0 + total_w, mid_y), color=(0.0, 0.0, 0.0), width=0.8)
        bot_y = y0 + total_h
        page.draw_line((x0, bot_y), (x0 + total_w, bot_y), color=(0.0, 0.0, 0.0), width=1.6)

    return y0 + total_h + 14.0


def _build_03_tables_bordered_and_booktabs(out_dir: Path) -> dict[str, Any]:
    stem = "03_tables_bordered_and_booktabs"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    h1 = "Experimental Material Properties"
    h2_1 = "1. Tensile Specimen Measurements"
    p1_intro = "Table 1 summarizes specimens conditioned at constant laboratory humidity prior to tensile loading."
    table1 = [
        ["Specimen", "Modulus (GPa)", "Thickness (mm)", "Temp (°C)"],
        ["Alloy-A1", "71.5", "1.20", "22.0"],
        ["Alloy-B2", "114.0", "0.85", "25.0"],
        ["Polymer-C3", "3.4", "2.50", "23.5"],
    ]

    h2_2 = "2. Thermal Conductivity Calibration"
    p2_intro = "Table 2 uses LaTeX booktabs rules separating header and body rows without vertical dividers."
    table2 = [
        ["Material", "Conductivity (W/mK)", "Density (g/cm³)", "Peak Freq (MHz)"],
        ["Copper-OFHC", "398.0", "8.96", "12.5"],
        ["Silicon-Mono", "148.0", "2.33", "45.0"],
        ["Alumina-99", "30.5", "3.95", "88.2"],
    ]

    # Page 1: Bordered table
    page1 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page1, 64.0, y, 484.0, h1, level=1)
    y = writer.draw_heading(page1, 64.0, y + 4.0, 484.0, h2_1, level=2)
    y = writer.draw_paragraph(page1, 64.0, y, 484.0, p1_intro)
    _draw_table(
        writer,
        page1,
        x0=64.0,
        y0=y + 4.0,
        col_widths=[125.0, 125.0, 125.0, 105.0],
        row_height=26.0,
        rows=table1,
        bordered=True,
    )

    # Page 2: Booktabs borderless table
    page2 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page2, 64.0, y, 484.0, h2_2, level=2)
    y = writer.draw_paragraph(page2, 64.0, y, 484.0, p2_intro)
    _draw_table(
        writer,
        page2,
        x0=64.0,
        y0=y + 4.0,
        col_widths=[120.0, 145.0, 115.0, 110.0],
        row_height=26.0,
        rows=table2,
        bordered=False,
    )

    writer.save(pdf_path, title=h1)

    flat_t1 = "\n".join(" ".join(r) for r in table1)
    flat_t2 = "\n".join(" ".join(r) for r in table2)
    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 2,
        "reference_text": "\n".join([h1, h2_1, p1_intro, flat_t1, h2_2, p2_intro, flat_t2]),
        "ordered_anchors": [
            "Experimental Material Properties",
            "Alloy-A1",
            "Polymer-C3",
            "2. Thermal Conductivity Calibration",
            "Copper-OFHC",
            "Alumina-99",
        ],
        "headings": [
            [1, h1],
            [2, h2_1],
            [2, h2_2],
        ],
        "tables": [table1, table2],
        "si_quantities": [
            {"value": 71.5, "unit": "GPa"},
            {"value": 1.20, "unit": "mm"},
            {"value": 22.0, "unit": "°C"},
            {"value": 114.0, "unit": "GPa"},
            {"value": 0.85, "unit": "mm"},
            {"value": 25.0, "unit": "°C"},
            {"value": 3.4, "unit": "GPa"},
            {"value": 2.50, "unit": "mm"},
            {"value": 23.5, "unit": "°C"},
            {"value": 398.0, "unit": "W/mK"},
            {"value": 8.96, "unit": "g/cm³"},
            {"value": 12.5, "unit": "MHz"},
            {"value": 148.0, "unit": "W/mK"},
            {"value": 2.33, "unit": "g/cm³"},
            {"value": 45.0, "unit": "MHz"},
            {"value": 30.5, "unit": "W/mK"},
            {"value": 3.95, "unit": "g/cm³"},
            {"value": 88.2, "unit": "MHz"},
        ],
        "negative_controls": [],
        "expected_headers_footers": [],
        "scanned_pages": [],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _build_04_mixed_native_and_scanned(out_dir: Path) -> dict[str, Any]:
    stem = "04_mixed_native_and_scanned"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    h1 = "Hybrid Digital and Optical Telemetry Report"
    p1_text = (
        "NATIVE_PAGE_1_ANCHOR: Native vector instrumentation recorded compressive yield "
        "stress at 42.5 MPa under standard loading."
    )

    # Page 1: Native vector text
    page1 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page1, 64.0, y, 484.0, h1, level=1)
    writer.draw_paragraph(
        page1,
        64.0,
        y + 4.0,
        484.0,
        p1_text,
        protected_phrases=["42.5 MPa"],
    )

    # Page 2: 250 DPI rasterized PIL image ONLY (zero PDF text objects)
    dpi = 250
    px_w = int(round(612.0 / 72.0 * dpi))  # 2125
    px_h = int(round(792.0 / 72.0 * dpi))  # 2750
    img = Image.new("RGB", (px_w, px_h), "white")
    draw = ImageDraw.Draw(img)
    font_h = _load_pil_font(74, bold=True)
    font_b = _load_pil_font(54, bold=False)

    scanned_lines = [
        "SCANNED PAGE TWO",
        "Applied anode voltage reached 15.0 kV.",
        "Optical emission wavelength peaked at 300 nm.",
    ]
    draw.text((220, 260), scanned_lines[0], fill="black", font=font_h)
    draw.text((220, 440), scanned_lines[1], fill="black", font=font_b)
    draw.text((220, 545), scanned_lines[2], fill="black", font=font_b)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    page2 = writer.new_page()
    page2.insert_image(pymupdf.Rect(0.0, 0.0, 612.0, 792.0), stream=buf.getvalue())

    writer.save(pdf_path, title=h1)

    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 2,
        "reference_text": "\n".join([h1, p1_text, *scanned_lines]),
        "ordered_anchors": [
            "Hybrid Digital and Optical Telemetry Report",
            "NATIVE_PAGE_1_ANCHOR",
            "SCANNED PAGE TWO",
            "15.0 kV",
            "300 nm",
        ],
        "headings": [[1, h1]],
        "tables": [],
        "si_quantities": [
            {"value": 42.5, "unit": "MPa"},
            {"value": 15.0, "unit": "kV"},
            {"value": 300.0, "unit": "nm"},
        ],
        "negative_controls": [],
        "expected_headers_footers": [],
        "scanned_pages": [2],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _build_05_european_decimal_datasheet(out_dir: Path) -> dict[str, Any]:
    stem = "05_european_decimal_datasheet"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    h1 = "European Metrology Calibration Datasheet"
    h2 = "1. Reference Calibration Measurements"
    prose = (
        "Optical slit width was calibrated at 1,25 m baseline span with stage repeatability "
        "of 0,05 µm. Local gravitational acceleration measured 9,81 m/s² at a controlled lab "
        "temperature of 23,5 °C."
    )
    table = [
        ["Parameter", "Measured Value", "Unit"],
        ["Baseline Length", "1,25", "m"],
        ["Actuator Step", "0,05", "µm"],
    ]

    page1 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page1, 64.0, y, 484.0, h1, level=1)
    y = writer.draw_heading(page1, 64.0, y + 6.0, 484.0, h2, level=2)
    y = writer.draw_paragraph(
        page1,
        64.0,
        y,
        484.0,
        prose,
        protected_phrases=["1,25 m", "0,05 µm", "9,81 m/s²", "23,5 °C"],
    )
    _draw_table(
        writer,
        page1,
        x0=64.0,
        y0=y + 10.0,
        col_widths=[190.0, 150.0, 120.0],
        row_height=26.0,
        rows=table,
        bordered=True,
    )

    writer.save(pdf_path, title=h1)

    flat_table = "\n".join(" ".join(r) for r in table)
    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 1,
        "reference_text": "\n".join([h1, h2, prose, flat_table]),
        "ordered_anchors": [
            "European Metrology Calibration Datasheet",
            "1. Reference Calibration Measurements",
            "Baseline Length",
            "Actuator Step",
        ],
        "headings": [[1, h1], [2, h2]],
        "tables": [table],
        "si_quantities": [
            {"value": 1.25, "unit": "m"},
            {"value": 0.05, "unit": "µm"},
            {"value": 9.81, "unit": "m/s²"},
            {"value": 23.5, "unit": "°C"},
            {"value": 1.25, "unit": "m"},
            {"value": 0.05, "unit": "µm"},
        ],
        "negative_controls": [],
        "expected_headers_footers": [],
        "scanned_pages": [],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _make_logo_png_bytes() -> bytes:
    img = Image.new("RGB", (64, 64), (240, 244, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([4, 4, 59, 59], outline=(20, 70, 150), width=4)
    draw.ellipse([16, 16, 48, 48], fill=(35, 110, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_rgb_chart_png_bytes() -> bytes:
    img = Image.new("RGB", (400, 240), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 20, 380, 200], outline=(40, 40, 40), width=2)
    heights = [60, 110, 145, 95, 130]
    for i, h in enumerate(heights):
        x0 = 65 + i * 60
        draw.rectangle([x0, 200 - h, x0 + 38, 199], fill=(40, 120, 210))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_cmyk_jpeg_bytes() -> bytes:
    img = Image.new("CMYK", (400, 240), (15, 5, 0, 5))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 24, 376, 216], outline=(0, 0, 0, 220), width=3)
    draw.rectangle([50, 50, 190, 190], fill=(180, 30, 0, 10))
    draw.rectangle([210, 60, 350, 180], fill=(0, 170, 140, 15))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _build_06_figures_rgb_cmyk(out_dir: Path) -> dict[str, Any]:
    stem = "06_figures_rgb_cmyk"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    h1 = "Multi-Modal Optical and CMYK Imaging Figures"
    h2_1 = "1. Transmission Spectrum Figure"
    p1_caption = "Figure 1 displays an embedded RGB bar chart sampled at 550 nm center wavelength."
    h2_2 = "2. Print-Space CMYK Density Figure"
    p2_caption = "Figure 2 embeds a 4-channel CMYK JPEG target calibrated for 200 Pa ink transfer."

    logo_bytes = _make_logo_png_bytes()
    rgb_bytes = _make_rgb_chart_png_bytes()
    cmyk_bytes = _make_cmyk_jpeg_bytes()

    # Page 1: Logo (creates shared xref) + RGB chart PNG
    page1 = writer.new_page()
    xref_logo = page1.insert_image(pymupdf.Rect(500.0, 36.0, 548.0, 84.0), stream=logo_bytes)
    y = 72.0
    y = writer.draw_heading(page1, 64.0, y, 420.0, h1, level=1)
    y = writer.draw_heading(page1, 64.0, y + 6.0, 484.0, h2_1, level=2)
    y = writer.draw_paragraph(page1, 64.0, y, 484.0, p1_caption)
    page1.insert_image(pymupdf.Rect(64.0, y + 10.0, 464.0, y + 250.0), stream=rgb_bytes)

    # Page 2: Same logo shared by xref + CMYK JPEG
    page2 = writer.new_page()
    page2.insert_image(pymupdf.Rect(500.0, 36.0, 548.0, 84.0), xref=xref_logo)
    y = 72.0
    y = writer.draw_heading(page2, 64.0, y, 420.0, h2_2, level=2)
    y = writer.draw_paragraph(page2, 64.0, y, 484.0, p2_caption)
    page2.insert_image(pymupdf.Rect(64.0, y + 10.0, 464.0, y + 250.0), stream=cmyk_bytes)

    writer.save(pdf_path, title=h1)

    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 2,
        "reference_text": "\n".join([h1, h2_1, p1_caption, h2_2, p2_caption]),
        "ordered_anchors": [
            "Multi-Modal Optical and CMYK Imaging Figures",
            "1. Transmission Spectrum Figure",
            "550 nm center wavelength",
            "2. Print-Space CMYK Density Figure",
            "4-channel CMYK JPEG",
        ],
        "headings": [[1, h1], [2, h2_1], [2, h2_2]],
        "tables": [],
        "si_quantities": [
            {"value": 550.0, "unit": "nm"},
            {"value": 200.0, "unit": "Pa"},
        ],
        "negative_controls": [],
        "expected_headers_footers": [],
        "scanned_pages": [],
        "expected_shared_logo_xref": xref_logo,
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _draw_span_line(
    writer: _PDFWriter,
    page: pymupdf.Page,
    x: float,
    y: float,
    spans: list[tuple[str, float, float]],
    line_advance: float = 15.5,
) -> float:
    """Draw a horizontal line composed of ``(text, fontsize, y_offset)`` spans."""
    cur_x = x
    for text, fontsize, y_offset in spans:
        writer._insert_text(page, cur_x, y + y_offset, text, fontsize=fontsize, bold=False)
        cur_x += writer.text_width(text, fontsize=fontsize, bold=False)
    return y + line_advance


def _build_07_noisy_encoding_and_scripts(out_dir: Path) -> dict[str, Any]:
    stem = "07_noisy_encoding_and_scripts"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    h1 = "Legacy Font Artifacts and Metrological Script Recovery"
    h2_1 = "1. Subscript, Superscript, and Compatibility Symbols"
    h2_2 = "2. Header-Unit Metrology Table"

    neg_controls = ["1st", "20th", "1,000 kg", "Section 2A", "100TFLOPs"]

    # Raw legacy compatibility & unspaced/caret/uncertainty/range strings drawn in PDF
    raw_line_3 = (
        "Sensor resistance measured 4.7 k\u2126 at \u22125.2 \u2103 "
        "with 10 \u212B roughness and 3.3V bias."
    )
    raw_line_4 = (
        "Optical \uFB01lter \uFB02ow calibrated at 500um, "
        "9.81 +/- 0.02 m/s^2, and 10\u201320 \u00B0C."
    )
    neg_line = "In the 1st and 20th trials, 1,000 kg payloads ran 100TFLOPs in Section 2A."

    # Clean canonical reference lines
    ref_line_1 = "Carrier flux reached 1.5 × 10⁻³ m across a 25 m² detector."
    ref_line_2 = "Exhaust gas contained CO₂ and H₂O vapor."
    ref_line_3 = "Sensor resistance measured 4.7 kΩ at -5.2 °C with 10 Å roughness and 3.3 V bias."
    ref_line_4 = "Optical filter flow calibrated at 500 µm, 9.81 ± 0.02 m/s², and 10–20 °C."

    table = [
        ["Sample", "Thickness (µm)", "Temp (°C)"],
        ["Film-A", "12.5", "25.0"],
        ["Film-B", "40.0", "85.0"],
    ]

    # Page 1: Genuine baseline-shifted superscripts/subscripts + legacy compatibility codepoints
    page1 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page1, 64.0, y, 484.0, h1, level=1)
    y = writer.draw_heading(page1, 64.0, y + 6.0, 484.0, h2_1, level=2)
    y += 4.0

    y = _draw_span_line(
        writer,
        page1,
        64.0,
        y,
        [
            ("Carrier flux reached 1.5 × 10", 10.5, 0.0),
            ("-3", 7.0, -3.8),
            (" m across a 25 m", 10.5, 0.0),
            ("2", 7.0, -3.8),
            (" detector.", 10.5, 0.0),
        ],
    )
    y = _draw_span_line(
        writer,
        page1,
        64.0,
        y,
        [
            ("Exhaust gas contained CO", 10.5, 0.0),
            ("2", 7.0, 2.6),
            (" and H", 10.5, 0.0),
            ("2", 7.0, 2.6),
            ("O vapor.", 10.5, 0.0),
        ],
    )
    y = writer.draw_explicit_lines(
        page1,
        64.0,
        y + 6.0,
        [raw_line_3, raw_line_4],
        fontsize=10.5,
        after_gap=10.0,
    )
    writer.draw_explicit_lines(page1, 64.0, y, [neg_line], fontsize=10.5)

    # Page 2: Bordered table with units ONLY in column headers
    page2 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page2, 64.0, y, 484.0, h2_2, level=2)
    _draw_table(
        writer,
        page2,
        x0=64.0,
        y0=y + 8.0,
        col_widths=[160.0, 160.0, 140.0],
        row_height=26.0,
        rows=table,
        bordered=True,
    )

    writer.save(pdf_path, title=h1)

    flat_table = "\n".join(" ".join(r) for r in table)
    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 2,
        "reference_text": "\n".join(
            [
                h1,
                h2_1,
                ref_line_1,
                ref_line_2,
                ref_line_3,
                ref_line_4,
                neg_line,
                h2_2,
                flat_table,
            ]
        ),
        "ordered_anchors": [
            h1,
            h2_1,
            "Carrier flux reached",
            "Exhaust gas contained",
            "Sensor resistance measured",
            h2_2,
            "Film-A",
            "Film-B",
        ],
        "headings": [[1, h1], [2, h2_1], [2, h2_2]],
        "tables": [table],
        "si_quantities": [
            {"value": 1.5e-3, "unit": "m"},
            {"value": 25.0, "unit": "m²"},
            {"value": 4.7, "unit": "kΩ"},
            {"value": -5.2, "unit": "°C"},
            {"value": 10.0, "unit": "Å"},
            {"value": 3.3, "unit": "V"},
            {"value": 500.0, "unit": "µm"},
            {"value": 9.81, "unit": "m/s²", "uncertainty": 0.02},
            {"value": 15.0, "unit": "°C", "range_min": 10.0, "range_max": 20.0},
            {"value": 1000.0, "unit": "kg"},
            {"value": 12.5, "unit": "µm"},
            {"value": 25.0, "unit": "°C"},
            {"value": 40.0, "unit": "µm"},
            {"value": 85.0, "unit": "°C"},
        ],
        "negative_controls": neg_controls,
        "expected_headers_footers": [],
        "scanned_pages": [],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _build_08_scanned_two_column(out_dir: Path) -> dict[str, Any]:
    stem = "08_scanned_two_column"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    title = "SCANNED TWO COLUMN STUDY"
    left_lines = [
        "SCAN_LEFT_1",
        "Primary beam voltage reached 24.5 kV.",
        "Thermal drift remained minimal.",
        "SCAN_LEFT_2",
    ]
    right_lines = [
        "SCAN_RIGHT_1",
        "Carrier frequency settled at 450 MHz.",
        "Signal stability was verified.",
        "SCAN_RIGHT_2",
    ]

    dpi = 250
    px_w = int(round(612.0 / 72.0 * dpi))  # 2125
    px_h = int(round(792.0 / 72.0 * dpi))  # 2750
    img = Image.new("RGB", (px_w, px_h), "white")
    draw = ImageDraw.Draw(img)
    font_h = _load_pil_font(72, bold=True)
    font_b = _load_pil_font(44, bold=False)

    # Full-width centered bold header at top with clear horizontal gap below
    title_bbox = draw.textbbox((0, 0), title, font=font_h)
    title_w = title_bbox[2] - title_bbox[0]
    title_x = max(140, (px_w - title_w) // 2)
    draw.text((title_x, 200), title, fill="black", font=font_h)

    # Two distinct columns separated by a wide clean white gutter (x=960..1160)
    left_x = 140
    right_x = 1180
    col_y0 = 460
    line_step = 110
    for idx, line in enumerate(left_lines):
        draw.text((left_x, col_y0 + idx * line_step), line, fill="black", font=font_b)
    for idx, line in enumerate(right_lines):
        draw.text((right_x, col_y0 + idx * line_step), line, fill="black", font=font_b)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    page1 = writer.new_page()
    page1.insert_image(pymupdf.Rect(0.0, 0.0, 612.0, 792.0), stream=buf.getvalue())

    writer.save(pdf_path, title=title)

    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 1,
        "reference_text": "\n".join([title, *left_lines, *right_lines]),
        "ordered_anchors": [
            "SCANNED TWO COLUMN STUDY",
            "SCAN_LEFT_1",
            "SCAN_LEFT_2",
            "SCAN_RIGHT_1",
            "SCAN_RIGHT_2",
        ],
        "headings": [],
        "tables": [],
        "si_quantities": [
            {"value": 24.5, "unit": "kV"},
            {"value": 450.0, "unit": "MHz"},
        ],
        "negative_controls": [],
        "expected_headers_footers": [],
        "scanned_pages": [1],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def generate_corpus(out_dir: str | Path = "benchmarks/corpus") -> dict[str, Any]:
    """Generate all 8 deterministic synthetic scientific PDFs and ground-truth JSONs."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    docs = [
        _build_01_single_col_si(target),
        _build_02_two_column_paper(target),
        _build_03_tables_bordered_and_booktabs(target),
        _build_04_mixed_native_and_scanned(target),
        _build_05_european_decimal_datasheet(target),
        _build_06_figures_rgb_cmyk(target),
        _build_07_noisy_encoding_and_scripts(target),
        _build_08_scanned_two_column(target),
    ]
    manifest = {
        "corpus_name": "SuperExtract Synthetic Scientific Benchmark",
        "version": "1.0",
        "count": len(docs),
        "documents": [
            {
                "doc_id": d["doc_id"],
                "pdf": d["pdf"],
                "gt": f"{d['doc_id']}.gt.json",
                "pages": d["pages"],
                "tables": len(d["tables"]),
                "si_quantities": len(d["si_quantities"]),
                "negative_controls": len(d["negative_controls"]),
                "scanned_pages": d["scanned_pages"],
            }
            for d in docs
        ],
    }
    (target / "index.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SuperExtract synthetic benchmark corpus.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks/corpus"),
        help="Output directory for generated PDFs and .gt.json files.",
    )
    args = parser.parse_args()
    manifest = generate_corpus(args.out_dir)
    print(f"Generated {manifest['count']} documents in {args.out_dir}")


if __name__ == "__main__":
    main()
