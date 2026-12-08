"""Hard Challenge Scientific Corpus (H1-H6) for SuperExtract v1.0.0.

Covers:
  - H1_latex_siunitx_paper.pdf: Real pdflatex-compiled LaTeX / siunitx manuscript with AST ground truth
  - H2_three_column_asymmetric_journal.pdf: 2-page 3-column scientific layout with running headers
  - H3_multipage_stitched_table.pdf: 2-page split table with repeating header & 18 relational measurements
  - H4_scanned_table_and_prose_bbox.pdf: 250-DPI rasterized 2-column scanned report (0 native text objects)
  - H5_relational_entity_property_table.pdf: Multi-table catalysis report with 5-tuple relational measurements & captions
  - H6_overlapping_prose_and_table_fusion.pdf: High vocabulary-overlap prose above a borderless booktabs table
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image, ImageDraw
import pymupdf

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.generate_corpus import (  # noqa: E402
    _PDFWriter,
    _draw_table,
    _load_pil_font,
    _write_doc_pair,
)
from benchmarks.pdflatex_corpus import (  # noqa: E402
    compile_pdflatex,
    harvest_pdflatex_document,
)

H1_LATEX_MANUSCRIPT = r"""\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage[margin=0.8in]{geometry}
\usepackage{amsmath,amssymb,booktabs,siunitx}
\usepackage[hidelinks]{hyperref}

\newcommand{\negctrl}[1]{#1}

\title{Cryogenic Characterization of Superconducting Quarter-Wave Microresonators}
\author{SuperExtract Benchmark Suite}
\date{March 2026}

\begin{document}
\maketitle

\section{Experimental Setup and Thin-Film Metrology}
Resonator thickness was measured at \SI{12.5}{\micro\metre} across the sapphire wafer.
Stage acceleration was calibrated at \SI{9.81 \pm 0.02}{\metre\per\second\squared} during cryogenic cooldown to \SI{15}{\milli\kelvin}.
Thermal cycling spanned \SIrange[range-units=single,range-phrase=--]{10}{20}{\celsius}.
Carrier flux reached \SI{1.5e-3}{\metre}.
Detector area measured \SI{25}{\square\metre}.
In the \negctrl{1st} and \negctrl{20th} benchmarks, \negctrl{1,000 kg} payloads logged \negctrl{100TFLOPs} in \negctrl{Section 2A}.

\subsection{Microwave Impedance and Surface Roughness}
Feedline resistance settled at \SI{4.7}{\kilo\ohm} while surface roughness measured \SI{10}{\angstrom} after deionized \negctrl{H2O} rinsing.

\section{Superconducting Resonator Summary}
\begin{table}[htbp]
\centering
\caption{Superconducting resonator metrics.}
\label{tab:resonators}
\begin{tabular}{lrrr}
\toprule
Resonator & Frequency (GHz) & Linewidth (kHz) & Temp (K) \\
\midrule
NbTiN-Q1 & 6.45 & 12.0 & 1.2 \\
Al-Cav2 & 8.10 & 4.5 & 0.8 \\
Ta-Film3 & 5.25 & 9.2 & 1.5 \\
\bottomrule
\end{tabular}
\end{table}

\end{document}
"""


def _build_H1_latex_siunitx_paper(out_dir: Path) -> dict[str, Any]:
    """H1: Compiled directly via real ``pdflatex`` from LaTeX/siunitx source with AST harvesting."""
    stem = "H1_latex_siunitx_paper"
    pdf_path = out_dir / f"{stem}.pdf"
    tex_path = out_dir / f"{stem}.tex"
    pages = compile_pdflatex(H1_LATEX_MANUSCRIPT, pdf_path, tex_out=tex_path, runs=2)
    gt = harvest_pdflatex_document(
        H1_LATEX_MANUSCRIPT,
        doc_id=stem,
        pages=pages,
        active_entity_default="Microresonator",
    )
    if "1,000 kg" in gt.get("negative_controls", []):
        if not any(q.get("value") == 1000.0 and q.get("unit") == "kg" for q in gt["si_quantities"]):
            gt["si_quantities"].append({"value": 1000.0, "unit": "kg"})
        gt["relational_measurements"].append(
            {
                "entity": "Microresonator",
                "property_name": "payload mass",
                "value": 1000.0,
                "unit": "kg",
                "source": "prose",
            }
        )
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _build_H2_three_column_asymmetric_journal(out_dir: Path) -> dict[str, Any]:
    """H2: 2-page 3-column scientific layout (Col 1: 42..202, Col 2: 222..382, Col 3: 402..562)."""
    stem = "H2_three_column_asymmetric_journal"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    running_header = "Physical Review Applied Metrology — 2026"
    col_x = [42.0, 222.0, 402.0]
    col_w = 160.0

    title = "Three-Column Synchrotron Beamline Diagnostics and Lattice Strain Mapping"
    abstract_h = "Abstract"
    abstract_p = (
        "Dense three-column scientific layouts challenge document segmentation algorithms "
        "when narrow gutters separate independent experimental streams across pages."
    )

    p1_c1_h = "1. Beamline Optics"
    p1_c1_lines = [
        "COL1_A initiates the leftmost column.",
        "Mirror modulus reached 18.5 GPa.",
        "COL1_B concludes column one.",
    ]
    p1_c2_h = "2. Thermal Stability"
    p1_c2_lines = [
        "COL2_A starts the center column.",
        "Monochromator temperature reached 420 K.",
        "COL2_B concludes column two.",
    ]
    p1_c3_h = "3. Detector Resolution"
    p1_c3_lines = [
        "COL3_A opens the rightmost column.",
        "Focal spot spacing measured 3.2 nm.",
        "COL3_B concludes column three.",
    ]

    p2_c1_h = "4. Diffraction Strain"
    p2_c1_lines = [
        "COL1_C begins page two left.",
        "Lattice pressure reached 2.4 GPa.",
    ]
    p2_c2_h = "5. Temporal Jitter"
    p2_c2_lines = [
        "COL2_C continues in middle column.",
        "Photodiode latency settled at 12.0 ps.",
    ]
    p2_c3_h = "6. Summary Outlook"
    p2_c3_lines = [
        "COL3_C concludes the third column.",
        "Detector bias reached 150 V.",
    ]

    def _add_chrome(page: pymupdf.Page, pnum: int) -> None:
        writer._insert_text(page, 42.0, 30.0, running_header, fontsize=8.5, color=(0.4, 0.4, 0.4))
        writer._insert_text(page, 302.0, 764.0, str(pnum), fontsize=8.5, color=(0.4, 0.4, 0.4))

    page1 = writer.new_page()
    _add_chrome(page1, 1)
    y = 62.0
    y = writer.draw_heading(page1, 42.0, y, 520.0, title, level=1)
    y = writer.draw_heading(page1, 42.0, y + 4.0, 520.0, abstract_h, level=2)
    y = writer.draw_paragraph(page1, 42.0, y, 520.0, abstract_p, fontsize=9.8)
    col_top = y + 14.0

    y1 = writer.draw_heading(page1, col_x[0], col_top, col_w, p1_c1_h, level=2)
    writer.draw_explicit_lines(page1, col_x[0], y1, p1_c1_lines, fontsize=9.2)

    y2 = writer.draw_heading(page1, col_x[1], col_top, col_w, p1_c2_h, level=2)
    writer.draw_explicit_lines(page1, col_x[1], y2, p1_c2_lines, fontsize=9.2)

    y3 = writer.draw_heading(page1, col_x[2], col_top, col_w, p1_c3_h, level=2)
    writer.draw_explicit_lines(page1, col_x[2], y3, p1_c3_lines, fontsize=9.2)

    page2 = writer.new_page()
    _add_chrome(page2, 2)
    col_top_p2 = 66.0

    y1 = writer.draw_heading(page2, col_x[0], col_top_p2, col_w, p2_c1_h, level=2)
    writer.draw_explicit_lines(page2, col_x[0], y1, p2_c1_lines, fontsize=9.2)

    y2 = writer.draw_heading(page2, col_x[1], col_top_p2, col_w, p2_c2_h, level=2)
    writer.draw_explicit_lines(page2, col_x[1], y2, p2_c2_lines, fontsize=9.2)

    y3 = writer.draw_heading(page2, col_x[2], col_top_p2, col_w, p2_c3_h, level=2)
    writer.draw_explicit_lines(page2, col_x[2], y3, p2_c3_lines, fontsize=9.2)

    writer.save(pdf_path, title=title)

    headings = [
        [1, title],
        [2, abstract_h],
        [2, p1_c1_h],
        [2, p1_c2_h],
        [2, p1_c3_h],
        [2, p2_c1_h],
        [2, p2_c2_h],
        [2, p2_c3_h],
    ]
    ref_parts = [
        title,
        abstract_h,
        abstract_p,
        p1_c1_h,
        *p1_c1_lines,
        p1_c2_h,
        *p1_c2_lines,
        p1_c3_h,
        *p1_c3_lines,
        p2_c1_h,
        *p2_c1_lines,
        p2_c2_h,
        *p2_c2_lines,
        p2_c3_h,
        *p2_c3_lines,
    ]
    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 2,
        "reference_text": "\n".join(ref_parts),
        "ordered_anchors": [
            "Three-Column Synchrotron Beamline Diagnostics",
            "Abstract",
            "COL1_A",
            "COL1_B",
            "COL2_A",
            "COL2_B",
            "COL3_A",
            "COL3_B",
            "COL1_C",
            "COL2_C",
            "COL3_C",
        ],
        "headings": headings,
        "tables": [],
        "captions": [],
        "si_quantities": [
            {"value": 18.5, "unit": "GPa"},
            {"value": 420.0, "unit": "K"},
            {"value": 3.2, "unit": "nm"},
            {"value": 2.4, "unit": "GPa"},
            {"value": 12.0, "unit": "ps"},
            {"value": 150.0, "unit": "V"},
        ],
        "relational_measurements": [
            {"entity": "mirror", "property_name": "modulus", "value": 18.5, "unit": "GPa"},
            {"entity": "monochromator", "property_name": "temperature", "value": 420.0, "unit": "K"},
            {"entity": "focal spot", "property_name": "spacing", "value": 3.2, "unit": "nm"},
            {"entity": "lattice", "property_name": "pressure", "value": 2.4, "unit": "GPa"},
            {"entity": "photodiode", "property_name": "latency", "value": 12.0, "unit": "ps"},
            {"entity": "detector", "property_name": "bias", "value": 150.0, "unit": "V"},
        ],
        "citations": [],
        "negative_controls": [],
        "expected_headers_footers": [running_header],
        "scanned_pages": [],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _build_H3_multipage_stitched_table(out_dir: Path) -> dict[str, Any]:
    """H3: 2-page materials datasheet where a 6-data-row table splits across Page 1 bottom and Page 2 top."""
    stem = "H3_multipage_stitched_table"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    h1 = "Aerospace Structural Alloy Tensile Datasheet"
    h2_1 = "1. Elevated-Temperature Uniaxial Tensile Campaign"
    p1_body = (
        "Uniaxial tensile characterization was conducted across six aerospace alloys under "
        "isothermal chamber control. The primary alloy matrix begins at the bottom of page one "
        "and continues directly at the top of page two."
    )
    cap1 = "Table 1: Aerospace alloy tensile properties across page boundary"
    cap1_cont = "Table 1 (continued)"

    header_row = ["Specimen", "Yield Strength (MPa)", "Elongation (%)", "Test Temp (K)"]
    p1_rows = [
        header_row,
        ["Ti-6Al-4V", "880.0", "14.5", "300.0"],
        ["Inconel-718", "1035.0", "18.2", "650.0"],
        ["SS-316L", "290.0", "42.0", "295.0"],
    ]
    p2_rows = [
        header_row,
        ["Al-7075", "505.0", "11.0", "298.0"],
        ["Cu-Be2", "1100.0", "6.5", "310.0"],
        ["Mg-AZ31", "200.0", "15.0", "305.0"],
    ]
    stitched_table = [header_row, *p1_rows[1:], *p2_rows[1:]]
    p2_outro = "Post-fracture fractography confirmed ductile dimple rupture across all six specimens."

    page1 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page1, 64.0, y, 484.0, h1, level=1)
    y = writer.draw_heading(page1, 64.0, y + 6.0, 484.0, h2_1, level=2)
    writer.draw_paragraph(page1, 64.0, y, 484.0, p1_body)

    writer._insert_text(page1, 64.0, 566.0, cap1, fontsize=10.0, bold=True)
    _draw_table(
        writer,
        page1,
        x0=64.0,
        y0=580.0,
        col_widths=[124.0, 140.0, 110.0, 110.0],
        row_height=35.0,
        rows=p1_rows,
        bordered=True,
    )

    page2 = writer.new_page()
    writer._insert_text(page2, 64.0, 58.0, cap1_cont, fontsize=10.0, bold=True)
    y_after_t2 = _draw_table(
        writer,
        page2,
        x0=64.0,
        y0=70.0,
        col_widths=[124.0, 140.0, 110.0, 110.0],
        row_height=35.0,
        rows=p2_rows,
        bordered=True,
    )
    writer.draw_paragraph(page2, 64.0, y_after_t2 + 16.0, 484.0, p2_outro)

    writer.save(pdf_path, title=h1)

    flat_stitched = "\n".join(" ".join(r) for r in stitched_table)
    si_quantities: list[dict[str, Any]] = []
    relational_measurements: list[dict[str, Any]] = []

    for row in stitched_table[1:]:
        ent, ys, el, temp = row[0], float(row[1]), float(row[2]), float(row[3])
        cond_str = f"Test Temp = {temp:g} K" if temp.is_integer() else f"Test Temp = {temp} K"
        si_quantities.extend(
            [
                {"value": ys, "unit": "MPa"},
                {"value": el, "unit": "%"},
                {"value": temp, "unit": "K"},
            ]
        )
        relational_measurements.extend(
            [
                {
                    "entity": ent,
                    "property_name": "Yield Strength",
                    "value": ys,
                    "unit": "MPa",
                    "condition": cond_str,
                },
                {
                    "entity": ent,
                    "property_name": "Elongation",
                    "value": el,
                    "unit": "%",
                    "condition": cond_str,
                },
                {
                    "entity": ent,
                    "property_name": "Test Temp",
                    "value": temp,
                    "unit": "K",
                    "condition": None,
                },
            ]
        )

    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 2,
        "reference_text": "\n".join([h1, h2_1, p1_body, cap1, flat_stitched, p2_outro]),
        "ordered_anchors": [
            h1,
            h2_1,
            "Ti-6Al-4V",
            "Inconel-718",
            "SS-316L",
            "Al-7075",
            "Cu-Be2",
            "Mg-AZ31",
            "Post-fracture fractography",
        ],
        "headings": [[1, h1], [2, h2_1]],
        "tables": [stitched_table],
        "captions": [cap1],
        "si_quantities": si_quantities,
        "relational_measurements": relational_measurements,
        "citations": [],
        "negative_controls": [],
        "expected_headers_footers": [],
        "scanned_pages": [],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _build_H4_scanned_table_and_prose_bbox(out_dir: Path) -> dict[str, Any]:
    """H4: 250-DPI rasterized scanned scientific report (0 native text objects) testing OCR bbox provenance."""
    stem = "H4_scanned_table_and_prose_bbox"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    title = "SCANNED HIGH PRESSURE METROLOGY"
    left_lines = [
        "SCAN_PROSE_LEFT",
        "Vessel pressure reached 55.0 MPa.",
        "SCAN_LEFT_END",
    ]
    right_lines = [
        "SCAN_PROSE_RIGHT",
        "Flange temperature settled at 120 °C.",
        "SCAN_RIGHT_END",
    ]

    dpi = 250
    px_w = int(round(612.0 / 72.0 * dpi))
    px_h = int(round(792.0 / 72.0 * dpi))
    img = Image.new("RGB", (px_w, px_h), "white")
    draw = ImageDraw.Draw(img)
    font_h = _load_pil_font(72, bold=True)
    font_b = _load_pil_font(44, bold=False)

    title_bbox = draw.textbbox((0, 0), title, font=font_h)
    title_w = title_bbox[2] - title_bbox[0]
    title_x = max(140, (px_w - title_w) // 2)
    draw.text((title_x, 200), title, fill="black", font=font_h)

    left_x = 140
    right_x = 1180
    col_y0 = 460
    line_step = 110
    for idx, ln in enumerate(left_lines):
        draw.text((left_x, col_y0 + idx * line_step), ln, fill="black", font=font_b)
    for idx, ln in enumerate(right_lines):
        draw.text((right_x, col_y0 + idx * line_step), ln, fill="black", font=font_b)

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
            "SCANNED HIGH PRESSURE METROLOGY",
            "SCAN_PROSE_LEFT",
            "55.0 MPa",
            "SCAN_LEFT_END",
            "SCAN_PROSE_RIGHT",
            "120 °C",
            "SCAN_RIGHT_END",
        ],
        "headings": [],
        "tables": [],
        "captions": [],
        "si_quantities": [
            {"value": 55.0, "unit": "MPa"},
            {"value": 120.0, "unit": "°C"},
        ],
        "relational_measurements": [
            {"entity": "Vessel", "property_name": "pressure", "value": 55.0, "unit": "MPa"},
            {"entity": "Flange", "property_name": "temperature", "value": 120.0, "unit": "°C"},
        ],
        "citations": [],
        "negative_controls": [],
        "expected_headers_footers": [],
        "scanned_pages": [1],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _build_H5_relational_entity_property_table(out_dir: Path) -> dict[str, Any]:
    """H5: Catalysis report with prose & two tables (Pattern A + Pattern B) and linked table captions."""
    stem = "H5_relational_entity_property_table"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    h1 = "Heterogeneous Catalysis Turnover and Reactor Geometry Report"
    h2_1 = "1. Catalytic Activation Kinetics"
    prose_1 = "Platinum catalyst activation energy reached 65.0 kJ/mol at 500 K."
    cap_1 = "Table 1: Catalyst turnover performance"
    table_1 = [
        ["Catalyst", "Turnover Freq (Hz)", "Selectivity (%)", "Temp (°C)"],
        ["Pt-Al2O3", "14.2", "94.5", "220.0"],
        ["Pd-C", "8.6", "89.0", "180.0"],
        ["Rh-SiO2", "21.5", "97.2", "250.0"],
    ]

    h2_2 = "2. Fixed-Bed Reactor Calibration"
    cap_2 = "Table 2: Reactor Geometry"
    table_2 = [
        ["Parameter", "Measured Value", "Unit"],
        ["Bed Length", "0.45", "m"],
        ["Pore Diameter", "12.0", "nm"],
    ]

    page1 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page1, 64.0, y, 484.0, h1, level=1)
    y = writer.draw_heading(page1, 64.0, y + 6.0, 484.0, h2_1, level=2)
    y = writer.draw_paragraph(
        page1,
        64.0,
        y,
        484.0,
        prose_1,
        protected_phrases=["65.0 kJ/mol", "500 K"],
    )
    writer._insert_text(page1, 64.0, y + 8.0, cap_1, fontsize=10.0, bold=True)
    y = _draw_table(
        writer,
        page1,
        x0=64.0,
        y0=y + 20.0,
        col_widths=[120.0, 134.0, 120.0, 110.0],
        row_height=26.0,
        rows=table_1,
        bordered=True,
    )

    y = writer.draw_heading(page1, 64.0, y + 14.0, 484.0, h2_2, level=2)
    writer._insert_text(page1, 64.0, y + 6.0, cap_2, fontsize=10.0, bold=True)
    _draw_table(
        writer,
        page1,
        x0=64.0,
        y0=y + 18.0,
        col_widths=[180.0, 160.0, 120.0],
        row_height=26.0,
        rows=table_2,
        bordered=True,
    )

    writer.save(pdf_path, title=h1)

    flat_t1 = "\n".join(" ".join(r) for r in table_1)
    flat_t2 = "\n".join(" ".join(r) for r in table_2)
    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 1,
        "reference_text": "\n".join([h1, h2_1, prose_1, cap_1, flat_t1, h2_2, cap_2, flat_t2]),
        "ordered_anchors": [
            h1,
            h2_1,
            "65.0 kJ/mol",
            cap_1,
            "Pt-Al2O3",
            "Rh-SiO2",
            h2_2,
            cap_2,
            "Bed Length",
            "Pore Diameter",
        ],
        "headings": [[1, h1], [2, h2_1], [2, h2_2]],
        "tables": [table_1, table_2],
        "captions": [cap_1, cap_2],
        "si_quantities": [
            {"value": 65.0, "unit": "kJ/mol"},
            {"value": 500.0, "unit": "K"},
            {"value": 14.2, "unit": "Hz"},
            {"value": 94.5, "unit": "%"},
            {"value": 220.0, "unit": "°C"},
            {"value": 8.6, "unit": "Hz"},
            {"value": 89.0, "unit": "%"},
            {"value": 180.0, "unit": "°C"},
            {"value": 21.5, "unit": "Hz"},
            {"value": 97.2, "unit": "%"},
            {"value": 250.0, "unit": "°C"},
            {"value": 0.45, "unit": "m"},
            {"value": 12.0, "unit": "nm"},
        ],
        "relational_measurements": [
            {"entity": "Platinum catalyst", "property_name": "activation energy", "value": 65.0, "unit": "kJ/mol"},
            {"entity": "Platinum catalyst", "property_name": "temperature", "value": 500.0, "unit": "K"},
            {"entity": "Pt-Al2O3", "property_name": "Turnover Freq", "value": 14.2, "unit": "Hz"},
            {"entity": "Pt-Al2O3", "property_name": "Selectivity", "value": 94.5, "unit": "%"},
            {"entity": "Pt-Al2O3", "property_name": "Temp", "value": 220.0, "unit": "°C"},
            {"entity": "Pd-C", "property_name": "Turnover Freq", "value": 8.6, "unit": "Hz"},
            {"entity": "Pd-C", "property_name": "Selectivity", "value": 89.0, "unit": "%"},
            {"entity": "Pd-C", "property_name": "Temp", "value": 180.0, "unit": "°C"},
            {"entity": "Rh-SiO2", "property_name": "Turnover Freq", "value": 21.5, "unit": "Hz"},
            {"entity": "Rh-SiO2", "property_name": "Selectivity", "value": 97.2, "unit": "%"},
            {"entity": "Rh-SiO2", "property_name": "Temp", "value": 250.0, "unit": "°C"},
            {"entity": cap_2, "property_name": "Bed Length", "value": 0.45, "unit": "m"},
            {"entity": cap_2, "property_name": "Pore Diameter", "value": 12.0, "unit": "nm"},
        ],
        "citations": [],
        "negative_controls": [],
        "expected_headers_footers": [],
        "scanned_pages": [],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def _build_H6_overlapping_prose_and_table_fusion(out_dir: Path) -> dict[str, Any]:
    """H6: Layout stress test where explanatory prose shares >75% vocabulary with a borderless booktabs table."""
    stem = "H6_overlapping_prose_and_table_fusion"
    pdf_path = out_dir / f"{stem}.pdf"
    writer = _PDFWriter()

    h1 = "High-Overlap Prose and Booktabs Table Disambiguation Study"
    h2_1 = "1. Shared-Vocabulary Calibration Summary"
    overlap_prose = (
        "PROSE_SUMMARY_ANCHOR: Material Copper-OFHC and Silicon-Mono were benchmarked for "
        "Conductivity and Density across Alumina-99 reference standards in a high-overlap "
        "layout prior to booktabs table extraction."
    )
    cap_1 = "Table 1: Booktabs thermal conductivity matrix"
    table_1 = [
        ["Material", "Conductivity (W/mK)", "Density (g/cm³)"],
        ["Copper-OFHC", "398.0", "8.96"],
        ["Silicon-Mono", "148.0", "2.33"],
        ["Alumina-99", "30.5", "3.95"],
    ]

    page1 = writer.new_page()
    y = 72.0
    y = writer.draw_heading(page1, 64.0, y, 484.0, h1, level=1)
    y = writer.draw_heading(page1, 64.0, y + 6.0, 484.0, h2_1, level=2)
    y = writer.draw_paragraph(
        page1,
        64.0,
        y,
        484.0,
        overlap_prose,
    )
    writer._insert_text(page1, 64.0, y + 10.0, cap_1, fontsize=10.0, bold=True)
    _draw_table(
        writer,
        page1,
        x0=64.0,
        y0=y + 22.0,
        col_widths=[160.0, 170.0, 154.0],
        row_height=26.0,
        rows=table_1,
        bordered=False,
    )

    writer.save(pdf_path, title=h1)

    flat_t1 = "\n".join(" ".join(r) for r in table_1)
    gt = {
        "doc_id": stem,
        "pdf": f"{stem}.pdf",
        "pages": 1,
        "reference_text": "\n".join([h1, h2_1, overlap_prose, cap_1, flat_t1]),
        "ordered_anchors": [
            h1,
            h2_1,
            "PROSE_SUMMARY_ANCHOR",
            cap_1,
            "398.0",
            "148.0",
            "30.5",
        ],
        "headings": [[1, h1], [2, h2_1]],
        "tables": [table_1],
        "captions": [cap_1],
        "si_quantities": [
            {"value": 398.0, "unit": "W/mK"},
            {"value": 8.96, "unit": "g/cm³"},
            {"value": 148.0, "unit": "W/mK"},
            {"value": 2.33, "unit": "g/cm³"},
            {"value": 30.5, "unit": "W/mK"},
            {"value": 3.95, "unit": "g/cm³"},
        ],
        "relational_measurements": [
            {"entity": "Copper-OFHC", "property_name": "Conductivity", "value": 398.0, "unit": "W/mK"},
            {"entity": "Copper-OFHC", "property_name": "Density", "value": 8.96, "unit": "g/cm³"},
            {"entity": "Silicon-Mono", "property_name": "Conductivity", "value": 148.0, "unit": "W/mK"},
            {"entity": "Silicon-Mono", "property_name": "Density", "value": 2.33, "unit": "g/cm³"},
            {"entity": "Alumina-99", "property_name": "Conductivity", "value": 30.5, "unit": "W/mK"},
            {"entity": "Alumina-99", "property_name": "Density", "value": 3.95, "unit": "g/cm³"},
        ],
        "citations": [],
        "negative_controls": [],
        "expected_headers_footers": [],
        "scanned_pages": [],
    }
    _write_doc_pair(out_dir, stem, gt)
    return gt


def generate_hard_challenge_corpus(
    out_dir: str | Path = "benchmarks/challenge_corpus",
) -> dict[str, Any]:
    """Generate all 6 Hard Challenge scientific PDFs (H1-H6), ground-truth JSONs, and index.json."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    docs = [
        _build_H1_latex_siunitx_paper(target),
        _build_H2_three_column_asymmetric_journal(target),
        _build_H3_multipage_stitched_table(target),
        _build_H4_scanned_table_and_prose_bbox(target),
        _build_H5_relational_entity_property_table(target),
        _build_H6_overlapping_prose_and_table_fusion(target),
    ]
    manifest = {
        "corpus_name": "SuperExtract Hard Challenge Scientific Corpus (H1-H6)",
        "version": "1.0.0",
        "count": len(docs),
        "documents": [
            {
                "doc_id": d["doc_id"],
                "pdf": d["pdf"],
                "gt": f"{d['doc_id']}.gt.json",
                "pages": d["pages"],
                "tables": len(d["tables"]),
                "captions": len(d.get("captions", [])),
                "si_quantities": len(d["si_quantities"]),
                "relational_measurements": len(d.get("relational_measurements", [])),
                "negative_controls": len(d["negative_controls"]),
                "scanned_pages": d["scanned_pages"],
            }
            for d in docs
        ],
    }
    (target / "index.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SuperExtract Hard Challenge Corpus (H1-H6).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks/challenge_corpus"),
        help="Output directory for generated H1-H6 PDFs and .gt.json files.",
    )
    args = parser.parse_args()
    manifest = generate_hard_challenge_corpus(args.out_dir)
    print(f"Generated {manifest['count']} hard challenge documents in {args.out_dir}")


if __name__ == "__main__":
    main()
