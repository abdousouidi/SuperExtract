"""Comprehensive tests for SuperExtract v1.0 graph IR ingestion, fusion, adapters, equations, and scholarly metadata."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pymupdf
import pytest

from superextract.backends.base import DocumentBlock, ExtractionResult, PageStats, TableBlock
from superextract.graph import (
    DocumentGraph,
    GraphEdge,
    GraphNode,
    HeuristicLatexEquationProvider,
    RapidLatexOCREquationProvider,
    TableNode,
    build_raw_document_graph,
    enrich_graph_equations,
    extract_scholarly_metadata,
    from_docling_json,
    from_extraction_result,
    from_markdown,
    from_marker_json,
    from_mineru_json,
    fuse_and_order_graph,
)
from superextract.layout.tables import extract_booktabs_tables_for_page, infer_multicolumn_headers


def _compile_pdflatex(tmp_path: Path, tex_src: str, stem: str = "paper") -> Path:
    if shutil.which("pdflatex") is None:
        pytest.skip("pdflatex binary not available")
    tex_path = tmp_path / f"{stem}.tex"
    tex_path.write_text(tex_src, encoding="utf-8")
    proc = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    pdf_path = tmp_path / f"{stem}.pdf"
    assert proc.returncode == 0 and pdf_path.exists(), f"pdflatex failed:\n{proc.stdout}\n{proc.stderr}"
    return pdf_path


_REAL_PAPER_TEX = r"""
\documentclass[twocolumn]{article}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{siunitx}
\usepackage{amsmath}
\title{Thermal Transport in Bi$_2$Te$_3$ Nanowires}
\author{Alice Smith \and Bob Jones}
\date{November 20, 2026}
\begin{document}
\maketitle
\begin{abstract}
We report thermal conductivity $\kappa = \SI{1.45}{\watt\per\meter\per\kelvin}$ at \SI{300}{\kelvin} and \SI{25}{\celsius} [1]. DOI: 10.1234/superextract.2026.01.
\end{abstract}

\section{Introduction}
Supercalifragilisticexpialidocious characterization methodology demonstrations in condensed matter experiments yielded \SI{1.45e-3}{\watt\per\meter\per\kelvin} under \SI{12.5(3)}{\mega\pascal} pressure [1, 2].
Another value is \SI{25}{\celsius} or 1.45~W m$^{-1}$ K$^{-1}$.
\begin{equation}
\kappa = \frac{Q \cdot L}{A \cdot \Delta T}
\end{equation}

\begin{table}[h]
\centering
\caption{Measured transport properties.}
\begin{tabular}{lcc}
\toprule
\multirow{2}{*}{Material} & \multicolumn{2}{c}{Transport} \\
\cmidrule(lr){2-3}
 & $\kappa$ (W/mK) & $T_c$ ($^\circ$C) \\
\midrule
Bi$_2$Te$_3$ & 1.45 & 25.0 \\
SiGe & 2.10 & 300.0 \\
\bottomrule
\end{tabular}
\end{table}

\section{Discussion}
Right column discussion after the table shows consistent scaling across samples (Smith et al., 2023; Jones \& Doe, 2021).

\begin{thebibliography}{9}
\bibitem{smith2023} A. Smith et al., \emph{Phys. Rev. B} 107, 12345 (2023). doi:10.1103/PhysRevB.107.012345
\bibitem{jones2021} B. Jones and C. Doe, \emph{J. Appl. Phys.} 129, 045102 (2021).
\end{thebibliography}
\end{document}
"""


class TestBooktabsMultirowAndRectRules:
    def test_filled_rect_horizontal_rules_detected(self, tmp_path: Path):
        pdf = tmp_path / "rect_booktabs.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page(width=612, height=792)
            shape = p.new_shape()
            for y in (100.0, 122.0, 168.0):
                shape.draw_rect(pymupdf.Rect(72.0, y, 420.0, y + 1.2))
            shape.finish(fill=(0, 0, 0), width=0)
            shape.commit()

            rows = [
                ("Sample", "Voltage", "Current"),
                ("A1", "3.3 V", "1.2 A"),
                ("B2", "5.0 V", "2.4 A"),
            ]
            ys = [115, 138, 158]
            for r_i, (c0, c1, c2) in enumerate(rows):
                p.insert_text((80, ys[r_i]), c0, fontsize=10)
                p.insert_text((210, ys[r_i]), c1, fontsize=10)
                p.insert_text((340, ys[r_i]), c2, fontsize=10)
            doc.save(pdf)

        with pymupdf.open(pdf) as doc:
            found = extract_booktabs_tables_for_page(doc[0], 1, existing_bboxes=[])
            assert len(found) == 1
            assert found[0].rows == [
                ["Sample", "Voltage", "Current"],
                ["A1", "3.3 V", "1.2 A"],
                ["B2", "5.0 V", "2.4 A"],
            ]

    def test_infer_multicolumn_headers_multirow_and_span_isolation(self):
        raw = [
            ["Material", "Transport", "", "Notes"],
            ["", "κ (W/mK)", "T_c (°C)", ""],
            ["Bi2Te3", "1.45", "25.0", "p-type"],
        ]
        hdr_rows, col_headers, norm_rows = infer_multicolumn_headers(raw, header_row_count=2)
        assert hdr_rows == 2
        assert col_headers == [
            "Material",
            "Transport: κ (W/mK)",
            "Transport: T_c (°C)",
            "Notes",
        ]
        # \multirow cells in cols 0 and 3 propagated downward cleanly
        assert norm_rows[1][0] == "Material"
        assert norm_rows[1][3] == "Notes"

        # Idempotent when run a second time
        hdr2, ch2, nr2 = infer_multicolumn_headers(norm_rows, header_row_count=2)
        assert (hdr2, ch2, nr2) == (hdr_rows, col_headers, norm_rows)

        # 3-row nested header
        nested = [
            ["ID", "Measurements", "", ""],
            ["", "Thermal", "", "Electrical"],
            ["", "κ", "C_p", "σ"],
            ["S1", "1.2", "0.4", "500"],
        ]
        hdr3, ch3, nr3 = infer_multicolumn_headers(nested, header_row_count=3)
        assert hdr3 == 3
        assert ch3 == [
            "ID",
            "Measurements: Thermal: κ",
            "Measurements: Thermal: C_p",
            "Measurements: Electrical: σ",
        ]
        assert nr3[1][0] == "ID" and nr3[2][0] == "ID"


class TestIngestAndFusionRealPdflatex:
    def test_real_pdflatex_pitfalls_ingest_fusion_equations_scholarly(self, tmp_path: Path):
        pdf = _compile_pdflatex(tmp_path, _REAL_PAPER_TEX, stem="thermo")
        timings: dict[str, float] = {}

        raw_graph = build_raw_document_graph(pdf, mode="auto", timings_ms=timings)
        assert timings["total_ms"] > 0.0
        assert "open_ms" in timings and "pass1_native_ms" in timings

        # Pitfall C: standalone integer page number '1' in bottom margin is a footer node, omitted from markdown
        footer_nodes = [n for n in raw_graph.nodes if n.kind == "footer"]
        assert any(n.text.strip() == "1" for n in footer_nodes)

        # Pitfall E: authors & date are NOT headings; "1 Introduction" stayed on one heading line
        headings = [n for n in raw_graph.nodes if n.kind == "heading"]
        heading_texts = [h.text for h in headings]
        assert any("Thermal Transport" in t for t in heading_texts)
        assert "1 Introduction" in heading_texts
        assert "2 Discussion" in heading_texts
        assert "Alice Smith" not in heading_texts
        assert "November 20, 2026" not in heading_texts

        # Run full pipeline: fusion -> equations -> scholarly
        graph = fuse_and_order_graph(raw_graph, si_normalize=True)
        graph = enrich_graph_equations(graph, pdf)
        graph = extract_scholarly_metadata(graph)

        md = graph.to_markdown()
        assert "\n\n1\n\n" not in md and not md.rstrip().endswith("\n1")

        # Pitfall A: justified 2-column paragraph was not shattered across intra-line word gap
        para_texts = [n.text for n in graph.nodes if n.kind == "paragraph"]
        assert any("Supercalifragilisticexpialidocious characterization" in p for p in para_texts)

        # Pitfall B: superscript whitespace spans preserve spaces; °C clean; siunitx prose NOT equation
        assert "1.45 × 10⁻³" in md
        assert "W·m⁻¹·K⁻¹" in md or "W m⁻¹ K⁻¹" in md
        assert "25 °C" in md
        assert "12.5(3) MPa" in md

        # Pitfall D + Equations plugin: real fraction equation detected & converted to clean LaTeX
        eq_nodes = [n for n in graph.nodes if n.kind == "equation"]
        assert len(eq_nodes) == 1
        eq = eq_nodes[0]
        assert eq.metadata.get("equation_provider") == "heuristic-latex"
        latex = eq.metadata.get("latex", "")
        assert r"\frac" in latex and r"\kappa" in latex and r"\tag{1}" in latex
        assert latex in md

        # Two-column XY-cut reading order: Col 1 completely before Col 2
        assert graph.page_summaries[0].columns_detected == 2
        intro_pos = md.index("## 1 Introduction")
        disc_pos = md.index("## 2 Discussion")
        assert intro_pos < disc_pos

        # Multi-row booktabs table preserved with composite col_headers and caption link
        assert len(graph.tables) == 1
        tbl = graph.tables[0]
        assert tbl.header_rows == 2
        assert tbl.col_headers == [
            "Material",
            "Transport: κ (W/mK)",
            "Transport: Tc (°C)",
        ]
        assert tbl.caption is not None and "Measured transport properties" in tbl.caption
        assert any(e.relation == "caption_of" and e.target_id == tbl.node_id for e in graph.edges)
        assert "| Material | Transport: κ (W/mK) | Transport: Tc (°C) |" in md

        # Scholarly metadata & citations (including wrapped [2] & author-year, without matching 12.5(3))
        bm = graph.bib_metadata
        assert bm is not None
        assert bm.title is not None and "Thermal Transport" in bm.title
        assert bm.authors == ["Alice Smith", "Bob Jones"]
        assert bm.abstract is not None and "thermal conductivity" in bm.abstract
        assert bm.doi == "10.1234/superextract.2026.01"
        assert len(bm.references) == 2
        assert bm.references[0].ref_id == "1" and bm.references[0].doi == "10.1103/PhysRevB.107.012345"
        assert bm.references[0].year == 2023
        assert bm.references[1].ref_id == "2" and bm.references[1].year == 2021

        markers = [c.marker for c in graph.citations]
        assert "[1]" in markers
        assert "[1, 2]" in markers
        assert any(c.style == "author_year" and set(c.target_ref_ids) == {"1", "2"} for c in graph.citations)
        assert all("(3)" not in m for m in markers)
        assert all(c.bbox is not None for c in graph.citations)
        assert any(e.relation == "cites" for e in graph.edges)

        # JATS XML & JSON dict serialization smoke check
        jats = graph.to_jats_xml()
        assert "<article-title>" in jats and "<disp-formula" in jats and "<ref-list>" in jats
        as_dict = graph.to_dict()
        assert as_dict["tables"][0]["header_rows"] == 2
        assert len(as_dict["citations"]) >= 3

    def test_ingest_modes_and_fast_mode_skips_booktabs_pdfplumber(self, tmp_path: Path):
        pdf = tmp_path / "fast_mode.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page(width=612, height=792)
            p.insert_text((72, 80), "Fast Mode Paper", fontsize=16)
            shape = p.new_shape()
            for y in (120.0, 180.0):
                shape.draw_rect(pymupdf.Rect(72.0, y, 400.0, y + 1.0))
            shape.finish(fill=(0, 0, 0), width=0)
            shape.commit()
            p.insert_text((80, 135), "ColA", fontsize=10)
            p.insert_text((240, 135), "ColB", fontsize=10)
            p.insert_text((80, 165), "V1", fontsize=10)
            p.insert_text((240, 165), "V2", fontsize=10)
            p.insert_text(
                (72, 220),
                "This benchmark paragraph contains sufficient native characters to keep OCR inactive.",
                fontsize=10,
            )
            doc.save(pdf)

        timings_fast: dict[str, float] = {}
        g_fast = build_raw_document_graph(pdf, mode="fast", timings_ms=timings_fast)
        assert timings_fast["pdfplumber_ms"] == 0.0
        assert all("booktabs" not in t.source_backend for t in g_fast.tables)

        g_auto = build_raw_document_graph(pdf, mode="auto")
        assert any(t.source_backend == "pdfplumber-booktabs" for t in g_auto.tables)

        with pytest.raises(ValueError):
            build_raw_document_graph(pdf, mode="invalid_mode")

    def test_fusion_normalizes_col_headers_and_stitches_multipage_multirow(self):
        rows_p1 = [
            ["Material", "Transport", ""],
            ["Material", "κ (W/m·K)", "T_c (℃)"],
            ["Cu", "401", "300"],
        ]
        rows_p2 = [
            ["Material", "Transport", ""],
            ["Material", "κ (W/m·K)", "T_c (℃)"],
            ["Ag", "429", "300"],
        ]
        t1 = TableNode(
            node_id="t1",
            page=1,
            rows=rows_p1,
            bbox=(60.0, 580.0, 520.0, 750.0),
            source_backend="pdfplumber-booktabs",
            header_rows=2,
            col_headers=["Material", "Transport: κ (W/m·K)", "Transport: T_c (℃)"],
        )
        t2 = TableNode(
            node_id="t2",
            page=2,
            rows=rows_p2,
            bbox=(60.0, 60.0, 520.0, 200.0),
            source_backend="pdfplumber-booktabs",
            header_rows=2,
            col_headers=["Material", "Transport: κ (W/m·K)", "Transport: T_c (℃)"],
        )
        g = DocumentGraph(
            source_path="stitch.pdf",
            tables=[t1, t2],
            metadata={"page_heights": {1: 792.0, 2: 792.0}, "page_widths": {1: 612.0, 2: 612.0}},
        )
        fused = fuse_and_order_graph(g, si_normalize=True, stitch_tables=True)
        assert len(fused.tables) == 1
        stitched = fused.tables[0]
        assert stitched.header_rows == 2
        assert stitched.stitched_pages == [1, 2]
        # Verify col_headers normalized (℃ -> °C) while preserving header_rows=2
        assert stitched.col_headers == ["Material", "Transport: κ (W/m·K)", "Transport: T_c (°C)"]
        assert len(stitched.rows) == 4
        assert stitched.rows[-1][0] == "Ag"
        assert any(e.relation == "continued_table" for e in fused.edges)

    def test_ocr_never_promotes_uppercase_blocks_to_headings(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        from superextract.graph import ingest as ingest_mod

        pdf = tmp_path / "scanned.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page(width=612, height=792)
            p.draw_rect(pymupdf.Rect(72, 72, 200, 120), color=(0, 0, 0))
            doc.save(pdf)

        monkeypatch.setattr(ingest_mod.shutil, "which", lambda name: "/usr/bin/tesseract")

        def _fake_tsv(img_path: Path, *, psm: int = 3, lang: str = "eng"):
            del img_path, psm, lang
            return [
                {
                    "block_num": 1,
                    "par_num": 1,
                    "line_num": 1,
                    "word_num": 1,
                    "left": 100,
                    "top": 100,
                    "width": 180,
                    "height": 40,
                    "conf": 0.95,
                    "text": "ALLCAPS",
                },
                {
                    "block_num": 1,
                    "par_num": 1,
                    "line_num": 1,
                    "word_num": 2,
                    "left": 300,
                    "top": 100,
                    "width": 160,
                    "height": 40,
                    "conf": 0.95,
                    "text": "TITLE",
                },
            ], None

        monkeypatch.setattr(ingest_mod, "_run_tesseract_tsv", _fake_tsv)
        g = build_raw_document_graph(pdf, ocr_min_chars=80)
        assert g.page_summaries[0].ocr_triggered is True
        assert g.nodes
        assert all(n.kind != "heading" for n in g.nodes)
        assert all(n.level is None for n in g.nodes)


class TestAdapters:
    def test_from_docling_json_bottomleft_and_table_cells(self):
        payload = {
            "pages": {"1": {"page_no": 1, "size": {"width": 612.0, "height": 792.0}}},
            "body": {
                "children": [
                    {"$ref": "#/texts/0"},
                    {"$ref": "#/texts/1"},
                    {"$ref": "#/tables/0"},
                    {"$ref": "#/texts/2"},
                ]
            },
            "texts": [
                {
                    "label": "title",
                    "text": "Docling Benchmark Paper",
                    "prov": [{"page_no": 1, "bbox": {"l": 72, "t": 740, "r": 400, "b": 710, "coord_origin": "BOTTOMLEFT"}}],
                },
                {
                    "label": "caption",
                    "text": "Table 1: Properties.",
                    "prov": [{"page_no": 1, "bbox": {"l": 72, "t": 680, "r": 300, "b": 665, "coord_origin": "BOTTOMLEFT"}}],
                },
                {
                    "label": "page_footer",
                    "text": "1",
                    "prov": [{"page_no": 1, "bbox": {"l": 300, "t": 50, "r": 312, "b": 38, "coord_origin": "BOTTOMLEFT"}}],
                },
            ],
            "tables": [
                {
                    "prov": [{"page_no": 1, "bbox": {"l": 72, "t": 650, "r": 500, "b": 520, "coord_origin": "BOTTOMLEFT"}}],
                    "captions": [{"$ref": "#/texts/1"}],
                    "data": {
                        "num_rows": 3,
                        "num_cols": 3,
                        "table_cells": [
                            {"start_row_offset_idx": 0, "end_row_offset_idx": 2, "start_col_offset_idx": 0, "end_col_offset_idx": 1, "text": "Sample", "column_header": True},
                            {"start_row_offset_idx": 0, "end_row_offset_idx": 1, "start_col_offset_idx": 1, "end_col_offset_idx": 3, "text": "Metrics", "column_header": True},
                            {"start_row_offset_idx": 1, "end_row_offset_idx": 2, "start_col_offset_idx": 1, "end_col_offset_idx": 2, "text": "Mass (g)", "column_header": True},
                            {"start_row_offset_idx": 1, "end_row_offset_idx": 2, "start_col_offset_idx": 2, "end_col_offset_idx": 3, "text": "Temp (K)", "column_header": True},
                            {"start_row_offset_idx": 2, "end_row_offset_idx": 3, "start_col_offset_idx": 0, "end_col_offset_idx": 1, "text": "S1", "column_header": False},
                            {"start_row_offset_idx": 2, "end_row_offset_idx": 3, "start_col_offset_idx": 1, "end_col_offset_idx": 2, "text": "5.0", "column_header": False},
                            {"start_row_offset_idx": 2, "end_row_offset_idx": 3, "start_col_offset_idx": 2, "end_col_offset_idx": 3, "text": "300", "column_header": False},
                        ],
                    },
                }
            ],
        }
        g = from_docling_json(payload, source_path="docling.pdf")
        assert g.backend == "docling"
        title_node = next(n for n in g.nodes if n.kind == "heading")
        # BOTTOMLEFT y0 = 792 - 740 = 52.0, y1 = 792 - 710 = 82.0
        assert title_node.bbox == (72.0, 52.0, 400.0, 82.0)
        assert g.tables[0].header_rows == 2
        assert g.tables[0].col_headers == ["Sample", "Metrics: Mass (g)", "Metrics: Temp (K)"]
        assert g.tables[0].caption == "Table 1: Properties."
        assert any(n.kind == "footer" for n in g.nodes)

    def test_from_mineru_json_html_table_and_equations(self):
        payload = [
            {"type": "text", "text_level": 1, "text": "MinerU Study", "page_idx": 0, "bbox": [50, 50, 300, 80]},
            {"type": "text", "text": "Body text with value 10 m.", "page_idx": 0, "bbox": [50, 100, 300, 130]},
            {"type": "equation", "latex": r"$$E = mc^2$$", "page_idx": 0, "bbox": [120, 150, 280, 180]},
            {
                "type": "table",
                "page_idx": 1,
                "bbox": [50, 100, 500, 300],
                "table_caption": ["Table 1. Summary"],
                "table_body": (
                    "<table><thead>"
                    "<tr><th rowspan='2'>Alloy</th><th colspan='2'>Thermal</th></tr>"
                    "<tr><th>k (W/mK)</th><th>T (K)</th></tr>"
                    "</thead><tbody>"
                    "<tr><td>CuNi</td><td>22.5</td><td>300</td></tr>"
                    "</tbody></table>"
                ),
            },
        ]
        g = from_mineru_json(payload, source_path="mineru.pdf")
        assert g.backend == "mineru"
        assert g.nodes[0].page == 1 and g.nodes[0].kind == "heading"
        eq = next(n for n in g.nodes if n.kind == "equation")
        assert eq.metadata["latex"] == r"$$E = mc^2$$"
        assert len(g.tables) == 1
        assert g.tables[0].page == 2
        assert g.tables[0].header_rows == 2
        assert g.tables[0].col_headers == ["Alloy", "Thermal: k (W/mK)", "Thermal: T (K)"]
        assert g.tables[0].rows[-1] == ["CuNi", "22.5", "300"]
        assert any(e.relation == "caption_of" for e in g.edges)

    def test_from_marker_json_tree(self):
        payload = {
            "block_type": "Document",
            "children": [
                {
                    "id": "/page/0/Page/0",
                    "block_type": "Page",
                    "bbox": [0, 0, 612, 792],
                    "children": [
                        {"block_type": "SectionHeader", "html": "<h1>Marker Title</h1>", "bbox": [72, 60, 400, 90]},
                        {"block_type": "Text", "html": "<p>First paragraph.</p>", "bbox": [72, 110, 500, 140]},
                        {
                            "block_type": "TableGroup",
                            "children": [
                                {"block_type": "Caption", "html": "<p>Table 1: Marker table</p>"},
                                {
                                    "block_type": "Table",
                                    "html": "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>",
                                },
                            ],
                        },
                    ],
                }
            ],
        }
        g = from_marker_json(payload, source_path="marker.pdf")
        assert g.backend == "marker"
        assert g.nodes[0].kind == "heading" and g.nodes[0].level == 1 and g.nodes[0].page == 1
        assert len(g.tables) == 1 and g.tables[0].caption == "Table 1: Marker table"
        assert any(e.relation == "caption_of" for e in g.edges)

    def test_from_markdown_and_from_extraction_result(self):
        md = (
            "# Main Title\n\n"
            "Intro prose.\n\n"
            "```python\n# not a heading\n| a | b |\n| --- | --- |\n```\n\n"
            "$$\na^2 + b^2 = c^2\n$$\n\n"
            "Table 1: Measurements.\n\n"
            "| Sample | Mass (g) |\n"
            "| --- | --- |\n"
            "| S1 | 12.5 |\n"
        )
        g_md = from_markdown(md)
        assert [n.kind for n in g_md.nodes] == ["heading", "paragraph", "paragraph", "equation", "caption", "table"]
        assert g_md.tables[0].caption == "Table 1: Measurements."

        er = ExtractionResult(
            backend="pymupdf",
            markdown="# Title\n\nBody.",
            table_blocks=[TableBlock(page=1, rows=[["X", "Y"], ["1", "2"]], bbox=(50, 200, 300, 300))],
            blocks=[
                DocumentBlock(page=1, kind="heading", text="# Title", bbox=(50, 50, 200, 70), level=1),
                DocumentBlock(page=1, kind="paragraph", text="Body.", bbox=(50, 90, 200, 110)),
                DocumentBlock(page=1, kind="table", text="| X | Y |\n| --- | --- |\n| 1 | 2 |", bbox=(50, 200, 300, 300)),
            ],
            page_stats=[PageStats(page=1, backend="pymupdf", char_count=12, printable_ratio=1.0, garbage_ratio=0.0, table_count=1)],
        )
        g_er = from_extraction_result(er, source_path="legacy.pdf")
        assert len(g_er.tables) == 1
        assert g_er.nodes[0].kind == "heading" and g_er.nodes[0].text == "Title"


class TestEquationOCRPlugin:
    def test_custom_visual_provider_crops_only_equations_and_rapid_probe_safe(self, tmp_path: Path):
        pdf = tmp_path / "eq_crop.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page()
            p.insert_text((72, 100), "Regular prose paragraph.", fontsize=11)
            p.insert_text((180, 200), "y = m x + b (1)", fontsize=11)
            doc.save(pdf)

        cropped_paths: list[Path] = []

        class _FakeProvider:
            name = "fake-eq-ocr"

            def available(self) -> bool:
                return True

            def recognize(self, image_path: Path, node: GraphNode) -> str | None:
                assert image_path.exists() and image_path.stat().st_size > 0
                cropped_paths.append(image_path)
                return r"$$y = m x + b \tag{1}$$"

        g = DocumentGraph(
            source_path=str(pdf),
            nodes=[
                GraphNode(node_id="p1_0", kind="paragraph", page=1, text="Regular prose paragraph.", bbox=(72, 90, 250, 110)),
                GraphNode(node_id="p1_1", kind="equation", page=1, text="y = m x + b (1)", bbox=(180, 190, 300, 210)),
            ],
        )
        enrich_graph_equations(g, pdf, provider=_FakeProvider())
        assert len(cropped_paths) == 1
        assert g.nodes[1].metadata["latex"] == r"$$y = m x + b \tag{1}$$"
        assert g.nodes[1].metadata["equation_provider"] == "fake-eq-ocr"
        assert "latex" not in g.nodes[0].metadata

        # RapidLatexOCR availability probe never crashes even if optional packages are missing
        assert isinstance(RapidLatexOCREquationProvider().available(), bool)
        assert HeuristicLatexEquationProvider().available() is True


def test_scholarly_excludes_date_lines_and_years_from_authors():
    from superextract.graph.scholarly import extract_scholarly_metadata

    g = DocumentGraph(
        source_path="date_author.pdf",
        nodes=[
            GraphNode(node_id="n1", kind="heading", page=1, text="Precision Calorimetry Title", level=1, bbox=(50, 50, 400, 80)),
            GraphNode(node_id="n2", kind="paragraph", page=1, text="Elena Vance, Marcus Chen", bbox=(50, 90, 400, 110)),
            GraphNode(node_id="n3", kind="paragraph", page=1, text="March 2026", bbox=(50, 115, 200, 130)),
            GraphNode(node_id="n4", kind="paragraph", page=1, text="Spring 2026", bbox=(50, 132, 200, 146)),
            GraphNode(node_id="n5", kind="paragraph", page=1, text="2026", bbox=(50, 148, 120, 160)),
            GraphNode(node_id="n6", kind="heading", page=1, text="Abstract", level=2, bbox=(50, 170, 200, 190)),
            GraphNode(node_id="n7", kind="paragraph", page=1, text="Sample abstract body.", bbox=(50, 195, 400, 220)),
        ],
    )
    out = extract_scholarly_metadata(g)
    assert out.bib_metadata is not None
    assert out.bib_metadata.authors == ["Elena Vance", "Marcus Chen"]
