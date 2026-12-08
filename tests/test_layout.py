"""Comprehensive tests for superextract.layout (typography, XY-cut columns, tables)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from superextract.backends.base import PageExtraction, PageStats, TableBlock
from superextract.backends.pymupdf_backend import PyMuPDFBackend
from superextract.layout.columns import LayoutItem, order_layout_items_xycut
from superextract.layout.tables import (
    extract_booktabs_tables_for_page,
    fuse_page_tables,
    page_has_table_cues,
    stitch_multipage_tables,
    table_quality_score,
)
from superextract.layout.typography import (
    LineData,
    TextBlock,
    classify_block_kind,
    spans_to_line_text,
)
from superextract.normalize import markdown_table


class TestScientificTypography:
    def test_spans_superscripts_subscripts_and_footnotes(self):
        # Unit + power superscripts: 10⁻³, m², m/s²
        spans_power = [
            {"text": "Flux 10", "size": 11.0, "flags": 0, "bbox": (72, 90, 110, 102), "origin": (72, 100)},
            {"text": "-3", "size": 7.0, "flags": 1, "bbox": (110.5, 86, 118, 94), "origin": (110.5, 95)},
            {"text": "m", "size": 11.0, "flags": 0, "bbox": (122, 90, 130, 102), "origin": (122, 100)},
            {"text": "2", "size": 7.0, "flags": 0, "bbox": (130.5, 86, 134, 94), "origin": (130.5, 95)},
            {"text": "at m/s", "size": 11.0, "flags": 0, "bbox": (138, 90, 170, 102), "origin": (138, 100)},
            {"text": "2", "size": 7.0, "flags": 0, "bbox": (170.5, 86, 174, 94), "origin": (170.5, 95)},
        ]
        line = spans_to_line_text(spans_power)
        assert "10⁻³" in line
        assert "m²" in line
        assert "m/s²" in line

        # Chemical subscripts: CO₂ and H₂O (including tight post-subscript continuation)
        spans_chem = [
            {"text": "Gas CO", "size": 11.0, "flags": 0, "bbox": (72, 120, 110, 132), "origin": (72, 130)},
            {"text": "2", "size": 7.0, "flags": 0, "bbox": (110.5, 127, 114.5, 136), "origin": (110.5, 134)},
            {"text": "and H", "size": 11.0, "flags": 0, "bbox": (120, 120, 150, 132), "origin": (120, 130)},
            {"text": "2", "size": 7.0, "flags": 0, "bbox": (150.2, 127, 154.0, 136), "origin": (150.2, 134)},
            {"text": "O", "size": 11.0, "flags": 0, "bbox": (155.8, 120, 164.0, 132), "origin": (155.8, 130)},
        ]
        chem_line = spans_to_line_text(spans_chem)
        assert "CO₂" in chem_line
        assert "H₂O" in chem_line
        assert "H₂ O" not in chem_line

        # Footnote separation: "method" + raised "1" -> "method¹" (not "method1")
        spans_footnote = [
            {"text": "The proposed method", "size": 11.0, "flags": 0, "bbox": (72, 150, 175, 162), "origin": (72, 160)},
            {"text": "1", "size": 7.0, "flags": 1, "bbox": (175.5, 146, 179.5, 154), "origin": (175.5, 155)},
            {"text": "works well.", "size": 11.0, "flags": 0, "bbox": (184, 150, 240, 162), "origin": (184, 160)},
        ]
        fn_line = spans_to_line_text(spans_footnote)
        assert "method¹" in fn_line
        assert "method1" not in fn_line

    def test_inline_monospace_style_toggle(self):
        spans = [
            {"text": "Call", "size": 11.0, "flags": 0, "font": "Helvetica", "bbox": (72, 90, 92, 102)},
            {"text": "extract_pdf()", "size": 10.5, "flags": 8, "font": "Courier", "bbox": (96, 90, 165, 102)},
            {"text": "now.", "size": 11.0, "flags": 0, "font": "Helvetica", "bbox": (170, 90, 195, 102)},
        ]
        assert spans_to_line_text(spans, preserve_inline_styles=False) == "Call extract_pdf() now."
        assert spans_to_line_text(spans, preserve_inline_styles=True) == "Call `extract_pdf()` now."

    def test_pdf_baseline_shifted_scripts_end_to_end(self, tmp_path: Path):
        pdf = tmp_path / "scientific_scripts.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page(width=612, height=792)
            # Line 1: 10⁻³, m², m/s²
            p.insert_text((72, 100), "Rate 10", fontname="helv", fontsize=11)
            p.insert_text((109, 95), "-3", fontname="helv", fontsize=7)
            p.insert_text((120, 100), "area 5 m", fontname="helv", fontsize=11)
            p.insert_text((164, 95), "2", fontname="helv", fontsize=7)
            p.insert_text((174, 100), "accel 9.8 m/s", fontname="helv", fontsize=11)
            p.insert_text((241, 95), "2", fontname="helv", fontsize=7)

            # Line 2: CO₂, H₂O
            p.insert_text((72, 130), "Species CO", fontname="helv", fontsize=11)
            p.insert_text((129, 134), "2", fontname="helv", fontsize=7)
            p.insert_text((138, 130), "and H", fontname="helv", fontsize=11)
            p.insert_text((167, 134), "2", fontname="helv", fontsize=7)
            p.insert_text((172, 130), "O vapor.", fontname="helv", fontsize=11)

            # Line 3: footnote marker on prose word
            p.insert_text((72, 160), "Our calibration method", fontname="helv", fontsize=11)
            p.insert_text((185, 155), "1", fontname="helv", fontsize=7)
            p.insert_text((194, 160), "converges rapidly.", fontname="helv", fontsize=11)
            doc.save(pdf)

        res = PyMuPDFBackend().extract(pdf)
        assert "10⁻³" in res.markdown
        assert "m²" in res.markdown
        assert "m/s²" in res.markdown
        assert "CO₂" in res.markdown
        assert "H₂O" in res.markdown
        assert "method¹" in res.markdown
        assert "method1" not in res.markdown

    def test_classify_block_kind(self):
        cap_blk = TextBlock(
            bbox=(72, 200, 350, 214),
            lines=[LineData("Table 1: Measured densities.", (72, 200, 350, 214), [(10.0, 24, False)])],
            text="Table 1: Measured densities.",
            dom_size=10.0,
            is_bold=False,
        )
        assert classify_block_kind(cap_blk, body_font_size=11.0) == "caption"

        fig_blk = TextBlock(
            bbox=(72, 240, 350, 254),
            lines=[LineData("Fig. 2. Thermal profile.", (72, 240, 350, 254), [(10.0, 20, False)])],
            text="Fig. 2. Thermal profile.",
            dom_size=10.0,
            is_bold=False,
        )
        assert classify_block_kind(fig_blk, body_font_size=11.0) == "caption"

        math_font_blk = TextBlock(
            bbox=(180, 300, 420, 320),
            lines=[LineData("E = mc^2", (180, 300, 420, 320), [(11.0, 6, False)], math_chars=5, total_chars=6)],
            text="E = mc^2",
            dom_size=11.0,
            is_bold=False,
            math_char_ratio=5 / 6,
        )
        assert classify_block_kind(math_font_blk, body_font_size=11.0) == "equation"

        numbered_eq_blk = TextBlock(
            bbox=(160, 340, 450, 356),
            lines=[LineData("F = ma (1)", (160, 340, 450, 356), [(11.0, 8, False)])],
            text="F = ma (1)",
            dom_size=11.0,
            is_bold=False,
        )
        assert classify_block_kind(numbered_eq_blk, body_font_size=11.0, page_width=612.0) == "equation"

        head_blk = TextBlock(
            bbox=(72, 80, 320, 100),
            lines=[LineData("1. Introduction", (72, 80, 320, 100), [(15.0, 14, True)])],
            text="1. Introduction",
            dom_size=15.0,
            is_bold=True,
        )
        assert classify_block_kind(head_blk, body_font_size=11.0) == "heading"

        para_blk = TextBlock(
            bbox=(72, 400, 520, 440),
            lines=[LineData("Standard body paragraph prose.", (72, 400, 520, 440), [(11.0, 28, False)])],
            text="Standard body paragraph prose.",
            dom_size=11.0,
            is_bold=False,
        )
        assert classify_block_kind(para_blk, body_font_size=11.0) == "paragraph"


class TestRecursiveXYCutColumns:
    def test_three_column_xycut_reading_order_unit(self):
        items = [
            LayoutItem("text", (40, 40, 570, 70), 1, "TITLE"),
            # Deliberately scrambled across 3 columns
            LayoutItem("text", (400, 110, 560, 140), 2, "C3_1"),
            LayoutItem("text", (40, 110, 190, 140), 2, "C1_1"),
            LayoutItem("text", (220, 160, 370, 190), 2, "C2_2"),
            LayoutItem("text", (40, 160, 190, 190), 2, "C1_2"),
            LayoutItem("text", (400, 160, 560, 190), 2, "C3_2"),
            LayoutItem("text", (220, 110, 370, 140), 2, "C2_1"),
            LayoutItem("text", (40, 240, 570, 270), 1, "FOOTER"),
        ]
        ordered, cols = order_layout_items_xycut(items, page_width=612.0, page_height=792.0)
        assert cols == 3
        assert [it.payload for it in ordered] == [
            "TITLE",
            "C1_1",
            "C1_2",
            "C2_1",
            "C2_2",
            "C3_1",
            "C3_2",
            "FOOTER",
        ]
        col_map = {it.payload: it.column for it in ordered}
        assert col_map["TITLE"] is None
        assert col_map["FOOTER"] is None
        assert col_map["C1_1"] == 1 and col_map["C1_2"] == 1
        assert col_map["C2_1"] == 2 and col_map["C2_2"] == 2
        assert col_map["C3_1"] == 3 and col_map["C3_2"] == 3

    def test_three_column_pdf_end_to_end(self, tmp_path: Path):
        pdf = tmp_path / "three_col.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page(width=612, height=792)
            p.insert_text((45, 55), "Full Width Three-Column Conference Newsletter Title", fontname="hebo", fontsize=16)
            # Column 1 (x=40..185)
            p.insert_text((40, 110), "COL1_ALPHA first block.", fontsize=10)
            p.insert_text((40, 155), "COL1_BETA second block.", fontsize=10)
            # Column 2 (x=225..370)
            p.insert_text((225, 110), "COL2_GAMMA first block.", fontsize=10)
            p.insert_text((225, 155), "COL2_DELTA second block.", fontsize=10)
            # Column 3 (x=410..560)
            p.insert_text((410, 110), "COL3_EPSILON first block.", fontsize=10)
            p.insert_text((410, 155), "COL3_ZETA second block.", fontsize=10)
            # Spanning footer
            p.insert_text(
                (45, 240),
                "Full width concluding summary sentence spanning across all three columns.",
                fontsize=10,
            )
            doc.save(pdf)

        res = PyMuPDFBackend().extract(pdf)
        md = res.markdown
        order_markers = [
            "Full Width Three-Column",
            "COL1_ALPHA",
            "COL1_BETA",
            "COL2_GAMMA",
            "COL2_DELTA",
            "COL3_EPSILON",
            "COL3_ZETA",
            "Full width concluding",
        ]
        positions = [md.index(m) for m in order_markers]
        assert positions == sorted(positions)
        assert res.page_stats[0].columns_detected == 3

    def test_asymmetric_sidebar_layout(self):
        # Left sidebar width = 120 (x=40..160), wide main column width = 370 (x=200..570)
        # Main column is 70% of content width (> 0.62), must NOT be misclassified as spanning!
        items = [
            LayoutItem("text", (40, 40, 570, 65), 1, "BANNER"),
            LayoutItem("text", (200, 100, 570, 140), 3, "MAIN_1"),
            LayoutItem("text", (40, 100, 160, 130), 2, "SIDE_1"),
            LayoutItem("text", (200, 160, 570, 200), 3, "MAIN_2"),
            LayoutItem("text", (40, 150, 160, 180), 2, "SIDE_2"),
        ]
        ordered, cols = order_layout_items_xycut(items, page_width=612.0, page_height=792.0)
        assert cols == 2
        assert [it.payload for it in ordered] == ["BANNER", "SIDE_1", "SIDE_2", "MAIN_1", "MAIN_2"]


class TestModularTables:
    def test_page_has_table_cues(self, tmp_path: Path):
        pdf = tmp_path / "cues.pdf"
        with pymupdf.open() as doc:
            # Page 1: clean prose only -> False
            p1 = doc.new_page()
            p1.insert_text((72, 100), "Just a clean prose paragraph with no tables or lines.", fontsize=11)

            # Page 2: booktabs horizontal lines -> True when uncovered, False when covered by high-score table
            p2 = doc.new_page()
            shape = p2.new_shape()
            for y in (100, 120, 160):
                shape.draw_line((72, y), (420, y))
            shape.finish(color=(0, 0, 0), width=1)
            shape.commit()
            p2.insert_text((78, 114), "Name", fontsize=10)
            p2.insert_text((240, 114), "Score", fontsize=10)
            p2.insert_text((78, 145), "Model A", fontsize=10)
            p2.insert_text((240, 145), "98.5", fontsize=10)

            # Page 3: "Table 1" caption with no vector lines -> True when existing_tables empty
            p3 = doc.new_page()
            p3.insert_text((72, 100), "Table 1. Summary of measurements without rules.", fontsize=11)
            doc.save(pdf)

        with pymupdf.open(pdf) as doc:
            assert page_has_table_cues(doc[0], []) is False
            assert page_has_table_cues(doc[1], []) is True

            # Covered by a high-quality existing table -> False
            good_tb = TableBlock(
                page=2,
                rows=[["Name", "Score"], ["Model A", "98.5"]],
                bbox=(70.0, 98.0, 422.0, 162.0),
                source_backend="pymupdf",
            )
            assert table_quality_score(good_tb.rows) >= 0.88
            assert page_has_table_cues(doc[1], [good_tb]) is False

            # Existing table with low quality score (< 0.88) -> True
            weak_tb = TableBlock(
                page=2,
                rows=[["Name", "Score", ""], ["Model A", "", ""]],
                bbox=(70.0, 98.0, 422.0, 162.0),
                source_backend="pymupdf",
            )
            assert table_quality_score(weak_tb.rows) < 0.88
            assert page_has_table_cues(doc[1], [weak_tb]) is True

            # Caption cue page -> True when no existing tables, False once a good table exists
            assert page_has_table_cues(doc[2], []) is True
            assert page_has_table_cues(doc[2], [good_tb]) is False

    def test_extract_booktabs_tables_for_page(self, tmp_path: Path):
        pdf = tmp_path / "booktabs.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page(width=612, height=792)
            p.insert_text((72, 70), "Introductory text.", fontsize=11)
            shape = p.new_shape()
            for y in (100, 122, 170):
                shape.draw_line((72, y), (430, y))
            shape.finish(color=(0, 0, 0), width=1)
            shape.commit()
            rows = [
                ("Material", "Density", "Temp"),
                ("Copper", "8.96", "300 K"),
                ("Silicon", "2.33", "300 K"),
            ]
            ys = [115, 138, 160]
            for r_idx, (c0, c1, c2) in enumerate(rows):
                p.insert_text((78, ys[r_idx]), c0, fontsize=10)
                p.insert_text((210, ys[r_idx]), c1, fontsize=10)
                p.insert_text((340, ys[r_idx]), c2, fontsize=10)
            doc.save(pdf)

        with pymupdf.open(pdf) as doc:
            found = extract_booktabs_tables_for_page(doc[0], 1, existing_bboxes=[])
            assert len(found) == 1
            assert found[0].rows == [
                ["Material", "Density", "Temp"],
                ["Copper", "8.96", "300 K"],
                ["Silicon", "2.33", "300 K"],
            ]
            assert found[0].bbox is not None

            # Already covered bbox is skipped cleanly
            skipped = extract_booktabs_tables_for_page(doc[0], 1, existing_bboxes=[found[0].bbox])
            assert skipped == []

    def test_stitch_multipage_tables_header_repeat_and_continued(self):
        rows_p1 = [["Sample", "Mass", "Yield"], ["S1", "10 g", "91%"], ["S2", "12 g", "93%"]]
        rows_p2 = [["Sample", "Mass", "Yield"], ["S3", "14 g", "95%"], ["S4", "15 g", "96%"]]
        rows_p3 = [["S5", "16 g", "97%"]]

        tb1 = TableBlock(page=1, rows=[list(r) for r in rows_p1], bbox=(60, 560, 540, 740))
        tb2 = TableBlock(page=2, rows=[list(r) for r in rows_p2], bbox=(60, 60, 540, 730))
        tb3 = TableBlock(page=3, rows=[list(r) for r in rows_p3], bbox=(60, 80, 540, 210))

        pe1 = PageExtraction(
            page=1,
            markdown=f"Intro prose.\n\n{markdown_table(rows_p1)}",
            tables=[tb1],
            stats=PageStats(1, "pymupdf", 100, 1.0, 0.0, table_count=1),
        )
        pe2 = PageExtraction(
            page=2,
            markdown=markdown_table(rows_p2),
            tables=[tb2],
            stats=PageStats(2, "pymupdf", 100, 1.0, 0.0, table_count=1),
        )
        pe3 = PageExtraction(
            page=3,
            markdown=f"Table 1 (continued)\n\n{markdown_table(rows_p3)}\n\nTrailing discussion.",
            tables=[tb3],
            stats=PageStats(3, "pymupdf", 100, 1.0, 0.0, table_count=1),
        )

        stitched = stitch_multipage_tables([pe1, pe2, pe3], {1: 792.0, 2: 792.0, 3: 792.0})
        assert stitched == 2
        assert len(pe1.tables) == 1
        assert len(pe2.tables) == 0
        assert len(pe3.tables) == 0
        # Duplicate header from page 2 skipped; continuation row from page 3 appended!
        assert pe1.tables[0].rows == [
            ["Sample", "Mass", "Yield"],
            ["S1", "10 g", "91%"],
            ["S2", "12 g", "93%"],
            ["S3", "14 g", "95%"],
            ["S4", "15 g", "96%"],
            ["S5", "16 g", "97%"],
        ]
        assert "| S5 | 16 g | 97% |" in pe1.markdown
        assert "| S3 |" not in pe2.markdown
        assert "| S5 |" not in pe3.markdown
        assert "Trailing discussion." in pe3.markdown

    def test_stitch_does_not_merge_unrelated_tables(self):
        rows_a = [["A", "B"], ["1", "2"]]
        rows_b = [["A", "B"], ["3", "4"]]
        # Table on page 1 ends high up (y1 = 300 < 0.72 * 792) -> should NOT stitch
        pe1 = PageExtraction(
            page=1,
            markdown=markdown_table(rows_a),
            tables=[TableBlock(page=1, rows=rows_a, bbox=(60, 100, 500, 300))],
        )
        pe2 = PageExtraction(
            page=2,
            markdown=markdown_table(rows_b),
            tables=[TableBlock(page=2, rows=rows_b, bbox=(60, 80, 500, 220))],
        )
        assert stitch_multipage_tables([pe1, pe2], {1: 792.0, 2: 792.0}) == 0
        assert len(pe1.tables) == 1 and len(pe2.tables) == 1

    def test_fuse_page_tables_replaces_and_places_in_order(self):
        weak_rows = [["Metric", "Val", ""], ["Alpha", "", ""]]
        strong_rows = [["Metric", "Val"], ["Alpha", "42"]]
        unmatched_rows = [["X", "Y"], ["10", "20"]]

        pe = PageExtraction(
            page=1,
            markdown=(
                f"Intro.\n\n{markdown_table(weak_rows)}\n\n"
                "X Y\n10 20\n\nConclusion."
            ),
            tables=[TableBlock(page=1, rows=weak_rows, bbox=(50, 100, 300, 200), source_backend="pymupdf")],
            stats=PageStats(1, "pymupdf", 50, 1.0, 0.0, table_count=1),
        )
        candidates = [
            TableBlock(page=1, rows=strong_rows, bbox=(50, 100, 300, 200), source_backend="pdfplumber"),
            TableBlock(page=1, rows=unmatched_rows, bbox=(50, 300, 300, 400), source_backend="pdfplumber"),
        ]
        fuse_page_tables(pe, candidates)
        assert len(pe.tables) == 2
        assert pe.tables[0].rows == strong_rows
        assert pe.tables[1].rows == unmatched_rows
        assert "| Alpha | 42 |" in pe.markdown
        assert pe.markdown.index("| 10 | 20 |") < pe.markdown.index("Conclusion.")
