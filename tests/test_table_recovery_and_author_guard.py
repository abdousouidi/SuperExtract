"""Targeted regression tests for page-1 author guard, table deduplication, booktabs grouping, and plausibility."""

from __future__ import annotations

from pathlib import Path
import pymupdf

from superextract.graph.fusion import _deduplicate_page_tables
from superextract.graph.ingest import _detect_heading_level_v1, build_raw_document_graph
from superextract.graph.model import TableNode
from superextract.layout.tables import extract_booktabs_tables_for_page, is_plausible_table
from superextract.layout.typography import LineData, TextBlock


def test_page1_learned_typography_does_not_promote_authors() -> None:
    line = LineData(
        text="Maryam Saeed 1, *, Yousef Alshammari 2",
        bbox=(76.5, 188.8, 479.7, 200.7),
        char_weights=[(10.0, 32, True)],
        math_chars=0,
        total_chars=32,
    )
    blk = TextBlock(
        bbox=(76.5, 188.8, 479.7, 200.7),
        lines=[line],
        text=line.text,
        dom_size=10.0,
        is_bold=True,
        math_char_ratio=0.0,
        dom_font="URWPalladioL-Bold",
    )
    learned = {("URWPalladioL-Bold", 10.0, True): 2}
    lvl = _detect_heading_level_v1(
        blk,
        line.text,
        body_font_size=10.0,
        page_idx=0,
        page_width=595.0,
        page_height=842.0,
        top_title_state={"emitted_h1": True, "second_heading_size": 10.0},
        body_font_family="URWPalladioL-Roma",
        learned_heading_styles=learned,
    )
    assert lvl is None

    # Numbered section heading on page 1 using the same learned style IS still promoted.
    intro_line = LineData(
        text="1. Introduction",
        bbox=(76.5, 500.0, 200.0, 512.0),
        char_weights=[(10.0, 14, True)],
        math_chars=0,
        total_chars=14,
    )
    intro_blk = TextBlock(
        bbox=(76.5, 500.0, 200.0, 512.0),
        lines=[intro_line],
        text=intro_line.text,
        dom_size=10.0,
        is_bold=True,
        math_char_ratio=0.0,
        dom_font="URWPalladioL-Bold",
    )
    intro_lvl = _detect_heading_level_v1(
        intro_blk,
        intro_line.text,
        body_font_size=10.0,
        page_idx=0,
        page_width=595.0,
        page_height=842.0,
        top_title_state={"emitted_h1": True, "second_heading_size": 10.0},
        body_font_family="URWPalladioL-Roma",
        learned_heading_styles=learned,
    )
    assert intro_lvl == 2


def test_disjoint_bbox_tables_with_identical_cells_not_deduplicated() -> None:
    t1 = TableNode(
        node_id="t1",
        page=4,
        bbox=(60.0, 54.0, 552.0, 227.0),
        rows=[["Parameter", "Value", "Unit"], ["Thickness", "100", "nm"], ["Bandgap", "3.2", "eV"]],
        source_backend="pymupdf",
    )
    t2 = TableNode(
        node_id="t2",
        page=4,
        bbox=(60.0, 261.0, 552.0, 434.0),
        rows=[["Parameter", "Value", "Unit"], ["Thickness", "100", "nm"], ["Bandgap", "3.2", "eV"]],
        source_backend="pymupdf",
    )
    kept = _deduplicate_page_tables([t1, t2], page_width=612.0, page_height=792.0)
    assert len(kept) == 2


def test_is_plausible_table_rejects_false_positive_patterns() -> None:
    # 1. Double-struck ROOT stats box
    assert not is_plausible_table(
        [["BBEESSIIIIII MMeeaann 115544..99", "BBEESSIIIIII"], ["", "EEnnttrriieess 2200000000"]],
        source_backend="pdfplumber",
    )
    # 2. Appendix TOC without header
    assert not is_plausible_table(
        [["5 Conclusions", "10"], ["A Implementation details", "12"], ["B Hyperparameters", "14"], ["C Proofs", "16"]],
        source_backend="pdfplumber-booktabs",
    )
    # 3. DOI / bibliography slice in text-fallback
    assert not is_plausible_table(
        [["oi.org/10", ".1136", "/gut.32.5.46"], ["Smith J", "PMID: 12345", "et al."]],
        source_backend="pdfplumber-text",
    )
    # Numeric matrices are valid scientific tables.
    assert is_plausible_table(
        [["0 1", "2"], ["10 10", "10"], ["20 30", "40"], ["50 60", "70"]],
        source_backend="pdfplumber-booktabs",
    )


def test_booktabs_ignores_running_header_rule_and_outer_box_edges(tmp_path: Path) -> None:
    pdf_path = tmp_path / "outer_box_and_header.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Running header rule at y=35
    page.draw_line((45, 35), (550, 35))
    page.insert_text((45, 30), "Journal Header")
    page.insert_text((45, 110), "Table 1 | Sample properties")

    # Outer-box framed horizontal-rule table (y=130..230), no interior vertical dividers
    page.draw_rect(pymupdf.Rect(45, 130, 550, 230))
    page.draw_line((45, 155), (550, 155))
    for col_x, hdr in [(60, "Material"), (240, "Bandgap (eV)"), (420, "Mobility")]:
        page.insert_text((col_x, 147), hdr)
    rows = [("MAPbI3", "1.55", "25"), ("FAPbI3", "1.48", "32"), ("CsPbBr3", "2.30", "18")]
    for idx, (m, bg, mob) in enumerate(rows):
        y = 175 + idx * 20
        page.insert_text((60, y), m)
        page.insert_text((240, y), bg)
        page.insert_text((420, y), mob)
    doc.save(str(pdf_path))
    doc.close()

    doc2 = pymupdf.open(str(pdf_path))
    bt = extract_booktabs_tables_for_page(doc2[0], 1, [])
    doc2.close()
    assert len(bt) == 1
    assert len(bt[0].rows) == 4
    assert bt[0].rows[0] == ["Material", "Bandgap (eV)", "Mobility"]


def test_roman_numeral_caption_rescue(tmp_path: Path) -> None:
    pdf_path = tmp_path / "roman_caption.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((60, 70), "TABLE I. Structural parameters of silicon clathrates.")
    headers = ["Structure", "Space Group", "Atoms", "k-mesh"]
    xs = [65, 175, 300, 390]
    for x, h in zip(xs, headers):
        page.insert_text((x, 95), h)
    data = [
        ["d-Si", "Fd-3m", "2", "12x12x12"],
        ["Si-II", "Fd-3m", "34", "6x6x6"],
        ["Si-I", "Pm-3n", "46", "4x4x4"],
    ]
    for r_i, row in enumerate(data):
        y = 115 + r_i * 18
        for x, val in zip(xs, row):
            page.insert_text((x, y), val)
    page.insert_text((60, 210), "In this work we investigated the thermal conductivity of all structures in detail across temperatures.")
    doc.save(str(pdf_path))
    doc.close()

    graph = build_raw_document_graph(pdf_path, mode="auto")
    assert len(graph.tables) >= 1
    assert any(
        len(t.rows) == 4 and len(t.rows[0]) == 4 and t.rows[0][0] == "Structure"
        for t in graph.tables
    )


def test_enspace_caption_rescue_and_continued_midpage_stitching() -> None:
    from superextract.graph.fusion import fuse_and_order_graph
    from superextract.graph.ingest import _RESCUE_TABLE_CAP_RE
    from superextract.graph.model import DocumentGraph, GraphNode, PageGraphSummary

    assert _RESCUE_TABLE_CAP_RE.match("Table 1\u2002Predicted proportion of women")

    t1 = TableNode(
        node_id="t1",
        page=1,
        bbox=(50.0, 50.0, 520.0, 440.0),
        rows=[["Characteristic", "Group A", "Group B"], ["Age", "32", "35"]],
        source_backend="visibility-grid",
    )
    t2 = TableNode(
        node_id="t2",
        page=2,
        bbox=(50.0, 50.0, 520.0, 420.0),
        rows=[["Characteristic", "Group A", "Group B"], ["BMI", "24", "25"]],
        source_backend="visibility-grid",
    )
    cap2 = GraphNode(
        node_id="c2",
        kind="caption",
        page=2,
        text="TABLE 1 | (Continued)",
        bbox=(50.0, 30.0, 220.0, 42.0),
    )
    graph = DocumentGraph(
        source_path="dummy.pdf",
        backend="superextract-auto",
        nodes=[cap2],
        tables=[t1, t2],
        page_summaries=[
            PageGraphSummary(
                page=1, width=595.0, height=782.0, backend="pymupdf", char_count=100, printable_ratio=1.0, garbage_ratio=0.0
            ),
            PageGraphSummary(
                page=2, width=595.0, height=782.0, backend="pymupdf", char_count=100, printable_ratio=1.0, garbage_ratio=0.0
            ),
        ],
    )
    fused = fuse_and_order_graph(graph, si_normalize=False, stitch_tables=True)
    assert len(fused.tables) == 1
    assert len(fused.tables[0].rows) == 3
    assert fused.tables[0].stitched_pages == [1, 2]



def test_table_plausibility_keeps_figure_references() -> None:
    assert is_plausible_table(
        [["Sample", "Image"], ["A", "Fig. 1"], ["B", "Fig. 2"]],
        source_backend="pymupdf",
    )
