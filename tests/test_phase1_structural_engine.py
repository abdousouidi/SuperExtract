"""Regression and unit tests for Phase 1 structural generalization & conservation laws."""

from __future__ import annotations

from pathlib import Path
import re

import pymupdf
import pytest

from superextract.eval.metrics import table_html_teds, tables_macro_html_teds
from superextract.graph.conservation import audit_graph_conservation
from superextract.graph.model import (
    DocumentGraph,
    GraphNode,
    MeasurementRecord,
    TableCellNode,
    TableNode,
)
from superextract.layout.tables import (
    _solve_column_intervals,
    apply_row_role_structure,
    classify_table_rows,
    extract_booktabs_tables_for_page,
    extract_rotated_tables_for_page,
)
from superextract.layout.visibility_grid import _has_gutter_prose_bleed, _page_zone_bands
from superextract.metrology.verifier import calibrate_and_verify_graph


def test_solve_column_intervals_breaks_single_linkage_chaining() -> None:
    """One wide label row must not chain a text stub column into a numeric column."""
    phrase_rows = [
        [(50.0, 105.0, "Parameter"), (150.0, 175.0, "ITO"), (230.0, 265.0, "TiO2")],
        [(50.0, 118.0, "Thickness (nm)"), (150.0, 162.0, "50"), (230.0, 242.0, "50")],
        [(50.0, 115.0, "Bandgap (eV)"), (150.0, 172.0, "3.50"), (230.0, 252.0, "3.20")],
        [(50.0, 149.0, "Capture cross section (cm2)"), (150.0, 178.0, "1.0e-15"), (230.0, 258.0, "1.0e-15")],
        [(50.0, 92.0, "χ (eV)"), (150.0, 172.0, "4.00"), (230.0, 252.0, "4.26")],
    ]
    cols = _solve_column_intervals(phrase_rows, min_gap=2.0)
    assert len(cols) == 3
    assert cols[0][1] < 149.5
    assert cols[1][0] >= 149.5


def test_classify_and_apply_row_roles_pops_caption_and_absorbs_unit_row() -> None:
    """Swallowed Table N caption is popped and row-2 [unit] row is fused into col_headers."""
    rows = [
        ["Table 1 Energy densities of ASSLSBs", "", "", ""],
        ["Battery design", "Capacity", "Average voltage", "Energy density"],
        ["", "[mAh \xadg−1]", "[V]", "[Wh \xadkg−1]"],
        ["MoS6-CNT20 | Li6PS5Cl | Li", "1034.32", "3.1", "1640"],
        ["Li2S | PEO | Li", "1133", "", "416"],
        ["a All capacities normalized by active mass.", "", "", ""],
    ]
    roles = classify_table_rows(rows, header_rows=1)
    assert roles == [
        "CAPTION",
        "LEAF_HEADER",
        "UNIT_ROW",
        "DATA_ROW",
        "DATA_ROW",
        "FOOTNOTE",
    ]
    tbl = TableNode(
        node_id="t1",
        page=7,
        rows=rows,
        cells=[
            TableCellNode(row=r_i, col=c_i, text=v)
            for r_i, r in enumerate(rows)
            for c_i, v in enumerate(r)
        ],
        header_rows=1,
    )
    apply_row_role_structure(tbl)
    assert tbl.caption == "Table 1 Energy densities of ASSLSBs"
    assert tbl.header_rows == 2
    assert tbl.col_headers == [
        "Battery design",
        "Capacity [mAh g−1]",
        "Average voltage [V]",
        "Energy density [Wh kg−1]",
    ]
    assert len(tbl.rows) == 4
    assert tbl.metadata["footnotes"][0]["marker"] == "a"


def test_adjacent_booktabs_tables_split_across_empty_gap(tmp_path: Path) -> None:
    """Two stacked booktabs tables with an empty inter-table gap must not merge."""
    pdf_path = tmp_path / "stacked_booktabs.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=790)
    # Table 1 rules + text
    for y in (60, 82, 130):
        pg.draw_line((160, y), (520, y))
    pg.insert_text((165, 74), "Param        A      B")
    pg.insert_text((165, 98), "Thick (nm)   50     80")
    pg.insert_text((165, 114), "Eg (eV)      3.5    1.3")
    # Side-margin caption + Table 2 rules + text
    pg.insert_text((45, 175), "Table 2 Second table")
    for y in (170, 192, 240):
        pg.draw_line((160, y), (520, y))
    pg.insert_text((165, 184), "Defect       A      B")
    pg.insert_text((165, 208), "Type         N      P")
    pg.insert_text((165, 224), "Energy (eV)  0.2    0.4")
    doc.save(str(pdf_path))
    doc.close()

    with pymupdf.open(str(pdf_path)) as rdoc:
        bts = extract_booktabs_tables_for_page(rdoc[0], 1, [])
    assert len(bts) == 2


def test_rotated_mixed_orientation_extraction_synthetic(tmp_path: Path) -> None:
    """Mixed-orientation page with horizontal prose + 90-deg CCW table recovers the rotated table."""
    pdf_path = tmp_path / "mixed_orient.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=790)
    # Horizontal prose on right half
    for idx in range(12):
        pg.insert_text((310, 80 + idx * 16), f"Horizontal body text line {idx} explaining experimental setup.")
    # Vertical (90-deg CCW) booktabs table on left half (y=500..100, x=80..220)
    for x in (85, 110, 175):
        pg.draw_line((x, 120), (x, 520))
    rows_v = [
        ("Sample", "Voc (V)", "Jsc (mA/cm2)", "PCE (%)"),
        ("Ref", "1.12", "22.4", "18.5"),
        ("Treated", "1.18", "24.1", "21.3"),
        ("Control", "1.05", "20.8", "16.2"),
    ]
    col_ys = [480, 380, 270, 160]
    row_xs = [102, 128, 146, 164]
    for rx, rvals in zip(row_xs, rows_v):
        for cy, val in zip(col_ys, rvals):
            pg.insert_text((rx, cy), val, rotate=90)
    doc.save(str(pdf_path))
    doc.close()

    with pymupdf.open(str(pdf_path)) as rdoc:
        rts = extract_rotated_tables_for_page(rdoc, 0, rdoc[0], 1, [])
        assert len(rts) >= 1
        rt = rts[0]
        assert len(rt.rows) >= 3
        flat = " ".join(" ".join(r) for r in rt.rows)
        assert "21.3" in flat
        # Verify mapped bbox lands on original page region
        for c in rt.cells:
            if "21.3" in c.text and c.bbox is not None:
                clip_txt = rdoc[0].get_text(
                    "text",
                    clip=pymupdf.Rect(c.bbox[0] - 4, c.bbox[1] - 4, c.bbox[2] + 4, c.bbox[3] + 4),
                )
                assert "21.3" in clip_txt


@pytest.mark.skipif(
    not Path("results/holdout_2026/inputs/pv_exp.pdf").is_file(),
    reason="pv_exp.pdf fixture not present",
)
def test_pv_exp_p6_rotated_table_and_grounding() -> None:
    """Real mixed-orientation page pv_exp.pdf p6 recovers Table 1 with grounded cell bboxes."""
    with pymupdf.open("results/holdout_2026/inputs/pv_exp.pdf") as doc:
        pg = doc[5]
        rts = extract_rotated_tables_for_page(doc, 5, pg, 6, [])
        assert len(rts) >= 1
        rt = rts[0]
        assert len(rt.rows) >= 6
        grounded = 0
        for c in rt.cells:
            if not c.is_header and c.bbox is not None:
                m = re.search(r"\d+\.\d+", c.text)
                if m:
                    clip_txt = pg.get_text(
                        "text",
                        clip=pymupdf.Rect(c.bbox[0] - 5, c.bbox[1] - 5, c.bbox[2] + 5, c.bbox[3] + 5),
                    )
                    if m.group(0) in clip_txt:
                        grounded += 1
        assert grounded >= 5


def test_visibility_zone_bands_and_prose_bleed_guard(tmp_path: Path) -> None:
    """Full-width top table must not erase lower two-column gutter in visibility_grid."""
    pdf_path = tmp_path / "twocol_below_table.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=790)
    # Top full-width block
    pg.insert_text((50, 80), "Full-width Table 1 header spanning across the entire top width of the page.")
    pg.insert_text((50, 100), "Row 1 full-width table content spanning from left margin to right margin.")
    # Lower two-column blocks
    pg.insert_textbox(
        pymupdf.Rect(50, 420, 290, 620),
        "\n".join(f"Left column prose sentence {idx} about battery cost." for idx in range(5)),
    )
    pg.insert_textbox(
        pymupdf.Rect(320, 420, 545, 620),
        "\n".join(f"Right column table row {idx}   45   80   100" for idx in range(5)),
    )
    doc.save(str(pdf_path))
    doc.close()

    with pymupdf.open(str(pdf_path)) as rdoc:
        zones = _page_zone_bands(rdoc[0], 595.0, 790.0)
    assert len(zones) >= 2
    assert any(z[2] < 310.0 for z in zones)
    assert any(z[0] > 280.0 for z in zones)

    bad_node = TableNode(
        node_id="bad_vis",
        page=1,
        rows=[
            ["Text", "2015", "2016"],
            ["promoting a shift from reliance on fossil fuels across the sector", "45", "80"],
            ["which has historically been dominated by imported lithium carbonate", "63", "59"],
            ["leading to substantial volatility in cathode precursor pricing", "100", "100"],
        ],
    )
    assert _has_gutter_prose_bleed(bad_node) is True


def test_contaminated_property_penalty_and_conservation_audit() -> None:
    """Verifier penalizes 'Thickness 50' and conservation audit flags silent drops/unresolved captions."""
    tbl = TableNode(
        node_id="t_silent",
        page=2,
        rows=[
            ["Design", "Capacity [mAh/g]", "Energy [Wh/kg]"],
            ["Cell A", "1034.3", "1640.0"],
            ["Cell B", "1133.0", "416.0"],
        ],
        header_rows=1,
    )
    m_contam = MeasurementRecord(
        raw="50",
        value=50.0,
        unit="nm",
        canonical="50 nm",
        page=1,
        bbox=(10.0, 10.0, 30.0, 20.0),
        node_id="t_ok",
        entity="ITO",
        property_name="Thickness 50",
        si_base_value=5e-8,
        si_base_unit="m",
        dimension="L",
        source="table_header_inherited",
        confidence=1.0,
    )
    graph = DocumentGraph(
        source_path="synthetic.pdf",
        nodes=[
            GraphNode(
                node_id="cap_p3",
                kind="caption",
                page=3,
                text="Table 2 Missing rotated table caption",
            )
        ],
        tables=[tbl],
        measurements=[m_contam],
    )
    calibrate_and_verify_graph(graph, apply_calibration_map=False, verify_numbers="off")
    assert "contaminated_property" in m_contam.review_flags
    assert m_contam.confidence < 0.80
    assert m_contam.auto_accept is False

    audit = audit_graph_conservation(graph)
    codes = set(audit["alarm_counts"].keys())
    assert "UNRESOLVED_TABLE_CAPTION" in codes
    assert "SILENT_MEASUREMENT_DROP" in codes
    assert "CONTAMINATED_PROPERTIES" in codes


def test_true_html_tree_teds() -> None:
    """table_html_teds computes exact Zhang-Shasha HTML TEDS including span attributes."""
    html_a = "<table><tr><th colspan='2'>Device</th></tr><tr><td>A</td><td>1.2</td></tr></table>"
    html_b = "<table><tr><th>Device</th><th></th></tr><tr><td>A</td><td>1.2</td></tr></table>"
    assert table_html_teds(html_a, html_a) == pytest.approx(1.0)
    assert table_html_teds(html_a, html_b) < 1.0
    assert table_html_teds([["A", "B"], ["1", "2"]], [["A", "B"], ["9", "8"]], structure_only=True) == pytest.approx(1.0)
    assert tables_macro_html_teds([html_a], [html_a]) == pytest.approx(1.0)


def test_toc_3col_rejection_multiline_footnotes_and_spanning_header_condition() -> None:
    """3-col TOCs are rejected, wrapped footnotes detach, and 'Prop [unit]: Cond' splits cleanly."""
    from superextract.layout.tables import is_plausible_table
    from superextract.metrology.measurements import _extract_table_measurements

    toc_3col = [
        ["", "Contents", ""],
        ["1", "Introduction", "1"],
        ["2", "Methods", "4"],
        ["3", "Results", "9"],
    ]
    assert is_plausible_table(toc_3col, source_backend="pdfplumber-booktabs") is False

    rows_with_wrapped_fn = [
        ["Param", "A", "B"],
        ["Thickness (nm)", "50", "80"],
        ["Bandgap (eV)", "3.5", "1.3"],
        ["*Note line one explaining measurement protocol.", "", ""],
        ["continuation of footnote line two without marker.", "", ""],
    ]
    roles = classify_table_rows(rows_with_wrapped_fn, header_rows=1)
    assert roles[-2:] == ["FOOTNOTE", "FOOTNOTE"]

    tbl = TableNode(
        node_id="t_span",
        page=1,
        rows=[
            ["LPAL", "VOC", ""],
            ["[nm]", "[V]", ""],
            ["[nm]", "Flat", "300"],
            ["90", "0.61", "0.62"],
        ],
        header_rows=3,
        col_headers=["LPAL [nm]", "VOC [V]: Flat", "VOC [V]: 300"],
    )
    recs = _extract_table_measurements(tbl)
    voc_flat = [r for r in recs if abs(r.value - 0.61) < 1e-6]
    assert len(voc_flat) == 1
    assert voc_flat[0].property_name == "VOC"
    assert voc_flat[0].condition == "Flat"
