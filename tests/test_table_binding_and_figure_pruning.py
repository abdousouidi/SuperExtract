"""Tests for multi-row spanning header binding, footnote/unit parsing, and figure-geometry plot pruning."""

from __future__ import annotations

from pathlib import Path
import pymupdf

from superextract.graph.ingest import build_raw_document_graph
from superextract.graph.model import TableNode
from superextract.layout.tables import detect_table_header_rows, infer_multicolumn_headers
from superextract.metrology.measurements import _extract_table_measurements, _strip_header_unit
from superextract.normalize.si import extract_header_unit, parse_table_cell_with_unit


def test_spanning_header_detection_and_entity_condition_binding() -> None:
    rows = [
        ["Parameters", "Ticagrelor", "", "AR-C124910XX", ""],
        ["", "H", "L", "H", "L"],
        ["AUC (ng/mL*h) (0–48)", "4434 ± 617.2", "2470 ± 412.8****", "1924 ± 290.9", "1629 ± 414.2"],
        ["C (ng/mL) max", "631.7 ± 122.2", "388.9 ± 120.6***", "192.3 ± 48.60", "153.9 ± 41.04"],
        ["T (h) max", "1.958 ± 0.8649", "2.800 ± 1.476", "2.542 ± 0.7821", "3.200 ± 1.316"],
    ]
    hdr_rows = detect_table_header_rows(rows)
    assert hdr_rows == 2
    hdr_rows2, col_hdrs, _ = infer_multicolumn_headers(rows, header_row_count=hdr_rows)
    assert hdr_rows2 == 2
    assert col_hdrs == [
        "Parameters",
        "Ticagrelor: H",
        "Ticagrelor: L",
        "AR-C124910XX: H",
        "AR-C124910XX: L",
    ]
    tbl = TableNode(
        node_id="t_span",
        page=6,
        rows=rows,
        bbox=(36.0, 500.0, 576.0, 660.0),
        header_rows=hdr_rows2,
        col_headers=col_hdrs,
    )
    recs = _extract_table_measurements(tbl)
    tic_l_auc = [r for r in recs if abs(r.value - 2470.0) < 1e-6][0]
    assert tic_l_auc.unit == "ng/mL·h"
    assert tic_l_auc.entity == "Ticagrelor"
    assert tic_l_auc.condition == "L"
    assert "AUC" in (tic_l_auc.property_name or "")

    tic_l_cmax = [r for r in recs if abs(r.value - 388.9) < 1e-6][0]
    assert tic_l_cmax.unit == "ng/mL"
    assert tic_l_cmax.entity == "Ticagrelor"
    assert tic_l_cmax.condition == "L"
    assert tic_l_cmax.property_name == "Cmax"


def test_header_unit_and_cell_format_parsing() -> None:
    assert extract_header_unit("Jsc [mA \u00adcm-2]") == "mA·cm⁻²"
    assert extract_header_unit("Capacity [mAh \u00adg-1]") == "mAh·g⁻¹"
    assert extract_header_unit("Energy density [Wh \u00adkg-1]") == "Wh·kg⁻¹"
    assert extract_header_unit("a(˚A)d") == "Å"
    assert extract_header_unit("HBV DNA, log₁₀ IU/mL, mean (SD)") == "log10 IU/mL"
    assert extract_header_unit("Sex, n (%)") == "%"
    assert _strip_header_unit("T (h) max") == "Tmax"
    assert _strip_header_unit("C (ng/mL) max") == "Cmax"

    q_msd = parse_table_cell_with_unit("5.2 (2.5)", "log10 IU/mL", page=4, decimal_comma="auto")
    assert q_msd is not None and q_msd.value == 5.2 and q_msd.uncertainty == 2.5

    q_cnt_pct = parse_table_cell_with_unit("3 (50.0)", "%", page=5, decimal_comma="auto")
    assert q_cnt_pct is not None and q_cnt_pct.value == 50.0 and q_cnt_pct.unit == "%"

    q_par_pct = parse_table_cell_with_unit("(58.8)", "%", page=4, decimal_comma="auto")
    assert q_par_pct is not None and q_par_pct.value == 58.8 and q_par_pct.unit == "%"


def test_header0_unit_inheritance_and_continued_section_unit() -> None:
    tbl_t2 = TableNode(
        node_id="t_h0",
        page=6,
        rows=[
            ["Structural parameter (Å)", "DFT (this study)", "X-ray[11] diffraction"],
            ["Cubic lattice parameter", "6.28", "6.31"],
            ["C–N bond length", "1.48", "1.48"],
        ],
        bbox=(40.0, 600.0, 550.0, 730.0),
        header_rows=1,
        col_headers=["Structural parameter (Å)", "DFT (this study)", "X-ray[11] diffraction"],
    )
    recs = _extract_table_measurements(tbl_t2)
    xray_lat = [r for r in recs if abs(r.value - 6.31) < 1e-6][0]
    assert xray_lat.unit == "Å"
    assert xray_lat.property_name == "Cubic lattice parameter"
    assert "X-ray" in (xray_lat.entity or "")
    assert "X-ray" in (xray_lat.condition or "")

    tbl_cont = TableNode(
        node_id="t_cont",
        page=5,
        rows=[
            ["Comorbidities, n = 710", "", ""],
            ["Arterial hypertension, n (%)", "48", "(6.8)"],
            ["Concomitant medication, n = 1044", "", ""],
            ["Psychopharmaceuticals, n (%)", "577", "(55.3)"],
        ],
        bbox=(50.0, 50.0, 510.0, 420.0),
        header_rows=1,
        col_headers=["Sex, n (%)", "", ""],
    )
    recs_c = _extract_table_measurements(tbl_cont)
    psych = [r for r in recs_c if abs(r.value - 55.3) < 1e-6][0]
    assert psych.unit == "%"
    assert "Psychopharmaceuticals" in (psych.entity or "")


def test_figure_geometry_prunes_plot_grid_keeps_standalone_numeric_matrix(tmp_path: Path) -> None:
    pdf_path = tmp_path / "plot_and_matrix.pdf"
    doc = pymupdf.open()

    # Page 1: Figure with an embedded 3x3 ruled grid inside the plot bbox
    p1 = doc.new_page(width=600, height=800)
    for y in (100, 120, 140, 160):
        p1.draw_line((100, y), (340, y))
    for x in (100, 180, 260, 340):
        p1.draw_line((x, 100), (x, 160))
    # Add curves & ticks around the grid so detect_figure_regions classifies it as a plot
    p1.draw_bezier((95, 175), (160, 110), (240, 150), (345, 95))
    p1.draw_bezier((95, 165), (180, 105), (260, 140), (345, 155))
    for tx in (110, 130, 150, 170, 190, 210, 230, 250, 270, 290, 310, 330):
        p1.draw_line((tx, 160), (tx, 165))
    p1.insert_text((115, 114), "1.00")
    p1.insert_text((195, 114), "0.95")
    p1.insert_text((275, 114), "0.10")
    p1.insert_text((115, 134), "0.85")
    p1.insert_text((195, 134), "0.50")
    p1.insert_text((275, 134), "0.02")
    p1.insert_text((115, 154), "0.12")
    p1.insert_text((195, 154), "0.04")
    p1.insert_text((275, 154), "0.01")
    p1.insert_text((100, 195), "Figure 1: Confusion matrix heatmap for model evaluation.")

    # Page 2: Standalone valid numeric matrix with NO FigureRegion
    p2 = doc.new_page(width=600, height=800)
    for y in (100, 120, 140, 160, 180):
        p2.draw_line((100, y), (340, y))
    for x in (100, 180, 260, 340):
        p2.draw_line((x, 100), (x, 180))
    vals = [["0.50", "0.05", "0.35"], ["3.50", "3.20", "1.38"], ["4.00", "3.90", "4.15"], ["9.00", "38.0", "6.60"]]
    for r_i, row in enumerate(vals):
        for c_i, val in enumerate(row):
            p2.insert_text((115 + c_i * 80, 114 + r_i * 20), val)

    doc.save(str(pdf_path))
    doc.close()

    g = build_raw_document_graph(pdf_path, mode="auto", excise_vector_plots=True)
    p1_tables = [t for t in g.tables if t.page == 1]
    p2_tables = [t for t in g.tables if t.page == 2]
    assert p1_tables == []
    assert len(p2_tables) == 1 and len(p2_tables[0].rows) == 4
