"""Regression tests for Wave 1 + Wave 2 extraction, binding, memory-guard, and trust upgrades."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from superextract.graph.model import DocumentGraph, GraphNode, MeasurementRecord, TableNode
from superextract.layout.table_footnotes import attach_footnotes_from_graph_nodes
from superextract.metrology.conformal import apply_conformal_gate, calibrate_conformal_threshold
from superextract.metrology.measurements import extract_graph_measurements
from superextract.metrology.verifier import calibrate_and_verify_graph
from superextract.pipeline import Pipeline


def test_bottom_caption_rescue_and_detached_minus(tmp_path: Path) -> None:
    pdf = tmp_path / "bottom_minus.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    # Place Table caption near bottom (cy1 ~ 0.80 * 792 = 634)
    pg.insert_text((50, 625), "Table 1. Lattice energies of perovskites.", fontsize=10)
    pg.insert_text((50, 645), "Compound", fontsize=9)
    pg.insert_text((180, 645), "Elattice (eV/cell)", fontsize=9)
    pg.insert_text((50, 662), "CsPbI3", fontsize=9)
    pg.insert_text((180, 662), "-", fontsize=9)
    pg.insert_text((186, 662), "140.48", fontsize=9)
    pg.insert_text((50, 678), "MAPbI3", fontsize=9)
    pg.insert_text((180, 678), "-", fontsize=9)
    pg.insert_text((186, 678), "118.82", fontsize=9)
    doc.save(str(pdf))
    doc.close()

    res = Pipeline(calibrated_confidence=False, verify_numbers="off", excise_vector_plots=True, use_visibility_tables=True).run(pdf)
    tbls = [t for t in res.graph.tables if len(t.rows) >= 3]
    assert tbls, "Expected bottom-of-page table to be rescued"
    vals = sorted(round(m.value, 2) for m in res.measurements if m.unit == "eV/cell")
    assert vals == [-140.48, -118.82]


def test_rotated_90_table_extraction_and_bbox_roundtrip(tmp_path: Path) -> None:
    pdf = tmp_path / "rotated_tbl.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    # Write 30+ vertical lines (rotate=90 -> dir (0, -1)) forming a ruled table
    for x in (120, 160, 200, 240):
        pg.draw_line((x, 120), (x, 420), color=(0, 0, 0), width=0.8)
    for y in (120, 240, 330, 420):
        pg.draw_line((120, y), (240, y), color=(0, 0, 0), width=0.8)
    # Header + 3 rows rotated 90 deg CCW (vertical text reading bottom-to-top)
    headers = ["Sample", "Bandgap (eV)", "Voc (V)"]
    rows = [
        ("CsPbI3", "1.73", "1.18"),
        ("FAPbI3", "1.48", "1.12"),
        ("MAPbI3", "1.55", "1.15"),
        ("CsSnI3", "1.30", "0.85"),
        ("MASnI3", "1.25", "0.82"),
        ("FASnI3", "1.41", "0.94"),
        ("CsPbBr3", "2.30", "1.45"),
        ("MAPbBr3", "2.25", "1.40"),
        ("FAPbBr3", "2.20", "1.35"),
    ]
    all_r = [headers, *rows]
    # Insert rotated text along vertical direction (rotate=90), caption just above rotated table
    pg.insert_text((110, 405), "Table 1. Rotated PV data.", fontsize=9, rotate=90)
    for c_i, col_y in enumerate((400, 310, 220)):
        for r_i, r_vals in enumerate(all_r):
            pg.insert_text((140 + r_i * 10, col_y), r_vals[c_i], fontsize=7, rotate=90)
    doc.save(str(pdf))
    doc.close()

    res = Pipeline(calibrated_confidence=False, verify_numbers="off", excise_vector_plots=True, use_visibility_tables=True).run(pdf)
    rot_tbls = [t for t in res.graph.tables if "rotated" in (t.source_backend or "")]
    assert rot_tbls, "Expected rotated table to be extracted"
    # Verify mapped bbox actually encloses printed text on original page
    with pymupdf.open(str(pdf)) as d:
        orig_pg = d[0]
        hit = any(
            "1.55" in (orig_pg.get_text("text", clip=pymupdf.Rect(*c.bbox) + (-4, -4, 4, 4)) or "")
            for t in rot_tbls
            for c in t.cells
            if c.bbox is not None and "1.55" in (c.text or "")
        )
        assert hit


def test_chromatic_heatmap_pruned_while_monochrome_matrix_kept(tmp_path: Path) -> None:
    pdf = tmp_path / "heatmap_vs_matrix.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    # Upper region: 3x3 colored heatmap under Figure 1
    colors = [
        (0.9, 0.2, 0.2), (0.2, 0.8, 0.2), (0.2, 0.2, 0.9),
        (0.9, 0.8, 0.1), (0.1, 0.8, 0.8), (0.8, 0.2, 0.8),
        (0.95, 0.5, 0.1), (0.3, 0.6, 0.9), (0.6, 0.9, 0.3),
    ]
    idx = 0
    for r in range(3):
        for c in range(3):
            x0, y0 = 80 + c * 60, 80 + r * 24
            pg.draw_rect(pymupdf.Rect(x0, y0, x0 + 60, y0 + 24), color=(0, 0, 0), fill=colors[idx])
            pg.insert_text((x0 + 15, y0 + 16), f"0.{idx + 1}", fontsize=9)
            idx += 1
    pg.insert_text((80, 175), "Figure 1. Confusion matrix heatmap.", fontsize=10)

    # Lower region: uncaptioned monochrome numeric matrix (must be kept!)
    for x in (80, 180, 280):
        pg.draw_line((x, 300), (x, 380), color=(0, 0, 0))
    for y in (300, 320, 340, 360, 380):
        pg.draw_line((80, y), (280, y), color=(0, 0, 0))
    for r_i, row in enumerate([("Layer", "Bandgap (eV)"), ("FTO", "3.5"), ("TiO2", "3.2"), ("Cu2O", "2.17")]):
        for c_i, txt in enumerate(row):
            pg.insert_text((90 + c_i * 100, 314 + r_i * 20), txt, fontsize=9)
    doc.save(str(pdf))
    doc.close()

    res = Pipeline(calibrated_confidence=False, verify_numbers="off", excise_vector_plots=True, use_visibility_tables=True).run(pdf)
    assert any("Cu2O" in str(t.rows) for t in res.graph.tables)
    assert not any("0.9" in str(t.rows) and "0.1" in str(t.rows) for t in res.graph.tables)


def test_caption_and_footnote_symbol_unit_binding() -> None:
    tbl = TableNode(
        node_id="t1",
        page=5,
        bbox=(50.0, 100.0, 400.0, 200.0),
        caption="Table 2. Calculated Properties from DFT.",
        rows=[
            ["Cation", "a", "ΔP", "b(Å)d"],
            ["NH4", "6.21", "8", "5.47"],
        ],
        header_rows=1,
        col_headers=["Cation", "a", "ΔP", "b(Å)d"],
    )
    fn_node = GraphNode(
        node_id="fn1",
        kind="paragraph",
        page=5,
        bbox=(50.0, 208.0, 400.0, 260.0),
        text=(
            "aThe pseudo-cubic lattice constant (a) in Å; electronic polarisation (ΔP) in μC/cm2.\n"
            "d Lattice constant of the optimized primitive cell."
        ),
    )
    attach_footnotes_from_graph_nodes(tbl, [fn_node])
    g = DocumentGraph(
        source_path="sym.pdf",
        backend="pymupdf",
        nodes=[
            GraphNode(node_id="t1", kind="table", page=5, text="", bbox=tbl.bbox, table=tbl),
            fn_node,
        ],
        tables=[tbl],
    )
    recs = extract_graph_measurements(g)
    units_props = {(round(r.value, 2), r.unit, r.property_name) for r in recs}
    assert any(v == 6.21 and u == "Å" and "lattice" in (p or "").lower() for v, u, p in units_props)
    assert any(v == 8.0 and u == "µC/cm²" for v, u, _ in units_props)
    assert any(v == 5.47 and u == "Å" and "primitive cell" in (p or "").lower() for v, u, p in units_props)


def test_spatial_bboxlog_vector_guard_preserves_uncaptioned_table(tmp_path: Path) -> None:
    pdf = tmp_path / "dense_spatial.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    # Draw 2500 distinct tiny vector scatter marks in upper half (y=80..360)
    for i in range(2500):
        x = 60.0 + (i % 100) * 4.5
        y = 90.0 + (i // 100) * 10.0
        pg.draw_rect(pymupdf.Rect(x, y, x + 2.0, y + 2.0), color=(0.2, 0.2, 0.8), fill=(0.2, 0.2, 0.8))
    # Uncaptioned 4-row table in lower half (y=480..560)
    for x in (60, 180, 300):
        pg.draw_line((x, 480), (x, 560), color=(0, 0, 0))
    for y in (480, 500, 520, 540, 560):
        pg.draw_line((60, y), (300, y), color=(0, 0, 0))
    for r_i, row in enumerate([("Sample", "Voc (V)"), ("S1", "1.12"), ("S2", "1.15"), ("S3", "1.08")]):
        for c_i, txt in enumerate(row):
            pg.insert_text((70 + c_i * 120, 494 + r_i * 20), txt, fontsize=9)
    doc.save(str(pdf))
    doc.close()

    res = Pipeline(calibrated_confidence=False, verify_numbers="off", excise_vector_plots=True, use_visibility_tables=True).run(pdf)
    assert any("S2" in str(t.rows) and "1.15" in str(t.rows) for t in res.graph.tables)
    assert res.graph.metadata.get("resource_warnings")


def test_7signal_trust_calibration_and_conformal_gate(tmp_path: Path) -> None:
    pdf = tmp_path / "trust.pdf"
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((72, 100), "1.55 eV", fontsize=10)
    doc.save(str(pdf))
    doc.close()

    m_good = MeasurementRecord(
        raw="1.55 eV", value=1.55, unit="eV", canonical="1.55 eV", page=1,
        bbox=(68.0, 88.0, 130.0, 108.0), node_id="t1", entity="MAPbI3",
        property_name="bandgap", si_base_value=1.55, si_base_unit="eV",
        dimension="E", source="table_header_inherited",
    )
    m_bad_box = MeasurementRecord(
        raw="9.99 eV", value=9.99, unit="eV", canonical="9.99 eV", page=1,
        bbox=(180.0, 640.0, 260.0, 680.0),  # over the drawn table region (has ink), node_id="t1", entity="sample",
        property_name="col_1", si_base_value=9.99, si_base_unit="eV",
        dimension="E", source="table_header_inherited",
    )
    assert "review_flags" not in m_good.to_dict()

    g = DocumentGraph(
        source_path=str(pdf),
        backend="pymupdf",
        tables=[TableNode(node_id="t1", page=1, rows=[["M", "E (eV)"], ["MAPbI3", "1.55"]], confidence=0.95)],
        measurements=[m_good, m_bad_box],
    )
    calibrate_and_verify_graph(g, apply_calibration_map=False, pdf_path=pdf, verify_numbers="off")
    assert m_good.confidence > m_bad_box.confidence + 0.25
    assert "bbox_token_missing" in m_bad_box.review_flags
    # CVG (review 17): the bad box points at blank ink -> deterministic ghost flag
    assert "bbox_ink_missing" in m_bad_box.review_flags
    assert m_good.auto_accept is None
    assert m_bad_box.auto_accept is False
    assert "conformal_gate" not in g.metadata

    cal = calibrate_conformal_threshold([0.95, 0.92, 0.90, 0.70, 0.60], [True, True, True, False, False], alpha=0.30)
    assert cal["feasible"] is True
    assert cal["empirical_risk"] <= 0.30
    apply_conformal_gate(g, threshold=0.85)
    assert g.metadata["conformal_gate"]["needs_review"] >= 1
