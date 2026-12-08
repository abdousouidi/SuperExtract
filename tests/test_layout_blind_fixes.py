"""Regression tests for generalized layout, table, heading, and RSS fixes."""

from __future__ import annotations

from pathlib import Path
import pymupdf

from superextract.graph.fusion import fuse_and_order_graph
from superextract.graph.ingest import build_raw_document_graph
from superextract.layout.tables import extract_booktabs_tables_for_page, is_plausible_table


def test_page1_frontmatter_and_publisher_stamp_rejected() -> None:
    # Sliced year/date + uppercase mid-word split in publisher stamp
    stamp_rows = [
        ["", "Published on 17 November 2", "026"],
        ["PA", "PER Licensed under CC-BY-NC", "4.0"],
        ["", "", ""],
    ]
    assert not is_plausible_table(stamp_rows, source_backend="pdfplumber", page_num=1)

    # Page-1 front-matter metadata block (title, affiliation, email, dates, DOI)
    frontmatter_rows = [
        ["Research article", ""],
        ["Modification of ceramic properties with yttrium addition", ""],
        ["Department of Physics, University of Example, user@example.edu", ""],
        ["Received 12 January 2024; Accepted 20 February 2024", "DOI: 10.1016/j.example.2024.01"],
    ]
    assert not is_plausible_table(frontmatter_rows, source_backend="pdfplumber-booktabs", page_num=1)

    # Real numeric data table on Page 1 must still be accepted
    real_p1_table = [
        ["Sample", "Density (g/cm3)", "Conductivity (S/m)"],
        ["S1", "5.42", "1.20"],
        ["S2", "5.61", "2.45"],
        ["S3", "5.78", "3.10"],
    ]
    assert is_plausible_table(real_p1_table, source_backend="pdfplumber-booktabs", page_num=1)


def test_stacked_booktabs_tables_split_on_standalone_caption(tmp_path: Path) -> None:
    pdf = tmp_path / "stacked_booktabs.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    def _draw_booktabs(y_top: float, y_mid: float, y_bot: float, title: str, rows: list[tuple[str, str, str]]) -> None:
        page.insert_text((45, y_top - 12), title, fontsize=10)
        page.draw_line((45, y_top), (520, y_top))
        page.draw_line((45, y_mid), (520, y_mid))
        page.draw_line((45, y_bot), (520, y_bot))
        for idx, (c0, c1, c2) in enumerate(rows):
            y = y_top + 13 + idx * 18
            page.insert_text((50, y), c0, fontsize=9)
            page.insert_text((220, y), c1, fontsize=9)
            page.insert_text((390, y), c2, fontsize=9)

    _draw_booktabs(
        80, 100, 150,
        "Table 1",
        [("Sample", "Mass (g)", "Yield (%)"), ("A1", "1.2", "85"), ("A2", "1.5", "88")],
    )
    # Standalone "Table 2" line followed by caption text on next line
    page.insert_text((45, 175), "Table 2", fontsize=10)
    _draw_booktabs(
        200, 220, 270,
        "Structural parameters of samples.",
        [("Sample", "Size (nm)", "Strain (%)"), ("B1", "12.4", "0.14"), ("B2", "14.1", "0.11")],
    )
    doc.save(str(pdf))
    doc.close()

    with pymupdf.open(str(pdf)) as d:
        tables = extract_booktabs_tables_for_page(d[0], 1, [])
    assert len(tables) == 2
    assert any("Mass (g)" in str(t.rows) for t in tables)
    assert any("Size (nm)" in str(t.rows) for t in tables)


def test_outer_column_halo_reconstructs_truncated_shaded_table(tmp_path: Path) -> None:
    pdf = tmp_path / "shaded_halo.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    # Simulate shaded inner 2 columns [320, 510] with box borders, while col 0 [40, 200]
    # and col 3 [520, 580] are unbordered outer columns on the same row-y bands.
    y0 = 200.0
    row_h = 20.0
    rows = [
        ("Properties", "Flux", "Ref", "Sample"),
        ("Time to ignition (s)", "20", "120", "250"),
        ("Heat release (kW/m2)", "50", "388", "180"),
        ("Mass loss (%)", "50", "82", "41"),
        ("Char residue (%)", "50", "17", "59"),
    ]
    for r_i, (c0, c1, c2, c3) in enumerate(rows):
        y = y0 + r_i * row_h
        page.draw_rect(pymupdf.Rect(320, y - 12, 415, y + 6), color=(0.5, 0.5, 0.5), fill=(0.9, 0.9, 0.9))
        page.draw_rect(pymupdf.Rect(415, y - 12, 510, y + 6), color=(0.5, 0.5, 0.5), fill=(0.9, 0.9, 0.9))
        page.insert_text((45, y), c0, fontsize=9)
        page.insert_text((330, y), c1, fontsize=9)
        page.insert_text((425, y), c2, fontsize=9)
        page.insert_text((525, y), c3, fontsize=9)

    doc.save(str(pdf))
    doc.close()

    raw = build_raw_document_graph(pdf)
    fused = fuse_and_order_graph(raw)
    assert len(fused.tables) == 1
    tbl = fused.tables[0]
    assert max(len(r) for r in tbl.rows) == 4
    assert any("Properties" in cell for cell in tbl.rows[0])
    assert any("Sample" in cell for cell in tbl.rows[0])


def test_grobid_subheading_detector_and_masthead_suppression(tmp_path: Path) -> None:
    pdf = tmp_path / "headings.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    # Page-1 top-12% masthead should be suppressed
    p1.insert_text((45, 50), "Journal of Materials", fontsize=14, fontname="helv")
    # Paper title
    p1.insert_text((45, 160), "Synthesis and characterization of novel ceramic composites", fontsize=16, fontname="hebo")
    # Body paragraph with consistent line pitch (~13pt)
    for k in range(5):
        p1.insert_text((45, 220 + k * 13), f"Body text line {k} describing experimental setup and conditions.", fontsize=10, fontname="helv")

    # Standalone bold subheading with elevated gap_above (>= 1.30 * med_line_gap)
    p1.insert_text((45, 315), "Environmental sample collection", fontsize=10, fontname="hebo")
    for k in range(4):
        p1.insert_text((45, 333 + k * 13), f"Collection details line {k} for the field samples.", fontsize=10, fontname="helv")

    doc.save(str(pdf))
    doc.close()

    fused = fuse_and_order_graph(build_raw_document_graph(pdf))
    headings = [n.text for n in fused.nodes if n.kind == "heading"]
    assert "Journal of Materials" not in headings
    assert any("Environmental sample collection" in h for h in headings)


def test_dense_vector_auto_cap_preserves_tables(tmp_path: Path) -> None:
    pdf = tmp_path / "dense_vec.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # 6200 vector ops clustered in top half (plot region)
    for k in range(6200):
        x = 50 + (k % 200) * 2
        y = 60 + (k // 200) * 6
        page.draw_line((x, y), (x + 1, y + 1))

    # Clean table in bottom half
    for x in (50, 200, 350):
        page.draw_line((x, 520), (x, 600))
    for y in (520, 540, 560, 580, 600):
        page.draw_line((50, y), (350, y))
    for r_i, (a, b) in enumerate([("Sample", "Value"), ("S1", "10.5"), ("S2", "20.3"), ("S3", "30.1")]):
        page.insert_text((60, 535 + r_i * 20), a, fontsize=10)
        page.insert_text((210, 535 + r_i * 20), b, fontsize=10)
    doc.save(str(pdf))
    doc.close()

    raw = build_raw_document_graph(pdf, guard_dense_vector_pages=False)
    assert any("S1" in str(t.rows) and "S3" in str(t.rows) for t in raw.tables)


def test_ingest_wires_symbol_recovery_for_empty_unit_parens(tmp_path: Path) -> None:
    pdf = tmp_path / "empty_parens.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    for x in (50, 220, 390):
        page.draw_line((x, 100), (x, 160))
    for y in (100, 120, 140, 160):
        page.draw_line((50, y), (390, y))
    page.insert_text((50, 60), "Experimental measurements of ESR samples in the laboratory.", fontsize=10)
    for r_i, (a, b) in enumerate([("Sample", "ESR ( )"), ("A", "1.2"), ("B", "2.4")]):
        page.insert_text((60, 115 + r_i * 20), a, fontsize=10)
        page.insert_text((230, 115 + r_i * 20), b, fontsize=10)
    doc.save(str(pdf))
    doc.close()

    raw = build_raw_document_graph(pdf)
    assert len(raw.tables) == 1


def test_solve_column_intervals_terminates_on_overlapping_bounds() -> None:
    from superextract.layout.tables import _solve_column_intervals

    phrase_rows = [
        [(10.0, 50.0, "A"), (53.0, 100.0, "1.0")],
        [(10.0, 50.0, "B"), (53.0, 100.0, "2.0")],
        [(8.0, 52.0, "C"), (51.0, 102.0, "3.0")],
        [(10.0, 48.0, "D"), (54.0, 100.0, "4.0")],
    ]
    ivs = _solve_column_intervals(phrase_rows, min_gap=2.0)
    assert len(ivs) >= 1


def test_outer_column_halo_rejects_adjacent_prose_columns(tmp_path: Path) -> None:
    pdf = tmp_path / "halo_prose_guard.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    # Shaded 2-column table in the right column [330, 560], with body prose in the left column [45, 295].
    y0 = 200.0
    row_h = 20.0
    rows = [
        ("Flux", "Ref"),
        ("20", "120"),
        ("50", "388"),
        ("50", "82"),
        ("50", "17"),
    ]
    prose_lines = [
        "For metal oxide perovskites the valence of the two",
        "following application of a constant bias in the dark",
        "is a correct measurement of the sample under test",
        "and the resulting values are shown in the table",
        "as a function of temperature and applied voltage.",
    ]
    for r_i, ((c1, c2), pl) in enumerate(zip(rows, prose_lines)):
        y = y0 + r_i * row_h
        page.draw_rect(pymupdf.Rect(330, y - 12, 445, y + 6), color=(0.5, 0.5, 0.5), fill=(0.9, 0.9, 0.9))
        page.draw_rect(pymupdf.Rect(445, y - 12, 560, y + 6), color=(0.5, 0.5, 0.5), fill=(0.9, 0.9, 0.9))
        page.insert_text((45, y), pl, fontsize=9)
        page.insert_text((340, y), c1, fontsize=9)
        page.insert_text((455, y), c2, fontsize=9)

    doc.save(str(pdf))
    doc.close()

    raw = build_raw_document_graph(pdf)
    fused = fuse_and_order_graph(raw)
    assert len(fused.tables) == 1
    tbl = fused.tables[0]
    assert tbl.source_backend != "pymupdf_halo_reconstructed"
    assert max(len(r) for r in tbl.rows) == 2
    assert "perovskites" not in str(tbl.rows)
