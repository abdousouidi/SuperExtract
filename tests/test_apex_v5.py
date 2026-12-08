"""Unit & regression tests for SuperExtract Apex v5 fixes and structural regimes."""

from __future__ import annotations

from superextract.graph.fusion import (
    _deduplicate_page_tables,
    _slice_non_overlapping_table_tail,
    _stitch_same_page_split_tables,
    _table_rank_key,
)
from superextract.graph.model import (
    DocumentGraph,
    GraphNode,
    MeasurementRecord,
    PageGraphSummary,
    SpanNode,
    TableCellNode,
    TableNode,
)
from superextract.graph.scholarly import _split_author_candidates, extract_scholarly_metadata
from superextract.layout.apex_table_engine import (
    _atomic_phrases_from_row,
    _consolidate_logical_rows,
    _solve_booktabs_from_word_region,
    _solve_rule_banded_booktabs_tables,
    _solve_shaded_tables_apex,
)
from superextract.layout.tables import (
    consolidate_wrapped_table_rows,
    detect_table_header_rows,
    extract_header_and_body_spans,
    infer_multicolumn_headers,
    is_plausible_table,
)
from superextract.metrology.verifier import calibrate_and_verify_graph


def test_detect_table_header_rows_exponent_units_and_citation_guard() -> None:
    """Exponent-bearing unit rows (e.g. V s-1, cm2 s-1) are headers; citation rows ([52]) are data."""
    rows_exp = [
        ["TASI concentration", "Scan rate", "", "", "Diffusion", "Slope, m"],
        ["(M)", "(V s-1)", "Ep (V)", "Ip (µA)", "coefficient (cm2 s-1)", "(µA V1/2 s-1/2)"],
        ["0.05", "0.10", "0.51", "3.99", "2.04 × 10-12", "8.97 × 10-6"],
    ]
    assert detect_table_header_rows(rows_exp) == 2

    rows_cit = [
        ["Ref.", "Ionophore", "Cl-", "Br-", "I-"],
        ["[52]", "LaF3 single crystal", "", "", ""],
        ["[46]", "LaF3 crystal", "-2.9", "-", "-3.1"],
    ]
    assert detect_table_header_rows(rows_cit) == 1


def test_extract_header_and_body_spans_preserves_multirow_after_propagation() -> None:
    """Stub header cells propagated by infer_multicolumn_headers must still emit rowspan."""
    grid = [
        ["Samples", "Content (%)", "", "Area (%)"],
        ["", "C1s", "N1s", "S2p"],
        ["Raw wool", "75.3", "7.5", "2.3"],
    ]
    hdr_rows, col_headers, clean_rows = infer_multicolumn_headers(grid, header_row_count=2)
    assert hdr_rows == 2
    assert clean_rows[1][0] == "Samples"
    spans = extract_header_and_body_spans(clean_rows, header_row_count=hdr_rows)
    assert spans.get((0, 0)) == (2, 1)
    assert spans.get((0, 1)) == (1, 2)


def test_anion_minus_charge_not_merged_in_atomic_phrases() -> None:
    """Chemical anion charges ending in minus (Cl−, Br−, NO3−) must never bridge across columns."""
    rw = [
        (100.0, 50.0, 114.0, 58.0, "Cl−"),
        (124.0, 50.0, 138.0, 58.0, "Br−"),
        (148.0, 50.0, 160.0, 58.0, "I−"),
        (170.0, 50.0, 190.0, 58.0, "NO3−"),
    ]
    phrases = _atomic_phrases_from_row(rw, tight_numeric=True)
    assert [p[2] for p in phrases] == ["Cl−", "Br−", "I−", "NO3−"]

    # Detached unary minus before a digit MUST still join
    rw_neg = [(100.0, 50.0, 104.0, 58.0, "−"), (107.0, 50.0, 120.0, 58.0, "2.9")]
    assert [p[2] for p in _atomic_phrases_from_row(rw_neg, tight_numeric=True)] == ["− 2.9"]


def test_row_boundary_energy_guards_section_subheader_and_2col_wrapped_prose() -> None:
    """Prevent merging section subheaders upward while cleanly consolidating 2-col wrapped prose."""
    # 1. Section subheader guard (PMC13648221 pattern)
    grid = [
        ["Female", "104", "(58.8)"],
        ["Male", "73", "(41.2)"],
        ["Type of follow-up, n (%)", "", ""],
        ["Hospitalized", "167", "(94.3)"],
    ]
    boxes = [
        [(10.0, 100.0 + 12.0 * i, 120.0, 108.0 + 12.0 * i), (130.0, 100.0 + 12.0 * i, 160.0, 108.0 + 12.0 * i), (170.0, 100.0 + 12.0 * i, 210.0, 108.0 + 12.0 * i)]
        for i in range(4)
    ]
    out_g, _ = consolidate_wrapped_table_rows(grid, boxes, header_rows=0, med_h=8.0)
    assert len(out_g) == 4
    assert out_g[1][0] == "Male"
    assert out_g[2][0] == "Type of follow-up, n (%)"

    # 2. 2-column wrapped prose consolidation & plausibility (Regime 2)
    grid2 = [
        ["Mitigating barriers (MB)", "Eliminating ignition sources (MB1.1) and emergency shutdown."],
        ["Degradation Controls", "Prevention of electrical devices (DC1.1.1), lightning protection,"],
        ["(DC)", "and grounding of spherical storage tanks (DC1.1.3)."],
        ["", "Automatic fire system activation (DC1.2.4)."],
        ["Consequences (C)", "Damage to process unit (C1) and safe dispersion (C3)."],
    ]
    boxes2 = [
        [(10.0, 100.0 + 10.0 * i, 100.0, 108.0 + 10.0 * i), (120.0, 100.0 + 10.0 * i, 480.0, 108.0 + 10.0 * i)]
        for i in range(5)
    ]
    out2, _ = consolidate_wrapped_table_rows(grid2, boxes2, header_rows=0, med_h=8.0)
    assert len(out2) == 3
    assert out2[1][0] == "Degradation Controls (DC)"
    assert "DC1.2.4" in out2[1][1]
    assert is_plausible_table(out2, source_backend="apex_booktabs", page_num=8, bbox=(10.0, 100.0, 480.0, 200.0), page_height=742.0)

    # Negative control: 2-column body-prose split (long prose in BOTH columns) is still rejected
    body_prose_2col = [
        ["The catalytic performance of the nanocomposite was evaluated across multiple cycles.", "Experimental measurements confirm that the electrode exhibits stable cycling behavior."],
        ["Furthermore, electrochemical impedance spectroscopy reveals lower charge-transfer resistance.", "These findings agree closely with theoretical density functional calculations."],
        ["In addition, scanning electron microscopy indicates uniform pore distribution throughout.", "Consequently, the fabricated device achieves enhanced volumetric energy density."],
    ]
    assert not is_plausible_table(body_prose_2col, source_backend="apex_booktabs", page_num=3, bbox=(10.0, 100.0, 500.0, 200.0), page_height=792.0)


def test_segmented_midrule_extends_to_word_supported_stub_column() -> None:
    """A segmented rule covering only the main grid must keep an aligned left stub column (PMC13796052 p6)."""
    words = [
        (50, 100, 70, 110, "Coil"), (120, 100, 135, 110, "N"), (200, 100, 240, 110, "Value"),
        (50, 120, 70, 130, "C1"), (120, 120, 135, 130, "1"), (200, 120, 240, 130, "2.5"),
        (50, 140, 70, 150, "C2"), (120, 140, 135, 150, "2"), (200, 140, 240, 150, "3.5"),
    ]
    tbl = _solve_booktabs_from_word_region(
        6, words, 40.0, 95.0, 260.0, 155.0,
        y_midrule=115.0, internal_h_rules=[], cmidrules=[],
        seg_cols=[(110, 160), (160, 210), (210, 260)],
        p_height=792.0, source_backend="apex_booktabs", node_id="t",
    )
    assert tbl is not None
    assert len(tbl.rows[0]) == 4
    assert tbl.rows[0][0] == "Coil"
    assert tbl.rows[1][0] == "C1"
    assert tbl.rows[1][-1] == "2.5"


def test_adaptive_shaded_subdivision_on_compact_two_column_table() -> None:
    """Compact (< 0.35 * p_width) shaded bands holding >=2 aligned columns subdivide via 1D-DP."""
    # Two-column ACS-width table (~240pt wide on 612pt page) with 2 shaded header blocks covering 4 columns
    shaded = [
        (320.0, 100.0, 440.0, 114.0),  # covers Cation + D
        (440.0, 100.0, 560.0, 114.0),  # covers a + Erot
    ]
    words = [
        (325.0, 103.0, 360.0, 111.0, "Cation"),
        (405.0, 103.0, 415.0, 111.0, "D"),
        (455.0, 103.0, 465.0, 111.0, "a"),
        (515.0, 103.0, 535.0, 111.0, "Erot"),
        (325.0, 120.0, 355.0, 128.0, "NH4"),
        (400.0, 120.0, 422.0, 128.0, "0.00"),
        (450.0, 120.0, 472.0, 128.0, "6.21"),
        (515.0, 120.0, 535.0, 128.0, "0.30"),
        (325.0, 134.0, 365.0, 142.0, "CH3NH3"),
        (400.0, 134.0, 422.0, 142.0, "2.29"),
        (450.0, 134.0, 472.0, 142.0, "6.29"),
        (515.0, 134.0, 535.0, 142.0, "1.30"),
        (325.0, 148.0, 365.0, 156.0, "CF3NH3"),
        (400.0, 148.0, 422.0, 156.0, "6.58"),
        (450.0, 148.0, 472.0, 156.0, "6.35"),
        (515.0, 148.0, 540.0, 156.0, "21.40"),
    ]
    tbls = _solve_shaded_tables_apex(5, words, [(320.0, 162.0, 560.0)], shaded, 612.0, 792.0)
    assert len(tbls) == 1
    assert tbls[0].rows[0] == ["Cation", "D", "a", "Erot"]
    assert tbls[0].rows[1] == ["NH4", "0.00", "6.21", "0.30"]


def test_rotated_bbox_survival_straddling_footnote_and_same_page_stitch() -> None:
    """Verify /Rotate 90 survival, straddling footnote slicing, and overlapping split-rule stitching."""
    # 1. /Rotate 90 table (y1=683 on w=742, h=544) survives _deduplicate_page_tables
    rot_tbl = TableNode(
        node_id="p11_rot",
        page=11,
        rows=[
            ["Conc", "TE", "BP1", "BP2"],
            ["Out", "7.50", "1.15", "1.35"],
            ["In", "20.22", "2.24", "0.83"],
            ["Mid", "12.40", "1.80", "1.05"],
        ],
        bbox=(197.0, 59.0, 368.0, 683.0),
        source_backend="apex_booktabs_rotated",
    )
    kept = _deduplicate_page_tables([rot_tbl], page_width=742.7, page_height=544.3)
    assert len(kept) == 1

    # 2. Straddling text block preserves footnote below table bottom edge
    tbl_p5 = TableNode(
        node_id="p5_t",
        page=5,
        rows=[["Cation", "a"], ["NH4", "6.21"]],
        bbox=(324.0, 338.0, 564.0, 397.0),
        source_backend="apex_tessellation",
    )
    straddling = GraphNode(
        node_id="p5_b1",
        kind="paragraph",
        page=5,
        text="Cation a NH4 6.21\naThe pseudo-cubic lattice constant (a) in Å.",
        bbox=(324.0, 340.0, 564.0, 455.0),
        spans=[
            SpanNode(page=5, text="Cation a NH4 6.21", bbox=(324.0, 340.0, 564.0, 395.0), char_start=0, char_end=17),
            SpanNode(page=5, text="aThe pseudo-cubic lattice constant (a) in Å.", bbox=(324.0, 405.0, 564.0, 455.0), char_start=18, char_end=62),
        ],
    )
    tail = _slice_non_overlapping_table_tail(straddling, [tbl_p5])
    assert tail is not None
    assert "lattice constant (a) in Å" in tail.text
    assert "NH4" not in tail.text

    # 3. Same-page overlapping split-rule continuation stitches cleanly without duplicating overlap rows
    top_t = TableNode(
        node_id="p4_top",
        page=4,
        rows=[["", "Group", "Ecoh (J/mol)", "Vm (cm3/mol)"], ["", "Phenyl", "31,940", "33.4"], ["", "-CH3", "23,550", "167.5"]],
        bbox=(155.0, 46.0, 363.0, 128.0),
        source_backend="pdfplumber-booktabs",
    )
    bot_t = TableNode(
        node_id="p4_bot",
        page=4,
        rows=[["-CH3", "23,550", "167.5"], [">C<", "4,410", "-57.6"]],
        bbox=(185.0, 70.0, 363.0, 186.0),
        source_backend="pdfplumber-booktabs",
    )
    stitched = _stitch_same_page_split_tables([top_t, bot_t], [], 595.0, 842.0)
    assert len(stitched) == 1
    assert len(stitched[0].rows) == 4
    assert stitched[0].rows[-1] == ["", ">C<", "4,410", "-57.6"]


def test_verifier_calibrates_apex_backends_and_flags_numeric_entity() -> None:
    """apex_tessellation/apex_borderless must be calibrated; numeric/parenthetical entities held from auto_accept."""
    tbl_tess = TableNode(
        node_id="p2_t",
        page=2,
        rows=[["stoichiometry", "VX (V)"], ["I-V-VI3", "16.66"]],
        bbox=(50.0, 100.0, 280.0, 160.0),
        source_backend="apex_tessellation",
        confidence=1.0,
        header_rows=1,
    )
    tbl_planar = TableNode(
        node_id="p3_t",
        page=3,
        rows=[["Layer", "Bandgap (eV)"], ["FTO", "3.5"]],
        bbox=(50.0, 100.0, 280.0, 160.0),
        source_backend="apex_planar",
        confidence=1.0,
        header_rows=1,
    )
    m_tess = MeasurementRecord(
        value=16.66, unit="V", canonical="16.66 V", si_base_value=16.66, dimension="electric_potential",
        raw="16.66 V", page=2, bbox=(200.0, 120.0, 240.0, 132.0),
        node_id="p2_t", source="table_cell", property_name="VX", entity="I-V-VI3", confidence=1.0,
    )
    m_bad_ent = MeasurementRecord(
        value=73.0, unit="%", canonical="73 %", si_base_value=73.0, dimension="dimensionless",
        raw="73 %", page=2, bbox=(200.0, 140.0, 240.0, 152.0),
        node_id="p2_t", source="table_cell", property_name="Male", entity="(58.8)", confidence=1.0,
    )
    m_planar = MeasurementRecord(
        value=3.5, unit="eV", canonical="3.5 eV", si_base_value=5.607e-19, dimension="energy",
        raw="3.5 eV", page=3, bbox=(200.0, 120.0, 240.0, 132.0),
        node_id="p3_t", source="table_cell", property_name="Bandgap", entity="FTO", confidence=1.0,
    )
    g = DocumentGraph(
        source_path="dummy.pdf",
        backend="pymupdf",
        nodes=[
            GraphNode(node_id="p2_t", kind="table", page=2, text="", table=tbl_tess, confidence=1.0),
            GraphNode(node_id="p3_t", kind="table", page=3, text="", table=tbl_planar, confidence=1.0),
        ],
        tables=[tbl_tess, tbl_planar],
        measurements=[m_tess, m_bad_ent, m_planar],
        page_summaries=[
            PageGraphSummary(page=2, width=600.0, height=800.0, backend="pymupdf", char_count=200, printable_ratio=1.0, garbage_ratio=0.0),
            PageGraphSummary(page=3, width=600.0, height=800.0, backend="pymupdf", char_count=200, printable_ratio=1.0, garbage_ratio=0.0),
        ],
    )
    calibrate_and_verify_graph(g, verify_numbers="off")
    assert m_tess.confidence < 0.85
    assert "unruled_shaded_structure" in m_tess.review_flags
    assert m_bad_ent.auto_accept is False
    assert "weak_entity" in m_bad_ent.review_flags
    assert m_planar.confidence >= 0.85


def test_scholarly_author_extraction_pipe_superscripts_and_coreshell_title() -> None:
    """Pipe-delimited Wiley authors, ASCII superscripts, multi-line titles, and A@B core-shell titles."""
    assert _split_author_candidates(
        "Begoña Tapia-\xadAlzuguren¹ | Covadonga Canga-Espina² | Patricio Molero²,³ | Azucena Aldaz¹"
    ) == ["Begoña Tapia-Alzuguren", "Covadonga Canga-Espina", "Patricio Molero", "Azucena Aldaz"]

    assert _split_author_candidates(
        "Yanming Li 1,† , Mengmeng Liu¹,²,† , Qixian Ling², Peng Guo¹,*"
    ) == ["Yanming Li", "Mengmeng Liu", "Qixian Ling", "Peng Guo"]

    # Core-shell title containing '@' must NOT be mistaken for an email affiliation block
    g = DocumentGraph(
        source_path="dummy.pdf",
        backend="pymupdf",
        nodes=[
            GraphNode(
                node_id="p1_b0", kind="paragraph", page=1, reading_order=0,
                text="Lightweight, Flexible Cellulose-Derived Carbon Aerogel@Reduced Graphene Oxide/PDMS Composites",
                bbox=(180.0, 110.0, 540.0, 190.0),
                spans=[SpanNode(page=1, text="Lightweight...", bbox=(180.0, 110.0, 540.0, 190.0), char_start=0, char_end=14, size=16.0)],
            ),
            GraphNode(
                node_id="p1_b1", kind="paragraph", page=1, reading_order=1,
                text="Ping Song¹, Bei Liu¹,², Zhonglei Ma1, Junwei Gu¹",
                bbox=(180.0, 205.0, 515.0, 235.0),
                spans=[SpanNode(page=1, text="Ping Song...", bbox=(180.0, 205.0, 515.0, 235.0), char_start=0, char_end=12, size=10.0)],
            ),
        ],
        page_summaries=[PageGraphSummary(page=1, width=600.0, height=800.0, backend="pymupdf", char_count=200, printable_ratio=1.0, garbage_ratio=0.0)],
    )
    extract_scholarly_metadata(g)
    assert g.bib_metadata is not None
    assert "Aerogel@Reduced" in (g.bib_metadata.title or "")
    assert g.bib_metadata.authors == ["Ping Song", "Bei Liu", "Zhonglei Ma", "Junwei Gu"]
