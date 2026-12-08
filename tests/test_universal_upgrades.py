"""Unit, adversarial, and end-to-end tests for SuperExtract Universal Architecture upgrades."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from superextract.graph.cross_verify import (
    cross_corroborate_graph_measurements,
    enrich_tables_from_citing_prose,
)
from superextract.graph.model import (
    DocumentGraph,
    GraphNode,
    MeasurementRecord,
    PageGraphSummary,
    TableCellNode,
    TableNode,
)
from superextract.ingest.pua_decoder import build_document_pua_map, decode_pua_and_math_text
from superextract.layout.tables import (
    consolidate_wrapped_table_rows,
    extract_header_and_body_spans,
)
from superextract.metrology.measurements import extract_graph_measurements
from superextract.metrology.verifier import calibrate_and_verify_graph
from superextract.pipeline import Pipeline


def test_pua_decoder_contextual_and_negative_controls() -> None:
    fake_dicts = [
        {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {
                            "spans": [
                                {"font": "AAAAAA+AdvOT", "text": "Puri"},
                                {"font": "AAAAAA+AdvOT+e1", "text": "\ue103"},
                                {"font": "AAAAAA+AdvOT", "text": "cation and identi"},
                                {"font": "AAAAAA+AdvOT+e1", "text": "\ue103"},
                                {"font": "AAAAAA+AdvOT", "text": "cation"},
                            ]
                        },
                        {
                            "spans": [
                                {"font": "BBBBBB+AdvP4C4E74", "text": "Ip ¼ 2.5 mA"},
                            ]
                        },
                        {
                            "spans": [
                                {"font": "CCCCCC+Times", "text": "1¼ inches and À la carte"},
                            ]
                        },
                    ],
                }
            ]
        }
    ]
    pua_map = build_document_pua_map(None, fake_dicts)
    assert pua_map.get(("AdvOT+e1", "\ue103")) == "fi"
    assert pua_map.get(("AdvP4C4E74", "¼")) == "="
    # Negative controls: real fraction "1¼" and French "À la" must NOT be rewritten
    assert ("Times", "¼") not in pua_map
    assert ("Times", "À") not in pua_map
    assert decode_pua_and_math_text("1¼ inches and À la carte", "CCCCCC+Times", pua_map) == "1¼ inches and À la carte"
    assert decode_pua_and_math_text("Ip ¼ 2.5", "BBBBBB+AdvP4C4E74", pua_map) == "Ip = 2.5"


def test_wrapped_row_consolidator_digit_safe_vs_rowspan_guard() -> None:
    grid = [
        ["Sample", "a (Å)", "c (Å)", "R Factor %", "GoF"],
        ["BCT", "3.97", "3.97", "Rp = 8.40", "1.9"],
        ["", "", "", "Rwp = 10.7", ""],
        ["BCY1T", "3.98", "3.99", "Rp = 5.42", "1.5"],
    ]
    boxes = [
        [(0, 0, 50, 12), (55, 0, 95, 12), (100, 0, 140, 12), (145, 0, 220, 12), (225, 0, 260, 12)],
        [(0, 14, 50, 26), (55, 14, 95, 26), (100, 14, 140, 26), (145, 14, 220, 26), (225, 14, 260, 26)],
        [(0, 27, 50, 39), (55, 27, 95, 39), (100, 27, 140, 39), (145, 27, 220, 39), (225, 27, 260, 39)],
        [(0, 44, 50, 56), (55, 44, 95, 56), (100, 44, 140, 56), (145, 44, 220, 56), (225, 44, 260, 56)],
    ]
    merged_g, _ = consolidate_wrapped_table_rows(grid, boxes, header_rows=1, med_h=12.0)
    assert len(merged_g) == 3
    assert "Rwp = 10.7" in merged_g[1][3]

    # Rowspan guard: 3 of 4 columns populated in sub-row must NOT be merged
    rowspan_grid = [
        ["Properties", "Heat flux (kW/m²)", "Ref", "Sample"],
        ["Time to ignition (s)", "20", "120 ± 7", "250 ± 35"],
        ["", "50", "23 ± 3", "28 ± 3"],
    ]
    rowspan_boxes = [
        [(0, 0, 80, 12), (85, 0, 150, 12), (155, 0, 210, 12), (215, 0, 280, 12)],
        [(0, 14, 80, 26), (85, 14, 150, 26), (155, 14, 210, 26), (215, 14, 280, 26)],
        [(0, 27, 80, 39), (85, 27, 150, 39), (155, 27, 210, 39), (215, 27, 280, 39)],
    ]
    kept_g, _ = consolidate_wrapped_table_rows(rowspan_grid, rowspan_boxes, header_rows=1, med_h=12.0)
    assert len(kept_g) == 3
    spans = extract_header_and_body_spans(kept_g, header_row_count=1)
    assert spans.get((1, 0)) == (2, 1)


def test_transposed_table_with_condition_col_and_multirow_header_disambiguation() -> None:
    t1 = TableNode(
        node_id="t1",
        page=1,
        rows=[
            ["Properties", "Heat flux (kW/m²)", "Reference: untreated", "Sample: cHAP"],
            ["Time to ignition (s)", "20", "120 ± 7", "250 ± 35"],
            ["", "50", "23 ± 3", "28 ± 3"],
        ],
        bbox=(20.0, 20.0, 400.0, 120.0),
        header_rows=1,
    )
    t2 = TableNode(
        node_id="t2",
        page=1,
        rows=[
            ["Sample", "Area (%)", "Area (%)"],
            ["Sample", "S2p", "Before"],
            ["Wool", "2.3", "65.8"],
        ],
        bbox=(20.0, 150.0, 400.0, 240.0),
        header_rows=2,
        col_headers=["Sample", "Area (%): S2p", "Area (%): Before"],
    )
    g = DocumentGraph(
        source_path="mem.pdf",
        backend="test",
        nodes=[
            GraphNode(node_id="t1", kind="table", page=1, text="", bbox=t1.bbox, table=t1),
            GraphNode(node_id="t2", kind="table", page=1, text="", bbox=t2.bbox, table=t2),
        ],
        tables=[t1, t2],
        page_summaries=[
            PageGraphSummary(
                page=1,
                width=612,
                height=792,
                backend="test",
                char_count=100,
                printable_ratio=1.0,
                garbage_ratio=0.0,
            )
        ],
    )
    recs = extract_graph_measurements(g)
    # Transposed row 2 ("", "50", "23 ± 3", "28 ± 3") must inherit Time to ignition (s) & Heat flux = 50 kW/m²
    r_50 = [r for r in recs if r.node_id == "t1" and r.value == 28.0]
    assert len(r_50) == 1
    assert r_50[0].property_name == "Time to ignition"
    assert r_50[0].unit == "s"
    assert r_50[0].entity == "cHAP"
    assert r_50[0].condition and "50" in r_50[0].condition

    # Multi-row header: S2p is sub-property, Before is condition
    r_s2p = [r for r in recs if r.node_id == "t2" and r.value == 2.3][0]
    assert r_s2p.property_name == "Area: S2p"
    assert r_s2p.condition is None
    r_bef = [r for r in recs if r.node_id == "t2" and r.value == 65.8][0]
    assert r_bef.property_name == "Area"
    assert r_bef.condition == "Before"


def test_cross_graph_prose_unit_inheritance_and_factored_confidence() -> None:
    tbl = TableNode(
        node_id="t1",
        page=1,
        caption="Table 1. Thermal properties.",
        rows=[["Material", "Ea"], ["Cu2ZnSnS4", "42.5"]],
        bbox=(20.0, 100.0, 300.0, 180.0),
        header_rows=1,
    )
    p = GraphNode(
        node_id="p1",
        kind="paragraph",
        page=1,
        text="As shown in Table 1, activation energy (Ea) is in kJ/mol and reached 42.5 kJ/mol.",
        bbox=(20.0, 20.0, 300.0, 60.0),
    )
    g = DocumentGraph(
        source_path="mem.pdf",
        backend="test",
        nodes=[p, GraphNode(node_id="t1", kind="table", page=1, text="", bbox=tbl.bbox, table=tbl)],
        tables=[tbl],
        page_summaries=[
            PageGraphSummary(
                page=1,
                width=612,
                height=792,
                backend="test",
                char_count=100,
                printable_ratio=1.0,
                garbage_ratio=0.0,
            )
        ],
    )
    enrich_tables_from_citing_prose(g)
    recs = extract_graph_measurements(g)
    cross_corroborate_graph_measurements(g)
    t_recs = [r for r in recs if r.node_id == "t1"]
    assert len(t_recs) == 1
    assert t_recs[0].unit == "kJ/mol"
    assert "cross_corroborated" in t_recs[0].review_flags

    # Factored confidence: fallback_entity must stay low even if verified
    m_fb = MeasurementRecord(
        raw="12.3",
        value=12.3,
        unit="%",
        canonical="12.3 %",
        page=1,
        bbox=(10.0, 10.0, 40.0, 25.0),
        node_id="t1",
        entity="sample",
        property_name="Yield",
        source="table_header_inherited",
        si_base_value=0.123,
        si_base_unit="1",
        dimension="1",
        review_flags=["fallback_entity"],
    )
    g.measurements = [m_fb]
    calibrate_and_verify_graph(g, apply_calibration_map=False, verify_numbers="off")
    assert m_fb.confidence < 0.60


def test_universal_preset_e2e_and_cold_import_lazy() -> None:
    code = (
        "import sys; import superextract; "
        "assert 'onnxruntime' not in sys.modules; "
        "assert 'pymupdf.layout' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout


def test_ensure_table_cells_preserves_spans_without_duplication() -> None:
    from superextract.graph.fusion import _ensure_table_cells
    from superextract.graph.model import TableNode

    tbl = TableNode(
        node_id="t_span",
        page=1,
        rows=[
            ["Metric", "Group A", ""],
            ["", "S1", "S2"],
            ["Mat X", "1.0", "2.0"],
            ["", "3.0", "4.0"],
        ],
        bbox=(20.0, 20.0, 300.0, 140.0),
        header_rows=2,
    )
    _ensure_table_cells(tbl, 612.0, 792.0)
    by_coord = {(c.row, c.col): c for c in tbl.cells}
    assert by_coord[(0, 0)].rowspan == 2
    assert by_coord[(0, 1)].colspan == 2
    assert by_coord[(2, 0)].rowspan == 2
    # Spanned sub-slots must NOT have duplicate TableCellNodes
    assert (1, 0) not in by_coord
    assert (0, 2) not in by_coord
    assert (3, 0) not in by_coord
    assert len(tbl.cells) == 9


def test_compact_empty_rows_and_cols_and_table_filters() -> None:
    from superextract.graph.fusion import _compact_empty_rows_and_cols, _ensure_table_cells
    from superextract.graph.model import TableNode
    from superextract.layout.tables import is_plausible_table

    tbl = TableNode(
        node_id="t_spacer",
        page=1,
        rows=[
            ["", "", "", ""],
            ["Cation", "", "D", ""],
            ["NH4", "", "0.00", ""],
        ],
        bbox=(20.0, 20.0, 300.0, 120.0),
        header_rows=2,
    )
    _compact_empty_rows_and_cols(tbl)
    _ensure_table_cells(tbl, 612.0, 792.0)
    assert tbl.rows == [["Cation", "D"], ["NH4", "0.00"]]
    assert tbl.header_rows == 1

    assert not is_plausible_table(
        [
            ["www.nature.com/scientificreports", "", ""],
            ["Scientific Reports | (2025)", "", ""],
            ["15:1234", "doi", ""],
        ],
        source_backend="pdfplumber-booktabs",
    )
    assert not is_plausible_table(
        [
            ["1", "J. Smith, A. Doe, Chem. Rev. 2020", ""],
            ["2", "B. Lee, C. Wu, Nature 2021", ""],
            ["3", "D. Kim, E. Park, Science 2022", ""],
        ],
        source_backend="pdfplumber-booktabs",
    )


def test_stub_cols_si_condition_guard_and_col0_rowspan() -> None:
    from superextract.graph.model import TableNode
    from superextract.metrology.measurements import _extract_table_measurements

    t_cond = TableNode(
        node_id="t_cond",
        page=4,
        rows=[
            ["Catalytic system", "Reaction medium", "Representative reaction conditions", "Yield (%)"],
            ["MgO nanopowder", "Solvent-free", "Microwave irradiation, 150 °C, 120 min", "59.0"],
        ],
        bbox=(20.0, 20.0, 400.0, 100.0),
        header_rows=1,
    )
    recs_c = _extract_table_measurements(t_cond)
    temps = [r for r in recs_c if r.unit == "°C"]
    assert len(temps) == 1
    assert "MgO nanopowder" in (temps[0].entity or "")

    t_rspan = TableNode(
        node_id="t_rspan",
        page=21,
        rows=[
            ["TASI concentration (M)", "Scan rate (V s−1)", "Ip (mA)"],
            ["0.05a", "0.10", "3.99"],
            ["", "0.05", "3.71"],
            ["", "0.01", "2.59"],
        ],
        bbox=(20.0, 20.0, 400.0, 140.0),
        header_rows=1,
    )
    recs_r = _extract_table_measurements(t_rspan)
    ip_last = [r for r in recs_r if abs(r.value - 2.59) < 1e-6][0]
    assert ip_last.entity == "0.05a"

    sample_pdf = Path("benchmarks/pdflatex_corpus/L1_physics_thermal_twocol.pdf")
    if sample_pdf.is_file():
        res = Pipeline(calibrated_confidence=False, preset="universal").run(sample_pdf, si_normalize=True)
        assert res.graph is not None
        assert len(res.tables) >= 1
        assert len(res.measurements) >= 1
