"""Tests for general table filtering, header/unit/entity binding, symbol recovery, ONNX pad/unpad, and heading splitting."""

from __future__ import annotations

from superextract.graph.ingest import _ProvenanceLineData, _split_heading_transition_lines
from superextract.graph.model import (
    DocumentGraph,
    MeasurementRecord,
    SpanNode,
    TableCellNode,
    TableNode,
)
from superextract.layout.onnx_table import _is_better_table, decode_slanet_structure
from superextract.layout.tables import infer_multicolumn_headers, is_plausible_table
from superextract.metrology.measurements import _extract_table_measurements, _strip_header_unit
from superextract.metrology.symbol_recovery import _apply_symbol_to_header, _header_needs_recovery
from superextract.metrology.verifier import calibrate_and_verify_graph
from superextract.normalize.si import extract_header_unit


def test_is_plausible_table_rejects_running_headers_prose_and_chart_axes() -> None:
    # Running header on page 3 (with and without bbox)
    assert not is_plausible_table(
        [["ACS Omega", "http://pubs.acs.org/journal/acsodf", "Article"], ["Scheme 1. Mechanism", "", ""]],
        source_backend="booktabs",
        page_num=3,
    )
    assert not is_plausible_table(
        [["Energies 2022, 15, 3797", "", "7 of 21"], ["0", "0", ""]],
        source_backend="pymupdf_caption_rescue",
        page_num=7,
        bbox=(35.5, 57.1, 559.7, 106.6),
        page_height=842.0,
    )
    # 2-column body prose
    assert not is_plausible_table(
        [
            ["Central Asia before the EOT. However, we note that vegetation pro-", "high atmospheric pCO2 45. Our re-analysis of these climatic model"],
            ["ductivity and cover in a high-CO2 world, such as the Eocene, may have", "simulations showed consistently low average AI values from the mid-"],
        ],
        source_backend="pymupdf_caption_rescue",
        page_num=4,
    )
    # Month-axis bar chart
    assert not is_plausible_table(
        [
            ["Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec", ""],
            ["", "0.7"],
            ["", "0.6"],
        ],
        source_backend="booktabs",
        page_num=10,
    )
    # 2-column y-axis tick ladder
    assert not is_plausible_table(
        [["(mm", ""], ["-6", ""], ["-4", ""], ["-2", ""]],
        source_backend="pymupdf_caption_rescue",
        page_num=9,
    )
    # Real 2-column numeric table must still pass
    assert is_plausible_table(
        [["Tangential Stress Criterion (Ts)", "Rockburst Tendency"], ["Ts >= 0.7", "Violent"], ["0.5 <= Ts < 0.7", "Moderate"]],
        source_backend="booktabs",
        page_num=11,
    )


def test_infer_multicolumn_headers_no_sideways_bleed() -> None:
    rows = [
        ["Site", "Best", "", "PV", "WT"],
        ["No.", "Case", "Architecture", "(kW)", "(kW)"],
        ["1", "i", "PV-Battery", "31.4", "0"],
    ]
    hdr_rows, col_hdrs, _ = infer_multicolumn_headers(rows, header_row_count=2)
    assert hdr_rows == 2
    assert col_hdrs[2] == "Architecture"
    assert "Best" not in col_hdrs[2]


def test_colon_prefixed_header_unit_and_strip() -> None:
    assert extract_header_unit("Content%: C1s") == "%"
    assert extract_header_unit("Area%: -C-C-") == "%"
    assert _strip_header_unit("Content%: C1s") == "Content: C1s"


def test_stub_composition_forward_fill_and_fallback_calibration() -> None:
    tbl = TableNode(
        node_id="t1",
        page=1,
        rows=[
            ["Site No.", "Best Case", "Architecture", "PV (kW)"],
            ["1", "i", "PV-Battery", "31.4"],
            ["", "ii", "PV-WT-Battery", "31.2"],
        ],
        header_rows=1,
        col_headers=["Site No.", "Best Case", "Architecture", "PV (kW)"],
        confidence=0.95,
    )
    recs = _extract_table_measurements(tbl)
    assert len(recs) == 2
    assert recs[0].entity == "1; i; PV-Battery"
    assert recs[1].entity == "1; ii; PV-WT-Battery"
    assert "fallback_entity" not in recs[0].review_flags

    # Fallback entity must be penalized and blocked from auto_accept
    g = DocumentGraph(
        source_path="dummy.pdf",
        tables=[
            TableNode(
                node_id="t2",
                page=1,
                rows=[["PV (kW)"], ["10.5"]],
                caption="Table 2. Results.",
                confidence=0.95,
            )
        ],
        measurements=[
            MeasurementRecord(
                raw="10.5",
                value=10.5,
                unit="kW",
                canonical="10.5 kW",
                page=1,
                bbox=(10.0, 10.0, 40.0, 20.0),
                node_id="t2",
                entity="Table 2. Results.",
                property_name="PV",
                source="table_header_inherited",
                confidence=0.95,
                si_base_value=10500.0,
                si_base_unit="W",
                dimension="power",
                review_flags=["fallback_entity"],
            )
        ],
    )
    calibrate_and_verify_graph(g, apply_calibration_map=False, verify_numbers="off")
    m = g.measurements[0]
    assert m.auto_accept is False
    assert m.confidence <= 0.70
    assert "fallback_entity" in m.review_flags


def test_symbol_recovery_font_switch_mu_and_ohm() -> None:
    assert _header_needs_recovery("Ip (mA)")
    assert _apply_symbol_to_header("Ip (mA)", "µ") == "Ip (µA)"
    assert _apply_symbol_to_header("R (W·cm)", "Ω") == "R (Ω·cm)"


def test_split_heading_transition_lines_bmc_and_acs() -> None:
    def _mk_line(text: str, font: str, size: float, bold: bool, y: float) -> _ProvenanceLineData:
        sp = SpanNode(
            text=text,
            page=1,
            bbox=(50.0, y, 300.0, y + 10.0),
            char_start=0,
            char_end=len(text),
            font=font,
            size=size,
            is_bold=bold,
        )
        return _ProvenanceLineData(
            text=text,
            bbox=(50.0, y, 300.0, y + 10.0),
            span_nodes=[sp],
            char_weights=[],
        )

    bmc_lines = [
        _mk_line("Results and discussion", "MyriadPro-Bold", 10.3, True, 85.0),
        _mk_line("Characterization of SA-Lipo", "MyriadPro-Semibold", 9.2, True, 99.0),
        _mk_line("Electrophoretic light scattering results showed narrow size distribution.", "WarnockPro-Regular", 9.8, False, 114.0),
    ]
    groups = _split_heading_transition_lines(bmc_lines)
    assert len(groups) == 3
    assert groups[0][0].text == "Results and discussion"
    assert groups[1][0].text == "Characterization of SA-Lipo"

    acs_lines = [
        _mk_line("■INTRODUCTION", "ArnoPro-Regular", 10.0, False, 380.0),
        _mk_line("Low cost and reusability of LDH catalysts are widely studied.", "ArnoPro-Regular", 10.0, False, 395.0),
    ]
    acs_groups = _split_heading_transition_lines(acs_lines)
    assert len(acs_groups) == 2
    assert acs_groups[0][0].text == "■INTRODUCTION"


def test_onnx_better_table_guard_and_decode() -> None:
    old_tbl = TableNode(node_id="t0", page=1, rows=[["A", "B", "C", "D"], ["1", "2", "3", "4"], ["5", "6", "7", "8"]])
    # Reject column-shrinking replacement on SILENT_MEASUREMENT_DROP
    assert not _is_better_table([["A", "B"], ["1", "2"], ["5", "6"]], old_tbl, {"SILENT_MEASUREMENT_DROP"})
    # Accept wider replacement on COLLAPSED_COLUMNS
    assert _is_better_table([["A", "B", "C", "D", "E"], ["1", "2", "3", "4", "5"], ["6", "7", "8", "9", "0"]], old_tbl, {"COLLAPSED_COLUMNS"})
    cells = decode_slanet_structure(
        ["<thead>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</thead>", "<tbody>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</tbody>"],
        [[0.0, 0.0, 0.5, 0.5], [0.5, 0.0, 1.0, 0.5], [0.0, 0.5, 0.5, 1.0], [0.5, 0.5, 1.0, 1.0]],
        (0.0, 0.0, 100.0, 100.0),
    )
    assert len(cells) == 4
    assert cells[3].bbox == (50.0, 50.0, 100.0, 100.0)
