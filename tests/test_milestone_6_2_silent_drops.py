"""Synthetic Red->Green tests and negative controls for Milestone 6.2b structural/unit fixes."""
from test_schema_engine_m4e import run, table

from superextract.graph.conservation_repair import _slash_header
from superextract.metrology.measurements import _resolve_table_headers, _strip_header_unit
from superextract.normalize.si import extract_header_unit, parse_recognized_unit


def test_ohm_unit_and_conservation_slash_contract():
    assert parse_recognized_unit("Ohm") == "Ω"
    assert parse_recognized_unit("ohm") == "Ω"
    assert extract_header_unit("R1 (Ohm)") == "Ω"
    assert extract_header_unit("R1 / Ohm") == "Ω"
    assert _strip_header_unit("R1 / Ohm") == "R1"
    assert _slash_header("R1/Ohm") == ("R1", "Ω")

    # Negative controls: compact slash stays owned by conservation_repair._slash_header
    assert extract_header_unit("R1/Ohm") is None
    assert extract_header_unit("K/Fe") is None
    assert extract_header_unit("C/N") is None
    assert extract_header_unit("Velocity, m/s²") == "m/s²"


def test_footnote_promotion_allows_numeric_prefixed_formula_headers():
    rows = [
        [
            "",
            "",
            "Values are reported as mean ± standard deviation from four replicates per condition.",
            "",
            "",
        ],
        ["X (V)", "n", "A/B", "100A/(A + B) (%)", "Sum (at%)"],
        ["-0.20", "4", "1.26", "55.79", "99.98"],
        ["-0.10", "4", "1.32", "56.94", "100.03"],
        ["0.00", "4", "1.27", "55.93", "99.83"],
    ]
    tbl = table(rows)
    headers, body_start = _resolve_table_headers(tbl)
    assert body_start == 2
    assert headers[3] == "100A/(A + B) (%)"

    readings = run(tbl).measurements
    units = {m.unit for m in readings}
    assert units == {"V", "%", "at%"}
    assert len(readings) == 9


def test_footnote_promotion_negative_control_numeric_body_row():
    grid = table([["", "", ""], ["Item", "Length (m)", "2–4"], ["A", "3", "5"]])
    assert _resolve_table_headers(grid)[1] == 1


def test_unit_subheader_row_merges_into_unitless_header():
    rows = [
        ["Item", "Angle", "Size", "Strain", "Density"],
        ["Code", "(rad)", "D (nm)", "3 × 10⁻³", "d × 10⁻⁴ (nm-2)"],
        ["A1", "0.1301", "53", "0.66", "3.56"],
        ["B2", "0.1297", "63", "0.55", "2.52"],
        ["C3", "0.1293", "64", "0.54", "2.44"],
    ]
    tbl = table(rows)
    tbl.col_headers = list(rows[0])
    headers, body_start = _resolve_table_headers(tbl)
    assert body_start == 2
    assert extract_header_unit(headers[1]) == "rad"
    assert extract_header_unit(headers[2]) == "nm"
    assert extract_header_unit(headers[4]) == "nm⁻²"

    readings = run(tbl).measurements
    assert len(readings) == 9
    assert {(m.entity, m.unit) for m in readings if m.entity == "A1"} == {
        ("A1", "rad"),
        ("A1", "nm"),
        ("A1", "nm⁻²"),
    }


def test_unit_subheader_merge_negative_controls():
    # 1. Row 0 already has a unit -> do not merge row 1
    t_has_unit = table([
        ["Item", "Length (m)", "Mass"],
        ["Code", "(cm)", "(g)"],
        ["A1", "1.2", "3.4"],
    ])
    t_has_unit.col_headers = list(t_has_unit.rows[0])
    assert _resolve_table_headers(t_has_unit)[1] == 1

    # 2. Row 1 is a body row with inline SI quantities -> do not merge row 1
    t_si_body = table([
        ["Item", "Metric A", "Metric B"],
        ["A1", "1.2 m", "3.4 s"],
        ["B2", "2.3 m", "4.5 s"],
    ])
    t_si_body.col_headers = list(t_si_body.rows[0])
    assert _resolve_table_headers(t_si_body)[1] == 1

    # 3. Row 1 is a plain numeric body row -> do not merge row 1
    t_num_body = table([
        ["Item", "Metric A", "Metric B"],
        ["A1", "1.2", "3.4"],
        ["B2", "2.3", "4.5"],
    ])
    t_num_body.col_headers = list(t_num_body.rows[0])
    assert _resolve_table_headers(t_num_body)[1] == 1

    # 4. Row 1 has only 1 unit-bearing cell -> do not merge row 1
    t_one_unit = table([
        ["Item", "Metric A", "Metric B"],
        ["Code", "(m)", "Note"],
        ["A1", "1.2", "ok"],
    ])
    t_one_unit.col_headers = list(t_one_unit.rows[0])
    assert _resolve_table_headers(t_one_unit)[1] == 1
