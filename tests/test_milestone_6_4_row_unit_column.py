"""Synthetic Red->Green tests and negative controls for Milestone 6.4 row-unit Pattern B columns."""
from test_schema_engine_m4e import run, table


def test_row_unit_column_binds_multiple_right_entity_columns():
    rows = [
        ["Parameter", "Unit", "", "Layer A", "Layer B", "Layer C"],
        ["Thickness", "nm", "", "50", "50", "500"],
        ["Gap", "eV", "", "3.20", "1.60", "see Table 2"],
        ["Ratio", "—", "", "9.0", "3.0", "see Table 2"],
    ]
    tbl = table(rows)
    readings = run(tbl).measurements
    assert len(readings) == 5
    assert {(m.entity, m.property_name, m.value, m.unit) for m in readings} == {
        ("Layer A", "Thickness", 50.0, "nm"),
        ("Layer B", "Thickness", 50.0, "nm"),
        ("Layer C", "Thickness", 500.0, "nm"),
        ("Layer A", "Gap", 3.2, "eV"),
        ("Layer B", "Gap", 1.6, "eV"),
    }
    # When val_col > u_col, bbox stays on the value cell itself (x0 > 120 for col >= 3).
    assert all(m.bbox is not None and m.bbox[0] >= 120.0 for m in readings)


def test_standard_pattern_b_negative_controls_unchanged():
    # 1. Standard 3-col Pattern B (u_col == 2)
    rows_std = [
        ["Parameter", "Value", "Unit"],
        ["Length", "12.5", "m"],
        ["Mass", "3.4", "kg"],
    ]
    r_std = run(table(rows_std)).measurements
    assert [(m.property_name, m.value, m.unit) for m in r_std] == [
        ("Length", 12.5, "m"),
        ("Mass", 3.4, "kg"),
    ]

    # 2. 2-col Pattern B (col 0 numeric, u_col == 1)
    rows_2col = [
        ["Value", "Unit"],
        ["12.5", "m"],
        ["3.4", "kg"],
    ]
    r_2col = run(table(rows_2col)).measurements
    assert [(m.value, m.unit) for m in r_2col] == [(12.5, "m"), (3.4, "kg")]

    # 3. 3-col Value | Unit | Note (col 0 numeric) stays on col 0, never bleeds into col 2
    rows_note = [
        ["Value", "Unit", "Note"],
        ["12.5", "m", "100"],
        ["3.4", "kg", "200"],
    ]
    r_note = run(table(rows_note)).measurements
    assert [(m.value, m.unit) for m in r_note] == [(12.5, "m"), (3.4, "kg")]
