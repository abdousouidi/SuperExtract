"""Synthetic Red->Green tests and negative controls for Milestone 6.3 Law 5 scalar-column filter."""
from test_schema_engine_m4e import run, table


def test_unique_row_stubs_ignore_unmeasured_numeric_columns():
    rows = [
        ["Run identifier", "Angle (rad)", "Size (nm)", "Ratio"],
        ["A1", "0.1301", "53", "0.66"],
        ["B2", "0.1297", "63", "0.55"],
        ["C3", "0.1293", "64", "0.54"],
    ]
    readings = run(table(rows)).measurements
    assert len(readings) == 6
    assert [(m.entity, m.entity_basis) for m in readings] == [
        ("A1", "unique_row_stub"),
        ("A1", "unique_row_stub"),
        ("B2", "unique_row_stub"),
        ("B2", "unique_row_stub"),
        ("C3", "unique_row_stub"),
        ("C3", "unique_row_stub"),
    ]
    assert all("entity" not in m.unresolved_fields and not m.auto_accept for m in readings)
    assert all(m.entity_basis != "unique_row_stub" for m in run(table(rows), mode="off").measurements)


def test_unique_row_stubs_still_blocked_by_categorical_and_invalid_stubs():
    # 1. Competing categorical column still blocks unique_row_stub
    rows_cat = [
        ["Run identifier", "State", "Angle (rad)"],
        ["A1", "X", "0.13"],
        ["B2", "Y", "0.14"],
        ["C3", "X", "0.15"],
    ]
    readings_cat = run(table(rows_cat)).measurements
    assert len(readings_cat) == 3 and all(m.entity is None for m in readings_cat)

    # 2. Repeated, missing, or spanning stubs still block unique_row_stub
    header = ["Run identifier", "Angle (rad)", "Ratio"]
    for stubs, spans in (
        (["A1", "A1", "C3"], ()),
        (["A1", "", "C3"], ()),
        (["A1", "B2", "C3"], ((1, 0, 2, 1),)),
    ):
        rows_bad = [header, *[[stub, str(i), "0.5"] for i, stub in enumerate(stubs, 1)]]
        assert all(
            m.entity_basis != "unique_row_stub"
            for m in run(table(rows_bad, spans=spans)).measurements
        )
