"""Synthetic controls for unique row stubs and native unit-bearing header scopes."""
from test_schema_engine_m4e import run, table


def test_unique_identifier_rows_are_structural_entities():
    rows = [["Run identifier", "Length (m)"], ["A1", "1.2"], ["B2", "2.3"], ["C3", "3.4"]]
    readings = run(table(rows)).measurements
    assert [(m.entity, m.entity_basis) for m in readings] == [
        ("A1", "unique_row_stub"), ("B2", "unique_row_stub"), ("C3", "unique_row_stub"),
    ]
    assert all("entity" not in m.unresolved_fields and not m.auto_accept for m in readings)
    assert all("scope_binding_abstained" not in m.review_flags for m in readings)
    assert [m.structural_key[0].text for m in readings] == ["A1", "B2", "C3"]
    assert all(m.entity_basis != "unique_row_stub" for m in run(table(rows), mode="off").measurements)


def test_repeated_missing_and_spanning_stubs_are_ineligible():
    header = ["Run identifier", "Length (m)"]
    for stubs, spans in ((["A1", "A1", "C3"], ()), (["A1", "", "C3"], ()),
                         (["A1", "B2", "C3"], ((1, 0, 2, 1),))):
        rows = [header, *[[stub, str(i)] for i, stub in enumerate(stubs, 1)]]
        assert all(m.entity_basis != "unique_row_stub" for m in run(table(rows, spans=spans)).measurements)


def test_prose_header_promotes_label_row_and_binds_units():
    rows = [
        ["", "The entries below are grouped by design and the unit appears next to the quantity.", ""],
        ["Item", "Length / m", "Mass (g)"],
        ["A", "1.2", "8"],
        ["B", "2.3", "9"],
    ]
    graph = run(table(rows))
    assert [(m.source_row, m.property_name, m.value, m.unit) for m in graph.measurements] == [
        (2, "Length", 1.2, "m"), (2, "Mass", 8.0, "g"),
        (3, "Length", 2.3, "m"), (3, "Mass", 9.0, "g"),
    ]


def test_numeric_body_row_cannot_be_promoted():
    from superextract.metrology.measurements import _resolve_table_headers

    grid = table([["", "", ""], ["Item", "Length (m)", "2–4"], ["A", "3", "5"]])
    assert _resolve_table_headers(grid)[1] == 1


def test_unbound_numeric_axis_bind_to_unit_on_property_cell():
    rows = [["Item", "Quantity", "-5%", "+5%"],
            ["A", "Length (m)", "1.2", "2.3"],
            ["B", "Length (m)", "3.4", "4.5"]]
    readings = run(table(rows)).measurements
    assert [(m.entity, m.property_name, m.value, m.unit, m.condition) for m in readings] == [
        ("A", "Length", 1.2, "m", "-5%"), ("A", "Length", 2.3, "m", "+5%"),
        ("B", "Length", 3.4, "m", "-5%"), ("B", "Length", 4.5, "m", "+5%"),
    ]


def test_original_slash_and_parenthesized_units_in_one_header():
    rows = [["Item", "Length / m", "Amount (µmol)"], ["A", "3.2", "5.0"]]
    readings = run(table(rows)).measurements
    assert [(m.property_name, m.value, m.unit) for m in readings] == [
        ("Length", 3.2, "m"), ("Amount", 5.0, "µmol"),
    ]


def test_spans_outside_the_stub_and_competing_axes_are_ineligible():
    rows = [["Run identifier", "State", "Length (m)"],
            ["A1", "X", "1"], ["B2", "Y", "2"], ["C3", "X", "3"]]
    readings = run(table(rows)).measurements
    assert len(readings) == 3 and all(m.entity is None for m in readings)

    rows = [["Run identifier", "Length (m)", "Mass (g)"],
            ["A1", "1", "4"], ["B2", "2", "5"], ["C3", "3", "6"]]
    readings = run(table(rows, spans=((0, 1, 1, 2),))).measurements
    assert readings and all(m.entity_basis != "unique_row_stub" for m in readings)
