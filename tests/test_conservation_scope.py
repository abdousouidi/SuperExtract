"""Milestone 3B native-scope falsification cases."""

from pathlib import Path

import pytest

from superextract import Pipeline
from superextract.graph.model import BindingAnchor, TableCellNode, TableNode

V8 = Path(__file__).resolve().parents[1] / "benchmarks/blind_holdout_v8"


def test_parent_scope_inherits_and_child_scope_overrides():
    from superextract.metrology.scope_binding import compile_scope

    table = TableNode("t", 1, [["Sample", "Load (MPa)", "", ""],
                                 ["", "A", "B (GPa)", "C (dimensionless)"],
                                 ["X", "1", "2", "3"]], header_rows=2)
    table.cells = [TableCellNode(0, 1, "Load (MPa)", is_header=True, colspan=3),
                   *(TableCellNode(1, i, t, is_header=True) for i, t in enumerate(table.rows[1]) if t)]
    scope = compile_scope(table, 2)
    assert scope.unit_at(2, 1)[0] == "MPa"
    assert scope.unit_at(2, 2)[0] == "GPa"
    assert scope.unit_at(2, 3) is None


def test_caption_scope_abstains_for_conflicting_units_and_citations():
    from superextract.metrology.scope_binding import compile_scope

    table = TableNode("t", 1, [["Sample", "Load", "Ref."], ["A", "2", "2020"]])
    table.cells = [TableCellNode(0, i, t, is_header=True) for i, t in enumerate(table.rows[0])]
    happy = BindingAnchor(-1, -1, 1, (0, 0, 20, 10), "Table 1. Measured load, MPa.")
    conflicting = BindingAnchor(-1, -1, 1, (0, 0, 20, 10), "Table 1. Load (MPa) and force (N).")
    scoped = compile_scope(table, 1, caption=happy)
    assert scoped.unit_at(1, 1) == ("MPa", (happy, table_anchor(table.cells[1])), None)
    assert scoped.unit_at(1, 2) is None
    assert compile_scope(table, 1, caption=conflicting).unit_at(1, 1) is None


def table_anchor(cell):
    return BindingAnchor(cell.row, cell.col, 1, cell.bbox, cell.text)


@pytest.mark.parametrize("protection", ["figure", "neighbor"])
def test_margin_halo_respects_exclusive_span_ownership(protection):
    from superextract.graph.conservation_repair import PageLedger

    cell, table = (10, 10, 60, 22), (10, 0, 180, 60)
    words = [(8.0, 12.0, 14.0, 18.0, "23"), (14.0, 11.0, 18.0, 17.0, "–¹")]
    assert [w.text for w in PageLedger.build(words, [], []).edge_spans(cell, table)] == ["23", "–¹"]
    protected = (7, 10, 10, 20)
    ledger = PageLedger.build(words, [protected] if protection == "figure" else [],
                              [protected] if protection == "neighbor" else [])
    assert ledger.edge_spans(cell, table) == ()


@pytest.mark.parametrize(("pmc", "page", "table_id", "unit", "minimum"), [
    ("PMC13302510", 3, "p3_tbl_booktabs_0", "wt%", 11),
    ("PMC10914993", 10, "p10_tbl_aplanar_0", "cm⁻¹", 8),
    ("PMC13811706", 13, "p13_tbl_booktabs_0", "wt%", 11),
])
def test_real_scope_alarm_recovery(pmc, page, table_id, unit, minimum):
    pdf_path = V8 / "papers" / pmc / "article.pdf"
    if not pdf_path.is_file():
        pytest.skip("Optional third-party corpus not present in public release")
    result = Pipeline(preset="apex", verify_numbers=False).run(pdf_path, pages=str(page))
    graph = result.graph
    restored = [m for m in graph.measurements if m.node_id == table_id]
    assert len(restored) >= minimum
    assert all(m.unit == unit and m.bbox and m.page == page and m.binding and m.binding.header
               and not m.auto_accept for m in restored)
    assert all(not m.raw.startswith(("<", "≤", ">", "≥")) for m in restored)
    assert not any(a.get("table_id") == table_id and a["code"] == "SILENT_MEASUREMENT_DROP"
                   for a in graph.metadata["conservation_audit"]["alarms"])
    if unit == "cm⁻¹":
        assert sorted(m.value for m in restored) == [459, 1110, 1453, 1458, 1614, 2872, 3299, 3432]
        assert all(m.raw.endswith("¹") for m in restored)
        assert graph.metadata["conservation_repair"]["intervals"][0]["non_measurement_columns"] == [2]


def test_final_addendum_verifies_the_jats_replacements():
    audited = V8.parent / "v8_jats_audited" / "si_addendum.json"
    if not audited.is_file() or not (V8 / "papers" / "PMC10914993" / "article.nxml").is_file():
        pytest.skip("Optional third-party corpus/addendum not present in public release")
    from benchmarks.external_eval import parse_pmc_jats_ground_truth
    from benchmarks.si_addendum import load_si_addendum

    deltas = load_si_addendum(audited, V8)
    assert sum(len(delta.additions) for delta in deltas.values()) == 172
    replacements = deltas["PMC10914993"]
    old = parse_pmc_jats_ground_truth(V8 / "papers" / "PMC10914993" / "article.nxml")["si_quantities"]
    assert len(replacements.removals) == 8
    assert all(q["unit"] == "cm" and "range_min" in q for q in replacements.removals)
    assert all(q["unit"] == "cm⁻¹" and "range_min" not in q for q in replacements.additions)
    assert len(replacements.apply(old)) == len(old)
