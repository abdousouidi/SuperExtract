"""Falsification cases for structural conditions and caption polarity."""
from copy import deepcopy
import json
from pathlib import Path

from test_schema_engine_m4e import pdf, records, run, table

ROOT = Path(__file__).resolve().parents[1]


def scored(graph, paper, source, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks/v9_unseen"))
    from benchmarks.v9_unseen.score import apex_records, claim_score, scoped_claims

    gold = json.loads((ROOT / "benchmarks/v9_unseen/gold.json").read_text())[paper]
    claims = apex_records(graph.to_dict())["claims"]
    return claim_score(scoped_claims(claims, gold["regions"]), [
        claim for claim in gold["claims"] if claim["source_table"] == source
    ])


def test_collision_requires_reused_levels(monkeypatch):
    graph = pdf("v9_unseen", "PMC10859403", "5")
    assert scored(graph, "PMC10859403", "T1", monkeypatch)["correct"] == 15
    assert {m.condition for m in records(graph, graph.tables[0])} == {
        "Scanning direction = R", "Scanning direction = F",
    }
    unique = table([["Item", "Mode", "P (V)"], ["A", "X", "1"], ["B", "Y", "2"]])
    assert all(m.condition is None for m in run(unique).measurements)
    nonreplicated = table([["Item", "Mode", "P (V)"], ["A", "X", "1"], ["A", "Y", "2"],
                           ["B", "X", "3"], ["B", "Z", "4"]])
    assert all(m.condition is None for m in run(nonreplicated).measurements)


def test_caption_subject_and_centered_rowspan(monkeypatch):
    graph = pdf("v9_unseen", "PMC13338019", "12")
    assert scored(graph, "PMC13338019", "Tab5", monkeypatch)["correct"] == 10
    readings = records(graph, next(t for t in graph.tables if (t.caption or "").startswith("Table 5")))
    assert all(m.entity_basis == "caption_subject_witness" and m.polarity_margin == 1 for m in readings)
    assert {(m.entity, m.condition) for m in readings if m.source_row == 1} == {("CsGeCl3", "ETL = PCBM")}
    synthetic = table([["Carrier", "Target", "P (V)"], ["", "Alpha", "1"], ["X", "Beta", "2"],
                       ["", "Gamma", "3"], ["", "Alpha", "4"], ["Y", "Beta", "5"], ["", "Gamma", "6"]],
                      caption="Table 1. Comparison of Alpha and Beta under varied settings.")
    from superextract.graph.model import TableCellNode
    synthetic.cells.extend([TableCellNode(1, 0, "", rowspan=3), TableCellNode(4, 0, "", rowspan=3)])
    assert [m.condition for m in run(synthetic).measurements] == [
        "Carrier = X", "Carrier = X", "Carrier = X", "Carrier = Y", "Carrier = Y", "Carrier = Y",
    ]
    for caption in (None, "Table 1. Analysis of X and Alpha", "Table 1. Analysis of Alpha but not X"):
        control = table([["Item", "State", "P (V)"], ["Alpha", "X", "1"], ["Alpha", "Y", "2"],
                         ["Beta", "X", "3"], ["Beta", "Y", "4"]], caption=caption)
        assert all(m.polarity_margin == 0 for m in run(control).measurements)
    letters = table([["Item", "State", "P (V)"], ["A", "B", "1"], ["A", "D", "2"],
                     ["C", "B", "3"], ["C", "D", "4"]], caption="Table 1. Analysis of A and B")
    assert all(m.polarity_margin == 0 for m in run(letters).measurements)


def test_trailing_replicated_descriptor_and_unique_note():
    graph = pdf("v9_unseen", "PMC13573862", "11")
    readings = records(graph, next(t for t in graph.tables if "h10/mV" in t.col_headers))
    assert {m.property_name for m in readings if m.condition == "Electrolyte concentration = 1.0 M KOH"} == {
        "h10", "Tafel slope",
    }
    trailing = table([["Item", "P (V)", "State", "Notes"], ["A", "1", "X", "one"],
                      ["B", "2", "Y", "two"], ["C", "3", "X", "three"]])
    assert [m.condition for m in run(trailing).measurements] == ["State = X", "State = Y", "State = X"]
    trailing = table([["Item", "P (V)", "Load (kg)"], ["A", "1", "2 kg"],
                      ["B", "2", "8 kg"], ["C", "3", "2 kg"]])
    # A scalar lane already emitted as a reading remains a measurement lane.
    assert all(m.condition is None for m in run(trailing).measurements)


def test_unique_flat_stratifier_and_bridge(monkeypatch):
    graph = pdf("v9_unseen", "PMC13656013", "14")
    assert scored(graph, "PMC13656013", "tab4", monkeypatch)["correct"] == 40
    bridge = pdf("v9_unseen", "PMC13717772", "6,8")
    assert scored(bridge, "PMC13717772", "tbl3", monkeypatch)["correct"] == 24
    for rows in (
        [["Item", "Mode", "State", "P (V)"], ["A", "X", "K", "1"], ["B", "X", "L", "2"],
         ["C", "Y", "K", "3"], ["D", "Y", "L", "4"]],
        [["Item", "Mode", "P (V)"], ["A", "X", "1"], ["B", "X", "2"], ["C", "X", "3"], ["D", "Y", "4"]],
    ):
        assert all(m.condition is None for m in run(table(rows)).measurements)


def test_legacy_directional_clause_removed_and_property_immutable():
    import inspect
    from superextract.metrology import schema_engine

    assert "_witnesses" not in vars(schema_engine)
    assert "schema_clause" not in inspect.getsource(schema_engine)
    rows = [["Item", "Mode", "Length (m)"], ["A", "X", "1"], ["A", "Y", "2"],
            ["B", "X", "3"], ["B", "Y", "4"]]
    a, b = (run(table(deepcopy(rows)), mode=arm).measurements for arm in ("off", "on"))
    assert [(m.property_name, m.observation_id) for m in a] == [(m.property_name, m.observation_id) for m in b]
