"""Falsification fixtures for conservation-gated edits through the Apex preset."""

from dataclasses import replace
from pathlib import Path

import pytest

from superextract import Pipeline
from superextract.graph.model import DocumentGraph, MeasurementRecord, TableNode

ROOT = Path(__file__).resolve().parents[1]


def pdf(version: int, pmc: str) -> Path:
    path = ROOT / "benchmarks" / f"blind_holdout_v{version}" / "papers" / pmc / "article.pdf"
    if not path.is_file():
        pytest.skip(f"Optional third-party corpus not present in public release: {path.name}")
    return path


def drop_outer_column(monkeypatch: pytest.MonkeyPatch, *, protect: str = "") -> None:
    """Remove the last slot while preserving its ruled geometry and native evidence."""
    from superextract import pipeline

    original = pipeline.fuse_and_order_graph

    def fuse(graph, *args, **kwargs):
        original(graph, *args, **kwargs)
        for table in tuple(graph.tables):
            if not table.rows:
                continue
            if table.rows[0][:3] != ["Test code", "Substrate name", "Result"] and table.rows[0][:3] != ["*R", "1", "2"]:
                continue
            col = len(table.rows[0]) - 1
            cells = [c for c in table.cells if c.col == col and c.bbox]
            if not cells:
                continue
            from superextract.graph.contracts_v2 import FigureRegion
            from superextract.graph.model import union_bboxes

            box = union_bboxes([c.bbox for c in cells])
            if protect == "figure":
                graph.figure_regions.append(FigureRegion("protected_figure", table.page, box, kind="plot"))
            elif protect == "neighbor":
                neighbor = TableNode("protected_neighbor", table.page, [[c.text] for c in cells], bbox=box)
                graph.tables.append(neighbor)
            for c in cells:
                c.text = ""
                table.rows[c.row][col] = ""
            if len(table.col_headers) > col:
                table.col_headers[col] = ""

    monkeypatch.setattr(pipeline, "fuse_and_order_graph", fuse)


def recovered_count(gold: frozenset[tuple[int, str, float, str]], before: DocumentGraph, after: DocumentGraph) -> int:
    def keys(graph: DocumentGraph) -> set[tuple[int, str, float, str]]:
        return {(r.page, r.property_name or "", r.value, r.unit) for r in graph.measurements if r.bbox}
    return len((keys(after) - keys(before)) & gold)


def test_v8_printed_slash_units_recover_real_observations():
    path = pdf(8, "PMC13674729")
    graph = Pipeline(preset="apex", verify_numbers=False).run(path, pages="3").graph
    table = next(t for t in graph.tables if t.rows[0][0] == "Numbering")
    assert table.rows[0][4] == "Elastic modulus /GPa"
    gold = frozenset({(3, "Elastic modulus", 1.30, "GPa"), (3, "Compressive strength", 11.90, "MPa"),
                      (3, "Tensile strength", 1.13, "MPa"), (3, "Thickness", 44.0, "m")})
    assert recovered_count(gold, DocumentGraph(str(path)), graph) == len(gold)
    assert graph.metadata["conservation_repair"]["recovered_measurements"] >= 69


def test_borderless_native_right_edge_recovery(monkeypatch: pytest.MonkeyPatch):
    drop_outer_column(monkeypatch)
    graph = Pipeline(preset="apex", verify_numbers=False).run(pdf(1, "PMC13776958"), pages="7").graph
    table = next(t for t in graph.tables if t.rows[0][0] == "Test code")
    assert table.rows[0][-1] == "Result"
    assert [r[-1] for r in table.rows[1:]] == ["-"] * 7 + ["+"] + ["-"] * 3 + ["+"] + ["-"] * 3
    assert graph.metadata["conservation_repair"]["recovered_cells"] == 15


def test_twins_keep_their_own_native_values(monkeypatch: pytest.MonkeyPatch):
    path = pdf(6, "PMC11068795")
    baseline = Pipeline(preset="apex", verify_numbers=False).run(path, pages="8-9").graph
    twins = {t.page: [r[-1] for r in t.rows] for t in baseline.tables if t.rows[0][:3] == ["*R", "1", "2"]}
    assert set(twins) == {8, 9}
    assert twins[8] != twins[9]
    drop_outer_column(monkeypatch)
    after = Pipeline(preset="apex", verify_numbers=False).run(path, pages="8-9").graph
    assert {t.page: [r[-1] for r in t.rows] for t in after.tables if t.rows[0][:3] == ["*R", "1", "2"]} == twins


@pytest.mark.parametrize("protected", ["figure", "neighbor"])
def test_protected_spans_are_never_reopened(monkeypatch: pytest.MonkeyPatch, protected: str):
    drop_outer_column(monkeypatch, protect=protected)
    graph = Pipeline(preset="apex", verify_numbers=False).run(pdf(1, "PMC13776958"), pages="7").graph
    table = next(t for t in graph.tables if t.rows[0][0] == "Test code")
    assert all(not r[-1] for r in table.rows)
    assert graph.metadata["conservation_repair"]["recovered_cells"] == 0
    assert any(a["status"] == f"protected_{protected}" for a in graph.metadata["conservation_repair"]["intervals"])


def test_no_op_and_displacing_rewrite_score_zero():
    from superextract.graph.conservation_repair import preserves_measurements

    record = MeasurementRecord("3.0", 3.0, "eV", "3.0 eV", 1, (1, 2, 3, 4), "t", property_name="energy")
    same_value_elsewhere = replace(record, bbox=(5, 2, 7, 4))
    graph = DocumentGraph("control", measurements=[record])
    before = graph.to_dict()
    gold = frozenset({(1, "energy", 3.0, "eV"), (1, "energy", 6.0, "eV")})
    assert recovered_count(gold, graph, graph) == 0
    assert preserves_measurements([record], [record])
    for bad in (replace(record, value=1.5), replace(record, value=0.0), same_value_elsewhere,
                replace(record, property_name="unrelated")):
        assert not preserves_measurements([record], [bad, replace(record, value=6.0)])
    assert graph.to_dict() == before


def test_wrong_native_rewrite_leaves_the_graph_unchanged(monkeypatch: pytest.MonkeyPatch):
    from superextract.graph import conservation_repair

    drop_outer_column(monkeypatch)
    reopen = conservation_repair._reopen_side

    def wrong_reopen(table, ledger, slots):
        proposal, status = reopen(table, ledger, slots)
        assert proposal is not None
        proposal.table.rows[1][0] = "displaced source observation"
        return proposal, status

    monkeypatch.setattr(conservation_repair, "_reopen_side", wrong_reopen)
    graph = Pipeline(preset="apex", verify_numbers=False).run(pdf(1, "PMC13776958"), pages="7").graph
    table = next(t for t in graph.tables if t.rows[0][0] == "Test code")
    assert table.rows[1][0] == "A_ARARR"
    assert all(not row[-1] for row in table.rows)
    assert next(n for n in graph.nodes if n.node_id == table.node_id).table is table
    assert graph.metadata["conservation_repair"]["recovered_cells"] == 0
    assert graph.metadata["conservation_repair"]["intervals"][0]["status"] == "incumbent_cell_displaced"
