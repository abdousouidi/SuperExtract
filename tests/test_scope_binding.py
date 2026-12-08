"""Counterfactual tests on the real PDF table graph at the metrology boundary."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest

from superextract import Pipeline
from superextract.graph.model import DocumentGraph, MeasurementRecord, TableCellNode, TableNode

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def _load_pdf(relative: str, pages: str) -> DocumentGraph:
    path = BENCHMARKS / relative
    if not path.is_file():
        pytest.skip(f"Optional third-party corpus not present in public release: {relative}")
    result = Pipeline(preset="apex", verify_numbers=False).run(path, pages=pages)
    assert result.graph is not None
    return result.graph


def _claims(graph: DocumentGraph, table: TableNode) -> list[MeasurementRecord]:
    Pipeline(verify_numbers=False).run_on_graph(graph)
    return [
        m for m in graph.measurements if m.node_id == table.node_id and m.source.startswith("table")
    ]


def _assert_swapped_or_abstained(
    before: list[MeasurementRecord],
    after: list[MeasurementRecord],
    field: str,
    substitutions: dict[str, str],
) -> None:
    assert [(m.value, m.unit, m.page, m.bbox) for m in before] == [
        (m.value, m.unit, m.page, m.bbox) for m in after
    ]
    checked = 0
    followed = 0
    for old, new in zip(before, after):
        label = getattr(old, field) or ""
        expected = next((new for old, new in substitutions.items() if old in label), None)
        if expected is None:
            continue
        label_after = getattr(new, field)
        assert (label_after is not None and expected in label_after) or (
            label_after is None and new.auto_accept is False and "scope_binding_abstained" in new.review_flags
        ), (old.page, old.value, label, expected, label_after)
        checked += 1
        followed += int(label_after is not None and expected in label_after)
    assert checked >= 2
    assert followed == checked


def test_real_multilevel_header_swap_follows_source_cells() -> None:
    graph = _load_pdf("blind_holdout_v2/papers/PMC13674698/article.pdf", "7")
    table = next(t for t in graph.tables if t.header_rows > 1 and "C1s" in str(t.col_headers))
    original = _claims(graph, table)
    mutated = deepcopy(graph)
    target = next(t for t in mutated.tables if t.node_id == table.node_id)
    first = next(c for c in target.cells if c.row == 1 and c.text == "C1s")
    second = next(c for c in target.cells if c.row == 1 and c.text == "N1s")
    first.text, second.text = second.text, first.text
    changed = _claims(mutated, target)
    _assert_swapped_or_abstained(original, changed, "property_name", {"C1s": "N1s", "N1s": "C1s"})


def test_real_continued_table_row_header_swap_follows_source_cells() -> None:
    if not (BENCHMARKS / "external_corpus/pmc/PMC13648221/article.pdf").is_file():
        pytest.skip("Optional third-party corpus not present in public release: external_corpus/pmc/PMC13648221")
    # Other parser tests can activate document-wide MuPDF extensions. Recreate
    # the locked Apex geometry in a fresh interpreter, as in the benchmark.
    completed = subprocess.run(
        [
            sys.executable, "-c",
            "from runpy import run_path; import sys; "
            "run_path(sys.argv[1])['_check_continued_table_swap']()",
            str(Path(__file__).resolve()),
        ],
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert completed.returncode == 0, completed.stderr


def _check_continued_table_swap() -> None:
    graph = _load_pdf("external_corpus/pmc/PMC13648221/article.pdf", "4-5")
    table = next(t for t in graph.tables if t.stitched_pages == [4, 5])
    original = _claims(graph, table)
    mutated = deepcopy(graph)
    target = next(t for t in mutated.tables if t.node_id == table.node_id)
    rows = [next(c for c in target.cells if c.page == 5 and c.col == 0 and c.text.startswith(label))
            for label in ("Antipsychotics", "Mood stabilizers")]
    rows[0].text, rows[1].text = rows[1].text, rows[0].text
    changed = _claims(mutated, target)
    _assert_swapped_or_abstained(original, changed, "entity", {
        "Antipsychotics": "Mood stabilizers", "Mood stabilizers": "Antipsychotics",
    })


def test_qualified_header_remains_in_the_bound_claim() -> None:
    graph = _load_pdf("blind_holdout_v8/papers/PMC13672339/article.pdf", "4")
    claim = next(m for m in graph.measurements if m.source == "table_cell" and m.value == 47.9)
    assert claim.property_name == "Overall: (N = 328)"
    assert claim.entity == "Male sex"
    assert claim.binding is not None
    assert claim.binding.to_dict()["header"][0]["text"] == "Overall (N = 328)"


def test_incompatible_header_is_removed_and_equal_unit_conflict_abstains() -> None:
    table = TableNode(
        node_id="table", page=1, rows=[["Sample", "Length (m)"], ["Reference", "1 m"]],
        cells=[
            TableCellNode(0, 0, "Sample", (0, 0, 40, 10), is_header=True),
            TableCellNode(0, 1, "Length (m)", (40, 0, 80, 10), is_header=True),
            TableCellNode(0, 1, "Mass (kg)", (40, 0, 80, 10), is_header=True),
            TableCellNode(1, 0, "Reference", (0, 10, 40, 20)),
            TableCellNode(1, 1, "1 m", (40, 10, 80, 20)),
        ],
    )
    graph = DocumentGraph(source_path="", tables=[table])
    claim, = _claims(graph, table)
    assert claim.property_name == "Length" and claim.binding is not None
    table.cells[2].text = "Width (m)"
    ambiguous, = _claims(graph, table)
    assert ambiguous.property_name is None and ambiguous.auto_accept is False
    assert "scope_binding_abstained" in ambiguous.review_flags
    assert (ambiguous.value, ambiguous.unit, ambiguous.bbox) == (claim.value, claim.unit, claim.bbox)
    assert MeasurementRecord.from_dict(ambiguous.to_dict()) == ambiguous
