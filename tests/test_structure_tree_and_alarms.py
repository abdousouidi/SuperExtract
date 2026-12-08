"""Tests for structure-tree probe, stacked-twin alarm, borderless widening,
and range-midpoint honesty (2026-11-27 senior-coder debate execution)."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from superextract import Pipeline
from superextract.ingest.structure_tree import probe_structure_tree

_V6_PAPERS = sorted(Path(__file__).resolve().parent.parent.glob(
    "benchmarks/blind_holdout_v6/papers/*/article.pdf"
))


def _draw_borderless_short_caption(path: Path) -> None:
    """Wide borderless table under a short caption (regression: column drop)."""
    doc = pymupdf.Document()
    page = doc.new_page(width=595, height=842)
    rows = [
        ["Catalyst", "Rate (mmol/h)", "Selectivity (%)"],
        ["Ni-1", "14.2", "87.3"],
        ["Ni-2", "18.9", "84.1"],
        ["Co-1", "9.6", "91.8"],
        ["Co-2", "11.4", "90.2"],
    ]
    page.insert_text((140, 170), "Table 3: Catalytic performance", fontsize=10, fontname="helv")
    for i, row in enumerate(rows):
        for j, (cell, x) in enumerate(zip(row, [140, 260, 420])):
            page.insert_text((x, 200 + i * 22), cell, fontsize=10, fontname="helv")
    doc.save(str(path))


def _draw_stacked_twin(path: Path) -> None:
    """Two adjacent panels with identical headers fused under one caption."""
    doc = pymupdf.Document()
    page = doc.new_page(width=595, height=842)
    header = ["Sample", "Voc (V)", "FF (%)"]
    a = [[f"A-{i}", f"0.6{i % 10}", f"6{i}.2"] for i in range(1, 13)]
    b = [[f"B-{i}", f"0.6{i % 10}", f"6{i}.5"] for i in range(1, 13)]
    page.insert_text((60, 70), "Table 3: Cell parameters (top: batch A, bottom: batch B)",
                     fontsize=9, fontname="helv")
    cols_x = [60, 150, 250, 320]
    ty = 88
    all_rows = [header] + a + [header] + b
    for x in cols_x:
        page.draw_line((x, ty), (x, ty + 20 * len(all_rows)), width=0.8)
    for i in range(len(all_rows) + 1):
        w = 0.8 if i in (0, len(header), len(header) + len(a), len(all_rows)) else 0.35
        page.draw_line((60, ty + i * 20), (320, ty + i * 20), width=w)
    for i, row in enumerate(all_rows):
        for j, cell in enumerate(row):
            page.insert_text((cols_x[j] + 6, ty + (i + 1) * 20 - 6), cell,
                             fontsize=9, fontname="helv")
    doc.save(str(path))


def _draw_range_prose(path: Path) -> None:
    doc = pymupdf.Document()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 120), "The bandgap ranged from 1.5 to 1.6 eV across batches.",
                     fontsize=10.5, fontname="helv")
    doc.save(str(path))


def test_structure_tree_probe_detects_rich_tagged_papers() -> None:
    if not _V6_PAPERS:
        pytest.skip("blind_holdout_v6 corpus not present")
    rich = 0
    tagged = 0
    for path in _V6_PAPERS:
        doc = pymupdf.open(str(path))
        probe = probe_structure_tree(doc)
        doc.close()
        if probe is None:
            continue
        tagged += 1
        assert probe["tagged"] is True
        assert isinstance(probe["element_counts"], dict)
        rich += int(probe["rich"])
    assert tagged >= 5
    assert rich >= 3


def test_pipeline_metadata_carries_structure_and_contract(tmp_path: Path) -> None:
    if not _V6_PAPERS:
        pytest.skip("blind_holdout_v6 corpus not present")
    res = Pipeline(preset="apex").run(str(_V6_PAPERS[0]), si_normalize=True)
    st = res.graph.metadata.get("structure_tree")
    if st is not None:
        assert st["tagged"] is True
        assert {"tagged", "rich", "semantic_count", "element_counts"} <= set(st)
    assert res.graph.metadata.get("alarm_contract") == "warning_only"
    # untagged synthetic: no structure_tree key, contract still present
    pdf = tmp_path / "plain.pdf"
    _draw_range_prose(pdf)
    res2 = Pipeline(preset="apex").run(str(pdf), si_normalize=True)
    assert res2.graph.metadata.get("structure_tree") is None
    assert res2.graph.metadata.get("alarm_contract") == "warning_only"


def test_borderless_short_caption_no_column_drop(tmp_path: Path) -> None:
    pdf = tmp_path / "a3_style.pdf"
    _draw_borderless_short_caption(pdf)
    res = Pipeline(preset="apex").run(str(pdf), si_normalize=True)
    tables = res.graph.tables if res.graph else []
    assert tables, "borderless table missing"
    header = tables[0].rows[0]
    assert "Selectivity" in " ".join(str(c) for c in header), (
        f"right-hand column dropped again: {header}"
    )


def test_stacked_twin_alarm_fires(tmp_path: Path) -> None:
    pdf = tmp_path / "twin.pdf"
    _draw_stacked_twin(pdf)
    res = Pipeline(preset="apex").run(str(pdf), si_normalize=True)
    audit = res.graph.metadata.get("conservation_audit") or {}
    codes = [a.get("code") for a in audit.get("alarms", [])]
    assert "STACKED_TWIN_HEADER" in codes
    twin = next(a for a in audit["alarms"] if a["code"] == "STACKED_TWIN_HEADER")
    assert twin["rows_before_twin"] >= 3
    assert twin["rows_after_twin"] >= 3


def test_range_midpoint_declared_not_silent(tmp_path: Path) -> None:
    pdf = tmp_path / "range.pdf"
    _draw_range_prose(pdf)
    res = Pipeline(preset="apex").run(str(pdf), si_normalize=True)
    mids = [
        m for m in res.measurements
        if getattr(m, "range_min", None) is not None and getattr(m, "range_max", None) is not None
    ]
    assert mids, "range measurement missing"
    for m in mids:
        assert m.uncertainty is not None
        assert m.uncertainty == pytest.approx(0.5 * (m.range_max - m.range_min))
        assert "range_midpoint" in (m.review_flags or [])
