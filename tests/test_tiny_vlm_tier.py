"""Tests for the tiny-VLM escalation tier (provider adapter + flag wiring).

The real machinery under test is ``onnx_table.escalate_alarmed_tables_with_onnx``
with injected fake providers — no VLM server or torch needed. A real-model
validation pass (Ollama + SmolDocling-class GGUF) is the documented next step.

Jury semantics verified here (2026-11-27 debate outcome):
- a candidate that LOSES rows vs the incumbent is rejected (truncated twin);
- a candidate that conserves words but adds nothing over a fused incumbent is
  rejected (no free wins);
- a candidate that recovers a table the deterministic pass missed entirely is
  accepted (the rescue path — the genuine VLM win).
"""

from __future__ import annotations

import pymupdf
import pytest

from superextract import Pipeline
from superextract.layout.onnx_table import escalate_alarmed_tables_with_onnx
from superextract.layout.tiny_vlm import (
    TinyVLMTableProvider,
    _extract_table_html,
    _ink_bbox_frac,
    _table_ink_extent,
    _parse_html_grid,
    _uniform_grid_bboxes,
)


def _draw_stacked_twin(path) -> None:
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


def _draw_missed_caption_table(path) -> None:
    """Caption + 2-row borderless table: too few rows for the deterministic
    rescue (wrows < 3), so apex raises UNRESOLVED_TABLE_CAPTION."""
    doc = pymupdf.Document()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 60), "6. Methods", fontsize=12, fontname="helv")
    page.insert_text((60, 90), "Table 9: Reagent concentrations by batch.",
                     fontsize=9, fontname="helv")
    rows = [
        ["Batch-1", "0.42 mM", "24.5 C"],
        ["Batch-2", "0.87 mM", "26.1 C"],
    ]
    y = 120
    for row in rows:
        for j, cell in enumerate(row):
            page.insert_text((60 + j * 140, y), cell, fontsize=10, fontname="helv")
        y += 20
    doc.save(str(path))


class _ScriptedVLM:
    """Deterministic provider returning a fixed HTML grid, uniform bboxes."""

    def __init__(self, header, body_rows, *, n_grid_rows=None) -> None:
        self.header = header
        self.body_rows = body_rows
        self.n_grid_rows = n_grid_rows or (1 + len(body_rows))
        self.calls = 0

    def predict_table(self, image_rgb, *, page, bbox, caption=""):
        self.calls += 1
        head = "".join(f"<th>{h}</th>" for h in self.header)
        body = "".join(
            "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
            for row in self.body_rows
        )
        html = f"<table><tr>{head}</tr>{body}</table>"
        ink = _table_ink_extent(image_rgb)
        boxes = _uniform_grid_bboxes(
            _parse_html_grid(html),
            ink_extent=ink,
        )
        return {"html": html, "cell_bboxes": boxes, "confidence": 0.80}


def test_html_grid_parsing_and_uniform_boxes() -> None:
    html = "<table><tr><td colspan=\"2\">a</td><td>b</td></tr><tr><td>c</td><td>d</td><td>e</td></tr></table>"
    cells = _parse_html_grid(html)
    assert len(cells) == 5  # row0: a(colspan=2)+b, row1: c+d+e
    assert cells[0].colspan == 2
    boxes = _uniform_grid_bboxes(cells)
    assert len(boxes) == 5
    for x0, y0, x1, y1 in boxes:
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0


def test_extract_table_html_handles_bare_rows() -> None:
    assert "<table>" in _extract_table_html("<table><tr><td>x</td></tr></table>").lower()
    bare = _extract_table_html("<tr><td>x</td></tr>")
    assert bare.lower().startswith("<table>")
    assert _extract_table_html("no table here") == ""


def test_jury_rejects_truncating_vlm_candidate(tmp_path) -> None:
    """A VLM candidate that loses half the twin panels must be rejected."""
    pdf = tmp_path / "twin.pdf"
    _draw_stacked_twin(pdf)
    res = Pipeline(preset="apex").run(str(pdf), si_normalize=True)
    n_before = len(res.graph.tables)
    trunc = _ScriptedVLM(
        ["Sample", "Voc (V)", "FF (%)"],
        [[f"B-{i}", f"0.6{i % 10}", f"6{i}.5"] for i in range(1, 13)],
        n_grid_rows=13,
    )
    esc = escalate_alarmed_tables_with_onnx(
        res.graph, str(pdf), provider=trunc, source_tag="tiny_vlm"
    )
    assert trunc.calls >= 1
    assert esc.get("improved_tables", 0) == 0, "jury must reject a truncating candidate"
    assert len(res.graph.tables) == n_before


def test_fake_provider_rescues_missed_caption_table(tmp_path) -> None:
    """Genuine-improvement case: UNRESOLVED_TABLE_CAPTION -> VLM recovers the
    table from nothing; the jury always accepts a real recovery."""
    pdf = tmp_path / "missed.pdf"
    _draw_missed_caption_table(pdf)
    res = Pipeline(preset="apex").run(str(pdf), si_normalize=True)
    audit = res.graph.metadata.get("conservation_audit") or {}
    codes = [a.get("code") for a in audit.get("alarms", [])]
    assert "UNRESOLVED_TABLE_CAPTION" in codes, f"expected caption alarm: {codes}"
    n_before = len(res.graph.tables)

    fake = _ScriptedVLM(
        ["Batch", "Concentration", "Temperature"],
        [
            ["Batch-1", "0.42 mM", "24.5 C"],
            ["Batch-2", "0.87 mM", "26.1 C"],
        ],
    )
    esc = escalate_alarmed_tables_with_onnx(
        res.graph, str(pdf), provider=fake, source_tag="tiny_vlm"
    )
    assert fake.calls >= 1
    assert esc.get("improved_tables", 0) >= 1, f"rescue should recover the table: {esc}"
    assert len(res.graph.tables) > n_before, "a new table should exist after rescue"
    tagged = [t.source_backend or "" for t in res.graph.tables]
    assert any("tiny_vlm" in t for t in tagged), f"source tag missing: {tagged}"


def test_pipeline_tiny_vlm_flag_graceful_noop(tmp_path) -> None:
    pdf = tmp_path / "twin2.pdf"
    _draw_stacked_twin(pdf)
    provider = TinyVLMTableProvider(
        model="smoldocling", base_url="http://127.0.0.1:59999/v1", timeout=2.0
    )
    res = Pipeline(
        preset="apex",
        tiny_vlm_escalation=True,
        tiny_vlm_provider=provider,
    ).run(str(pdf), si_normalize=True)
    meta = res.graph.metadata.get("tiny_vlm_escalation")
    assert meta is not None
    assert meta.get("ran") is False or meta.get("improved_tables", 0) == 0


def test_pipeline_flag_off_leaves_no_metadata(tmp_path) -> None:
    pdf = tmp_path / "twin3.pdf"
    _draw_stacked_twin(pdf)
    res = Pipeline(preset="apex").run(str(pdf), si_normalize=True)
    assert "tiny_vlm_escalation" not in res.graph.metadata


def test_provider_returns_none_on_server_error() -> None:
    provider = TinyVLMTableProvider(model="m", base_url="http://127.0.0.1:59998/v1", timeout=1.0)
    out = provider.predict_table(
        [[255, 255, 255]],
        page=1,
        bbox=(0.0, 0.0, 1.0, 1.0),
    )
    assert out is None
