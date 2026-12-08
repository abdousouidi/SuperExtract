"""Jury-Guided Parameter Search (JGPS) tests.

The invented method: on conservation-alarmed pages, re-run the Apex engine
with perturbed primitive-detection thresholds and accept a page-level
candidate only when the existing Table Jury scores it better by the
alarm-conditioned margin. Zero models, bounded budget, honest no-op when no
candidate wins.

Synthetic recovery could not be honestly constructed (the base engine already
handles ±25% threshold-perturbation geometries — itself a useful finding);
real recovery validation belongs to the v8 arena on genuinely alarmed pages
(the collapsed-column cluster is JGPS's target class).
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from superextract import Pipeline  # noqa: E402
from superextract.layout.jgps import candidate_thresholds  # noqa: E402
from superextract.layout.vector_primitives import APEX_THRESHOLDS  # noqa: E402


def test_candidate_grid_bounded_distinct_deterministic() -> None:
    cands = candidate_thresholds()
    assert 1 <= len(cands) <= 4
    assert any(abs(c.shaded_min_side - APEX_THRESHOLDS.shaded_min_side * 0.75) < 0.01 for c in cands)
    assert any(abs(c.shaded_min_side - APEX_THRESHOLDS.shaded_min_side * 1.25) < 0.01 for c in cands)
    assert any(abs(c.line_min_len_h - APEX_THRESHOLDS.line_min_len_h * 0.75) < 0.01 for c in cands)
    # deterministic
    assert [dataclasses.asdict(c) for c in cands] == [
        dataclasses.asdict(c) for c in candidate_thresholds()
    ]


def _draw_stacked_twin(path: Path) -> None:
    doc = pymupdf.Document()
    page = doc.new_page(width=595, height=842)
    header = ["Sample", "Voc (V)", "FF (%)"]
    a = [[f"A-{i}", f"0.6{i % 10}", f"6{i}.2"] for i in range(1, 13)]
    b = [[f"B-{i}", f"0.6{i % 10}", f"6{i}.5"] for i in range(1, 13)]
    page.insert_text((60, 70), "Table 3: Cell parameters", fontsize=9, fontname="helv")
    ty = 88
    all_rows = [header] + a + [header] + b
    for x in (60, 150, 250, 320):
        page.draw_line((x, ty), (x, ty + 20 * len(all_rows)), width=0.8)
    for i in range(len(all_rows) + 1):
        page.draw_line((60, ty + i * 20), (320, ty + i * 20), width=0.8)
    for i, row in enumerate(all_rows):
        for j, cell in enumerate(row):
            page.insert_text(((60, 150, 250)[j] + 6, ty + (i + 1) * 20 - 6), cell,
                             fontsize=9, fontname="helv")
    doc.save(str(path))


def test_jgps_wiring_metadata_and_justified_acceptance_only(tmp_path) -> None:
    pdf = tmp_path / "twin.pdf"
    _draw_stacked_twin(pdf)
    res = Pipeline(preset="apex", jgps_escalation=True).run(str(pdf), si_normalize=True)
    meta = res.graph.metadata.get("jgps_escalation") or {}
    assert meta, "JGPS metadata missing on an alarmed page"
    for page_meta in meta.values():
        assert isinstance(page_meta, dict) and page_meta.get("ran") is True
        assert "incumbent_score" in page_meta and "best_score" in page_meta
        if page_meta.get("accepted"):
            assert page_meta["best_score"] > page_meta["incumbent_score"], (
                "an accepted candidate must strictly beat the incumbent"
            )
    assert len(res.graph.tables) >= 1


def test_jgps_flag_off_leaves_no_metadata(tmp_path) -> None:
    pdf = tmp_path / "twin2.pdf"
    _draw_stacked_twin(pdf)
    res = Pipeline(preset="apex").run(str(pdf), si_normalize=True)
    assert "jgps_escalation" not in res.graph.metadata


def test_threshold_threading_changes_primitives() -> None:
    """The threading works: perturbed thresholds alter primitive extraction."""
    doc = pymupdf.Document()
    page = doc.new_page(width=595, height=842)
    page.draw_line((60, 100), (76, 100), width=0.8)   # 16pt rule: >= 14 base, >= 10.5 candidate
    page.draw_line((60, 130), (71, 130), width=0.8)   # 11pt rule: < base, >= candidate
    from superextract.layout.apex_table_engine import _extract_apex_primitives

    base_h, _, _, _ = _extract_apex_primitives(page)
    perturbed = dataclasses.replace(APEX_THRESHOLDS, line_min_len_h=10.5)
    cand_h, _, _, _ = _extract_apex_primitives(page, thresholds=perturbed)
    base_lens = [round(h[2] - h[0], 1) for h in base_h]
    cand_lens = [round(h[2] - h[0], 1) for h in cand_h]
    assert 16.0 in base_lens and 11.0 not in base_lens, f"base: {base_lens}"
    assert 11.0 in cand_lens, f"candidate should include the 11pt rule: {cand_lens}"
