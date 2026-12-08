"""Stub-classification regression: populated text columns are data columns.

Root cause (review 11/15, PMC13789603 class): a fully-populated text column
(clinical "median (IQR) unit" cells that defeat the SI-hit gate) was classified
as a vertically-merged stub column — its cells were skipped (half the
measurements vanished) and its content polluted the row entity
("Sex; 200 M (91.3%), 19 F (8.7%)"), inverting property/entity binding.
Fix: sc>=1 stub classification now requires sparsity evidence (empty
continuation cells) or an index-header name.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from superextract import Pipeline  # noqa: E402


def _draw_clinical_table(path: Path) -> None:
    doc = pymupdf.Document()
    page = doc.new_page(width=595, height=842)
    hdr = ["Parameters", "Without history (n=219)", "With history (n=101)"]
    rows = [
        ["Sex", "200 M (91.3%), 19 F (8.7%)", "95 M (96.9%), 3 F (3.1%)"],
        ["Dominant hand", "193 R (88.1%), 26 L (11.9%)", "87 R (88.8%), 11 L (11.2%)"],
        ["Height", "1.50 (1.31 - 1.85) m", "1.52 (1.31 - 1.73) m"],
        ["Weight", "42.7 (27.2 - 81.9) kg", "43.4 (28 - 72.8) kg"],
    ]
    page.insert_text((60, 70), "Table 1: Baseline characteristics", fontsize=9, fontname="helv")
    ty = 95
    for x in (60, 200, 380):
        page.draw_line((x, ty), (x, ty + 20 * (len(rows) + 1)), width=0.8)
    for i in range(len(rows) + 2):
        page.draw_line((60, ty + i * 20), (500, ty + i * 20),
                       width=0.9 if i in (0, 1, len(rows) + 1) else 0.4)
    for i, row in enumerate([hdr] + rows):
        fname = "hebo" if i == 0 else "helv"
        for j, cell in enumerate(row):
            page.insert_text(((60, 200, 380)[j] + 5, ty + (i + 1) * 20 - 6), cell,
                             fontsize=10 if i == 0 else 9, fontname=fname)
    doc.save(str(path))


def test_populated_text_column_is_not_a_stub(tmp_path) -> None:
    pdf = tmp_path / "clinical.pdf"
    _draw_clinical_table(pdf)
    res = Pipeline(preset="apex").run(str(pdf), si_normalize=True)
    ms = [m for m in res.measurements if "history" in (m.property_name or "").lower()]
    assert len(ms) >= 8, f"composite cells must yield their measurements: {len(ms)}"
    # entity = clean row label (no cell-content pollution, no '; ' joins)
    expected_rows = {"Sex", "Dominant hand", "Height", "Weight"}
    assert all(m.entity in expected_rows for m in ms), (
        f"entity pollution returned: {[m.entity for m in ms]}"
    )
    # property = the row's own column group (per-column binding, not one group for all)
    props = {m.property_name for m in ms}
    assert any("Without history" in p for p in props) and any("With history" in p for p in props)
    # per-value binding: 91.3 belongs to "Without history", 96.9 to "With history"
    by_val = {round(m.value, 1): m.property_name for m in ms}
    assert "Without history" in by_val.get(91.3, "")
    assert "With history" in by_val.get(96.9, "")
    assert "Without history" in by_val.get(26.0, "")
    assert "With history" in by_val.get(11.0, "")
