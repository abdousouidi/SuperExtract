"""AGENTS.md §4 negative control: a no-op extractor must score exactly 0.

An adversarial negative control against metric inflation: empty extraction
against real gold documents must yield zero on every accuracy metric. If a
scorer ever returns a nonzero score for no output, every headline number is
untrustworthy — this test pins that guarantee.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from superextract.eval.metrics import (
    heading_ast_f1,
    si_quantity_f1,
    table_structural_f1,
    tables_macro_teds,
    token_f1,
)

_GOLD_DIRS = [
    Path(__file__).resolve().parent.parent / "benchmarks" / "corpus",
    Path(__file__).resolve().parent.parent / "benchmarks" / "pdflatex_corpus",
]


def _load_gold(require_tables: bool = False):
    """Load one real gold doc (generator-authored, not extractor-derived)."""
    for d in _GOLD_DIRS:
        for gt_path in sorted(d.glob("*.gt.json")):
            try:
                gt = __import__("json").loads(gt_path.read_text())
            except Exception:  # noqa: BLE001
                continue
            if require_tables and not gt.get("tables"):
                continue
            if gt.get("reference_text") or gt.get("si_quantities") or gt.get("tables"):
                return gt
    return None


def test_noop_extraction_scores_zero_on_all_accuracy_metrics() -> None:
    gt = _load_gold()
    if gt is None:
        pytest.skip("no generator-authored gold corpus present")

    empty_md = ""
    empty_tables: list = []

    si = si_quantity_f1(empty_md, list(gt.get("si_quantities", [])))
    assert si["f1"] == 0.0, "empty extraction must score SI F1 = 0"

    tok = token_f1(empty_md, str(gt.get("reference_text", "")))
    assert tok["f1"] == 0.0, "empty extraction must score Token F1 = 0"

    head = heading_ast_f1(empty_md, list(gt.get("headings", [])))
    assert head["f1"] == 0.0, "empty extraction must score Head F1 = 0"

    gt_t = _load_gold(require_tables=True)
    if gt_t is not None:
        tbl = table_structural_f1(empty_tables, list(gt_t.get("tables", [])))
        assert tbl["f1"] == 0.0, "empty extraction must score Table F1 = 0"

        teds = tables_macro_teds(empty_tables, list(gt_t.get("tables", [])))
        assert teds == 0.0, "empty extraction must score TEDS = 0"

    # Documented convention (deliberate, keep pinned): table-free documents
    # score 1.0 by empty-vs-empty agreement — nothing present, nothing lost.
    tbl_free = table_structural_f1(empty_tables, [])
    assert tbl_free["f1"] == 1.0, "empty-vs-empty table agreement convention changed"


def test_noop_si_scores_zero_with_nonempty_pred_nonempty_ref() -> None:
    # Also pin the reverse: garbage-only prediction against real gold must
    # not score above zero on value+unit matching.
    gt = _load_gold()
    if gt is None:
        pytest.skip("no generator-authored gold corpus present")
    garbage = "lorem ipsum dolor sit amet 12345 !!!"
    si = si_quantity_f1(garbage, list(gt.get("si_quantities", [])))
    assert si["precision"] == 0.0
    assert si["recall"] == 0.0
