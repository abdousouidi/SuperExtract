"""Median-(IQR) statistics format coverage (Finding 4, review 15).

Clinical/social-science tables express measurements as ``value (lo - hi) unit``
(median with interquartile range). The prose SI extractor previously returned
zero quantities for this format — blinding the stub classifier and dropping
entire clinical table columns. The dedicated pass emits the stated value with
``range_min``/``range_max``; percent/count/uncertainty paren forms stay with
their existing passes.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from superextract.normalize.si import extract_si_quantities  # noqa: E402


def _first(text: str):
    qs = extract_si_quantities(text)
    return qs[0] if qs else None


def test_median_iqr_with_unit() -> None:
    q = _first("11 (10 – 12) years")
    assert q is not None
    assert q.value == 11.0
    assert q.range_min == 10.0
    assert q.range_max == 12.0


def test_median_iqr_si_unit_attaches() -> None:
    q = _first("1.50 (1.31 – 1.85) m")
    assert q is not None and q.value == 1.5
    assert q.range_min == 1.31 and q.range_max == 1.85
    assert q.unit == "m"


def test_median_iqr_hyphen_and_no_unit() -> None:
    q = _first("2 (0 - 10)")
    assert q is not None and q.value == 2.0
    assert q.range_min == 0.0 and q.range_max == 10.0


def test_percent_paren_forms_unchanged() -> None:
    # composite percent cells keep their existing extraction (no range emission)
    qs = extract_si_quantities("200 M (91.3%), 19 F (8.7%)")
    assert [(round(q.value, 1), q.unit) for q in qs] == [(91.3, "%"), (8.7, "%")]
    assert all(q.range_min is None for q in qs)


def test_count_and_bare_range_negative_controls() -> None:
    assert extract_si_quantities("concussion (n=219)") == []
    assert extract_si_quantities("the range (10 – 12)") == []


def test_uncertainty_form_takes_precedence() -> None:
    q = _first("12.5 ± 0.3 µm")
    assert q is not None and q.uncertainty == 0.3 and q.range_min is None
    codata = _first("12.5(3) W/m/K")
    assert codata is not None and codata.uncertainty == 0.3


def test_table_stub_fix_synergy() -> None:
    """The previously-blind cells now yield quantities — the SI-hit gate that
    misclassified clinical columns as stubs sees them."""
    hits = sum(
        1
        for v in [
            "11 (10 – 12) years",
            "1.50 (1.31 – 1.85) m",
            "42.7 (27.2 – 81.9) kg",
            "7 (1 - 10) years",
            "5 (0 – 20)",
            "16.00 (7.00 – 28.50)",
        ]
        if extract_si_quantities(v)
    )
    assert hits >= 5, f"median-(IQR) coverage too low: {hits}/6"
