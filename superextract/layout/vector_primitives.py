"""Shared vector-primitive extraction (``get_cdrawings()`` walk).

``light_gate`` and ``apex_table_engine`` historically carried near-copies of
this walk with **drifted constants** (review 13, POV-1). This module makes the
walk shared and the thresholds an explicit, typed dataclass with one instance
per engine — byte-identical behavior per engine, no silent unification (that
is JGPS's job, evidence-gated). The thresholds are the first typed per-page
tunables for Jury-Guided Parameter Search.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..graph.model import BBox


@dataclass(frozen=True)
class PrimitiveThresholds:
    """Constants for the ``get_cdrawings()`` primitive walk.

    ``shaded_bidirectional``: apex accepts rotated shaded bands
    (``(rw>=min ∧ th∈[min_t,max_t]) ∨ (rh>=min ∧ th∈[min_t,max_t])``);
    light_gate accepts horizontal bands only.
    """

    shaded_min_side: float
    shaded_min_thickness: float
    shaded_max_thickness: float
    shaded_bidirectional: bool
    line_max_dev: float
    line_min_len_h: float
    line_min_len_v: float
    rect_max_thickness: float = 3.5
    rect_min_len_h: float = 3.5  # overridden per engine
    rect_min_len_v: float = 3.5  # overridden per engine
    ink_threshold: float = 0.985


LIGHT_THRESHOLDS = PrimitiveThresholds(
    shaded_min_side=20.0,
    shaded_min_thickness=6.0,
    shaded_max_thickness=45.0,
    shaded_bidirectional=False,
    line_max_dev=2.5,
    line_min_len_h=20.0,
    line_min_len_v=16.0,
    rect_max_thickness=3.5,
    rect_min_len_h=20.0,
    rect_min_len_v=16.0,
)

APEX_THRESHOLDS = PrimitiveThresholds(
    shaded_min_side=16.0,
    shaded_min_thickness=6.0,
    shaded_max_thickness=48.0,
    shaded_bidirectional=True,
    line_max_dev=2.2,
    line_min_len_h=14.0,
    line_min_len_v=12.0,
    rect_max_thickness=3.5,
    rect_min_len_h=14.0,
    rect_min_len_v=12.0,
)


def extract_raw_primitives(
    page: Any,
    t: PrimitiveThresholds,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[BBox]]:
    """Extract ``(h_rules, v_rules, shaded_rects)`` from ``page.get_cdrawings()``.

    ``h_rules``: ``(x0, y, x1)``; ``v_rules``: ``(x, y0, y1)``;
    ``shaded_rects``: ``(x0, y0, x1, y1)`` non-white fills.
    """
    h_rules: list[tuple[float, float, float]] = []
    v_rules: list[tuple[float, float, float]] = []
    shaded_rects: list[BBox] = []

    try:
        drawings = page.get_cdrawings() or ()
    except Exception:
        return h_rules, v_rules, shaded_rects

    for dr in drawings:
        fill = dr.get("fill")
        rect = dr.get("rect")
        is_shaded = (
            isinstance(fill, (tuple, list))
            and len(fill) >= 3
            and min(float(c) for c in fill[:3]) < t.ink_threshold
        )
        if is_shaded and rect is not None and len(rect) >= 4:
            rx0, ry0, rx1, ry1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
            rw = rx1 - rx0
            rh = ry1 - ry0
            if t.shaded_bidirectional:
                if (rw >= t.shaded_min_side and t.shaded_min_thickness <= rh <= t.shaded_max_thickness) or (
                    rh >= t.shaded_min_side and t.shaded_min_thickness <= rw <= t.shaded_max_thickness
                ):
                    shaded_rects.append((rx0, ry0, rx1, ry1))
            elif rw >= t.shaded_min_side and t.shaded_min_thickness <= rh <= t.shaded_max_thickness:
                shaded_rects.append((rx0, ry0, rx1, ry1))

        for it in dr.get("items", ()):
            if not it:
                continue
            kind = it[0]
            if kind == "l" and len(it) >= 3:
                p0, p1 = it[1], it[2]
                x0 = float(p0[0] if isinstance(p0, (tuple, list)) else p0.x)
                y0 = float(p0[1] if isinstance(p0, (tuple, list)) else p0.y)
                x1 = float(p1[0] if isinstance(p1, (tuple, list)) else p1.x)
                y1 = float(p1[1] if isinstance(p1, (tuple, list)) else p1.y)
                if abs(y0 - y1) <= t.line_max_dev and abs(x1 - x0) >= t.line_min_len_h:
                    h_rules.append((min(x0, x1), 0.5 * (y0 + y1), max(x0, x1)))
                elif abs(x0 - x1) <= t.line_max_dev and abs(y1 - y0) >= t.line_min_len_v:
                    v_rules.append((0.5 * (x0 + x1), min(y0, y1), max(y0, y1)))
            elif kind == "re" and len(it) >= 2:
                r = it[1]
                rx0 = float(r[0] if isinstance(r, (tuple, list)) else r.x0)
                ry0 = float(r[1] if isinstance(r, (tuple, list)) else r.y0)
                rx1 = float(r[2] if isinstance(r, (tuple, list)) else r.x1)
                ry1 = float(r[3] if isinstance(r, (tuple, list)) else r.y1)
                rw = rx1 - rx0
                rh = ry1 - ry0
                if rh <= t.rect_max_thickness and rw >= t.rect_min_len_h:
                    h_rules.append((rx0, 0.5 * (ry0 + ry1), rx1))
                elif rw <= t.rect_max_thickness and rh >= t.rect_min_len_v:
                    v_rules.append((0.5 * (rx0 + rx1), ry0, ry1))

    return h_rules, v_rules, shaded_rects


__all__ = [
    "APEX_THRESHOLDS",
    "LIGHT_THRESHOLDS",
    "PrimitiveThresholds",
    "extract_raw_primitives",
]
