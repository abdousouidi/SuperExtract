"""Zero-bloat MuPDF C-store hygiene, vector primitive extraction, and geometric page pre-gate."""

from __future__ import annotations

import contextlib
import re
from typing import Any, Iterator, Sequence

from ..graph.model import BBox, union_bboxes

_TABLE_CAP_CUE_RE = re.compile(
    r"^\s*(?:Table|Tab\.?)\s*(?:[SA]?\d+|[IVXLC]+)\b",
    re.IGNORECASE,
)


@contextlib.contextmanager
def mupdf_low_memory_scope(max_store_bytes: int = 32 * 1024 * 1024) -> Iterator[None]:
    """Temporarily cap MuPDF's internal C-level object/image cache."""
    tools = None
    prev_max = None
    try:
        import pymupdf

        tools = getattr(pymupdf, "TOOLS", None)
        prev_max = getattr(tools, "store_maxsize", None) if tools is not None else None
        if tools is not None and prev_max is not None:
            tools.store_maxsize = int(max_store_bytes)
    except Exception:
        tools = None
        prev_max = None
    try:
        yield
    finally:
        if tools is not None and prev_max is not None:
            try:
                tools.store_shrink(100)
                tools.store_maxsize = prev_max
            except Exception:
                pass


def shrink_mupdf_store() -> None:
    """Release cached MuPDF C-level objects after processing each page."""
    try:
        import pymupdf

        tools = getattr(pymupdf, "TOOLS", None)
        if tools is not None:
            tools.store_shrink(100)
    except Exception:
        pass


def extract_lightweight_vector_primitives(
    page: Any,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[BBox]]:
    """Extract ``(h_rules, v_rules, shaded_rects)`` via the shared primitive walk.

    Byte-identical to the historical inline walk; constants live in
    ``vector_primitives.LIGHT_THRESHOLDS`` (see review 13 POV-1, drift dedup).
    """
    from .vector_primitives import LIGHT_THRESHOLDS, extract_raw_primitives

    return extract_raw_primitives(page, LIGHT_THRESHOLDS)


def _merge_overlapping_boxes(boxes: Sequence[BBox], pad: float = 4.0, p_width: float = 612.0, p_height: float = 792.0) -> list[BBox]:
    if not boxes:
        return []
    padded = [
        (
            max(0.0, b[0] - pad),
            max(0.0, b[1] - pad),
            min(p_width, b[2] + pad),
            min(p_height, b[3] + pad),
        )
        for b in boxes
        if b[2] > b[0] and b[3] > b[1]
    ]
    merged: list[BBox] = []
    for box in sorted(padded, key=lambda b: (b[1], b[0])):
        placed = False
        for idx, cur in enumerate(merged):
            if min(box[2], cur[2]) > max(box[0], cur[0]) - 6.0 and min(box[3], cur[3]) > max(box[1], cur[1]) - 6.0:
                merged[idx] = union_bboxes([cur, box]) or cur
                placed = True
                break
        if not placed:
            merged.append(box)
    return merged


def classify_page_table_regions(
    page: Any,
    text_blocks: Sequence[Any],
    h_rules: Sequence[tuple[float, float, float]],
    v_rules: Sequence[tuple[float, float, float]],
    shaded_rects: Sequence[BBox],
    p_width: float,
    p_height: float,
) -> list[BBox]:
    """Return tight candidate table bboxes on ``page``, or ``[]`` on pure-prose pages."""
    candidates: list[BBox] = []

    # Signal A: >= 2 horizontally aligned shaded cell rectangles
    if len(shaded_rects) >= 2:
        bands: list[list[BBox]] = []
        for sr in sorted(shaded_rects, key=lambda b: (b[1], b[0])):
            placed = False
            for bd in bands:
                if abs(bd[0][1] - sr[1]) <= 4.0 and abs(bd[0][3] - sr[3]) <= 4.0:
                    bd.append(sr)
                    placed = True
                    break
            if not placed:
                bands.append([sr])
        shade_groups: list[BBox] = []
        for bd in bands:
            if len(bd) >= 2:
                ub = union_bboxes(bd)
                if ub is not None and (ub[2] - ub[0]) >= 0.22 * p_width:
                    shade_groups.append(ub)
        if shade_groups:
            # Extend each contiguous group of shaded bands downward to capture unshaded body rows
            cur_grp: list[BBox] = [shade_groups[0]]
            for sg in shade_groups[1:]:
                if sg[1] - cur_grp[-1][3] <= 24.0 and min(sg[2], cur_grp[-1][2]) > max(sg[0], cur_grp[-1][0]):
                    cur_grp.append(sg)
                else:
                    ub = union_bboxes(cur_grp)
                    if ub is not None:
                        candidates.append((ub[0], ub[1], ub[2], min(p_height - 12.0, ub[3] + 240.0)))
                    cur_grp = [sg]
            ub = union_bboxes(cur_grp)
            if ub is not None:
                candidates.append((ub[0], ub[1], ub[2], min(p_height - 12.0, ub[3] + 240.0)))

    # Signal B: >= 2 horizontally aligned full-width rules (booktabs / horizontal grids)
    min_full_w = max(70.0, 0.14 * p_width)
    full_h = [hr for hr in h_rules if (hr[2] - hr[0]) >= min_full_w and 0.04 * p_height <= hr[1] <= 0.94 * p_height]
    if len(full_h) >= 2:
        rule_groups: list[list[tuple[float, float, float]]] = []
        for hr in sorted(full_h, key=lambda r: r[1]):
            placed = False
            for grp in rule_groups:
                if abs(grp[0][0] - hr[0]) <= 26.0 and abs(grp[0][2] - hr[2]) <= 26.0:
                    grp.append(hr)
                    placed = True
                    break
            if not placed:
                rule_groups.append([hr])
        for grp in rule_groups:
            if len(grp) >= 2:
                gx0 = min(r[0] for r in grp)
                gx1 = max(r[2] for r in grp)
                gy0 = min(r[1] for r in grp)
                gy1 = max(r[1] for r in grp)
                if gy1 - gy0 >= 16.0:
                    # Extend slightly below in case of open-bottom booktabs
                    ext_y1 = min(p_height - 12.0, gy1 + 220.0) if len(grp) == 2 and (gy1 - gy0) < 90.0 else gy1
                    candidates.append((gx0, gy0, gx1, ext_y1))

    # Signal C: explicit "Table N" / "Tab. N" captions
    for blk in text_blocks:
        txt = str(getattr(blk, "text", "") or "").strip()
        if not txt or not _TABLE_CAP_CUE_RE.match(txt):
            continue
        bx0, by0, bx1, by1 = blk.bbox
        span_x0 = 0.0 if bx0 < 0.45 * p_width else max(0.0, bx0 - 20.0)
        span_x1 = p_width if bx1 > 0.55 * p_width else min(p_width, max(bx1 + 20.0, 0.53 * p_width))
        if p_height - by1 >= 40.0:
            candidates.append((span_x0, max(0.0, by1 - 2.0), span_x1, min(p_height - 12.0, by1 + 360.0)))
        if by0 >= 60.0 and by1 >= 0.68 * p_height:
            candidates.append((span_x0, max(12.0, by0 - 340.0), span_x1, by0 + 2.0))

    # Signal D: >= 2 vertical rules intersecting >= 2 horizontal rules
    if len(v_rules) >= 2 and len(h_rules) >= 2:
        inter_h: list[tuple[float, float, float]] = []
        inter_v: list[tuple[float, float, float]] = []
        for hr in h_rules:
            if any(hr[0] - 4.0 <= vr[0] <= hr[2] + 4.0 and vr[1] - 4.0 <= hr[1] <= vr[2] + 4.0 for vr in v_rules):
                inter_h.append(hr)
        for vr in v_rules:
            if any(hr[0] - 4.0 <= vr[0] <= hr[2] + 4.0 and vr[1] - 4.0 <= hr[1] <= vr[2] + 4.0 for hr in h_rules):
                inter_v.append(vr)
        if len(inter_h) >= 2 and len(inter_v) >= 2:
            candidates.append(
                (
                    min(min(r[0] for r in inter_h), min(v[0] for v in inter_v)),
                    min(min(r[1] for r in inter_h), min(v[1] for v in inter_v)),
                    max(max(r[2] for r in inter_h), max(v[0] for v in inter_v)),
                    max(max(r[1] for r in inter_h), max(v[2] for v in inter_v)),
                )
            )

    return _merge_overlapping_boxes(candidates, pad=4.0, p_width=p_width, p_height=p_height)


__all__ = [
    "classify_page_table_regions",
    "extract_lightweight_vector_primitives",
    "mupdf_low_memory_scope",
    "shrink_mupdf_store",
]
