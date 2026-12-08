"""Pure-PDF physics & combinatorial table engine (zero neural RAM, zero find_tables, zero pdfplumber).

Implements 5 deterministic geometric & combinatorial stages:
0. Collinear segment fusion & segmented-midrule column-split detection (``page.get_cdrawings()``).
1. Exact planar H+V grid face-enumeration (with wall-tested colspan/rowspan & halo recovery)
   + shaded-header / zebra-body tessellation (with unshaded header & stub recovery).
2. Rule-banded booktabs & open-bottom table solver with Word-Level 1D Dynamic Programming
   column-gutter optimization & bipartite spanning-header projection.
3. Per-row horizontal rule band collapse & bimodal 1D Otsu/2-means vertical-leading row consolidation.
4. Zero-copy 2D affine landscape (90°/270° rotated) table extraction.
5. Caption-anchored borderless table radar (fires only on un-tabled ``Table N`` regions).
"""

from __future__ import annotations

import re
import statistics
from typing import TYPE_CHECKING, Any, Sequence

from ..graph.model import BBox, TableCellNode, TableNode, union_bboxes

if TYPE_CHECKING:
    from ..graph.conservation_repair import ObservationCapture
from .tables import (
    _cluster_words_into_rows,
    _is_numeric_phrase,
    _normalize_booktabs_cell_text,
    consolidate_wrapped_table_rows,
    detect_table_header_rows,
    extract_header_and_body_spans,
    infer_multicolumn_headers,
    is_plausible_table,
    table_quality_score,
)
from .vector_grid_solver import (
    _CAPTION_STOP_RE,
    _FOOTNOTE_STOP_RE,
    _PROSE_STOP_WORDS,
    _build_cells_from_grid,
    audit_table_geometric_defects,
)

_TABLE_CAP_RE = re.compile(
    r"^\s*(?:Table|Tab\.?)\s*(?:[SA]?\d+|[IVXLC]+)\b",
    re.IGNORECASE,
)
_BANNER_STOP_RE = re.compile(
    r"^(?:[\u25A0\u25AA■▪]\s*)?(?:ASSOCIATED\s+CONTENT|SUPPORTING\s+INFORMATION|AUTHOR\s+INFORMATION|"
    r"REFERENCES|ACKNOWLEDGMENTS?|FUNDING|CONFLICTS?\s+OF\s+INTEREST)\b",
    re.IGNORECASE,
)
_UNIT_SHORT_RE = re.compile(
    r"^(?:%|°[CF]?|K|s|ms|min|h|d|Hz|kHz|MHz|GHz|nm|µm|μm|mm|cm|m|km|"
    r"mg|g|kg|mL|L|µL|μL|M|mM|µM|μM|mol|mmol|Pa|kPa|MPa|GPa|bar|atm|"
    r"V|mV|kV|A|mA|µA|μA|W|mW|kW|J|kJ|eV|Ω|kΩ|MΩ|S|F|mF|µF|μF|nF|pF|C|Da|kDa|ppm|ppb|equiv)\b"
)


# ---------------------------------------------------------------------------
# Stage 0: Collinear Segment Fusion & Primitive Topology
# ---------------------------------------------------------------------------

def _extract_apex_primitives(
    page: Any,
    thresholds: "PrimitiveThresholds | None" = None,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
    list[BBox],
    dict[int, list[tuple[float, float]]],
]:
    """Extract fused ``(h_rules, v_rules, shaded_rects, seg_splits)`` via the
    shared primitive walk (``vector_primitives.APEX_THRESHOLDS`` unless
    overridden — JGPS perturbs them on conservation-alarmed pages) plus this
    engine's collinear fusion.
    """
    from .vector_primitives import APEX_THRESHOLDS, PrimitiveThresholds, extract_raw_primitives

    raw_h, raw_v, shaded_rects = extract_raw_primitives(page, thresholds or APEX_THRESHOLDS)
    h_rules, seg_splits = _fuse_collinear_h_rules(raw_h)
    v_rules = _fuse_collinear_v_rules(raw_v)
    return h_rules, v_rules, shaded_rects, seg_splits


def _fuse_collinear_h_rules(
    raw_h: Sequence[tuple[float, float, float]],
) -> tuple[list[tuple[float, float, float]], dict[int, list[tuple[float, float]]]]:
    """Fuse touching/collinear horizontal segments while preserving tiled sub-segment splits."""
    if not raw_h:
        return [], {}
    # Deduplicate near-identical overlapping strokes first (e.g. thick double strokes)
    y_clusters: list[list[tuple[float, float, float]]] = []
    for seg in sorted(raw_h, key=lambda s: (s[1], s[0])):
        if not y_clusters or abs(seg[1] - y_clusters[-1][0][1]) > 1.5:
            y_clusters.append([seg])
        else:
            y_clusters[-1].append(seg)

    fused: list[tuple[float, float, float]] = []
    seg_splits: dict[int, list[tuple[float, float]]] = {}
    for cl in y_clusters:
        cl_s = sorted(cl, key=lambda s: (s[0], s[2]))
        # Deduplicate exact/near-duplicate segments at the same x-range
        uniq: list[tuple[float, float, float]] = []
        for s in cl_s:
            if uniq and abs(s[0] - uniq[-1][0]) <= 2.0 and abs(s[2] - uniq[-1][2]) <= 2.0:
                continue
            uniq.append(s)
        avg_y = sum(s[1] for s in uniq) / len(uniq)
        runs: list[list[tuple[float, float, float]]] = [[uniq[0]]]
        for s in uniq[1:]:
            prev_x1 = max(x[2] for x in runs[-1])
            if s[0] <= prev_x1 + 3.0:
                runs[-1].append(s)
            else:
                runs.append([s])
        for run in runs:
            rx0 = min(s[0] for s in run)
            rx1 = max(s[2] for s in run)
            idx = len(fused)
            fused.append((rx0, avg_y, rx1))
            # Check if run is a tiled sequence of >= 3 distinct sub-segments (e.g. RSC segmented midrule)
            if len(run) >= 3:
                non_nested: list[tuple[float, float]] = []
                for sx0, _, sx1 in sorted(run, key=lambda z: z[0]):
                    if non_nested and sx0 < non_nested[-1][1] - 6.0 and sx1 <= non_nested[-1][1] + 2.0:
                        continue
                    if non_nested and sx0 < non_nested[-1][1] - 6.0:
                        # Overlapping slightly at join: clip to midpoint
                        mid = 0.5 * (sx0 + non_nested[-1][1])
                        non_nested[-1] = (non_nested[-1][0], mid)
                        non_nested.append((mid, sx1))
                    else:
                        non_nested.append((sx0, sx1))
                if len(non_nested) >= 3 and sum(b - a for a, b in non_nested) >= 0.80 * max(1.0, rx1 - rx0):
                    seg_splits[idx] = non_nested
    return fused, seg_splits


def _fuse_collinear_v_rules(
    raw_v: Sequence[tuple[float, float, float]],
) -> list[tuple[float, float, float]]:
    if not raw_v:
        return []
    x_clusters: list[list[tuple[float, float, float]]] = []
    for seg in sorted(raw_v, key=lambda s: (s[0], s[1])):
        if not x_clusters or abs(seg[0] - x_clusters[-1][0][0]) > 1.5:
            x_clusters.append([seg])
        else:
            x_clusters[-1].append(seg)
    fused: list[tuple[float, float, float]] = []
    for cl in x_clusters:
        cl_s = sorted(cl, key=lambda s: (s[1], s[2]))
        avg_x = sum(s[0] for s in cl_s) / len(cl_s)
        cur_y0, cur_y1 = cl_s[0][1], cl_s[0][2]
        for _, y0, y1 in cl_s[1:]:
            if y0 <= cur_y1 + 3.0:
                cur_y1 = max(cur_y1, y1)
            else:
                fused.append((avg_x, cur_y0, cur_y1))
                cur_y0, cur_y1 = y0, y1
        fused.append((avg_x, cur_y0, cur_y1))
    return fused


# ---------------------------------------------------------------------------
# Stage 2 & 3 Shared Phrase / Column DP / Row Consolidation Primitives
# ---------------------------------------------------------------------------

def _atomic_phrases_from_row(
    rw: Sequence[Any],
    *,
    tight_numeric: bool = True,
) -> list[tuple[float, float, str]]:
    """Group words on one visual row into atomic cell phrases without bridging numeric columns."""
    rw_s = sorted(rw, key=lambda w: float(w[0]))
    if not rw_s:
        return []
    med_h = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in rw_s)
    normal_gap = max(2.2, (0.30 if tight_numeric else 0.42) * med_h)
    max_paren_gap = max(12.0, 2.2 * med_h)

    phrases: list[list[Any]] = [[float(rw_s[0][0]), float(rw_s[0][2]), [str(rw_s[0][4])]]]
    for w in rw_s[1:]:
        wx0, wx1, wtxt = float(w[0]), float(w[2]), str(w[4])
        gap = wx0 - phrases[-1][1]
        cur_txt = " ".join(phrases[-1][2])
        open_p = cur_txt.count("(") - cur_txt.count(")")
        open_b = cur_txt.count("[") - cur_txt.count("]")
        is_pm_join = (
            cur_txt.endswith(("±", "×", "/"))
            or wtxt.startswith(("±", "×", ")"))
            or (
                (cur_txt == "−" or cur_txt.endswith(" −"))
                and bool(re.match(r"^\d", wtxt))
            )
        )
        is_val_unit = (
            gap <= max(3.5, 0.50 * med_h)
            and bool(re.search(r"\d$", cur_txt))
            and bool(_UNIT_SHORT_RE.match(wtxt))
        )
        should_join = (
            gap <= normal_gap
            or ((open_p > 0 or open_b > 0) and gap <= max_paren_gap)
            or (is_pm_join and gap <= max_paren_gap)
            or is_val_unit
        )
        if should_join:
            phrases[-1][1] = max(phrases[-1][1], wx1)
            phrases[-1][2].append(wtxt)
        else:
            phrases.append([wx0, wx1, [wtxt]])

    return [(p[0], p[1], _normalize_booktabs_cell_text(" ".join(p[2]))) for p in phrases]


def _solve_columns_1d_dp(
    phrase_rows: Sequence[Sequence[tuple[float, float, str]]],
    *,
    x_min: float,
    x_max: float,
    med_h: float,
    cmidrules: Sequence[tuple[float, float, float]] = (),
    header_phrases: Sequence[Sequence[tuple[float, float, str]]] = (),
) -> list[list[float]]:
    """Solve column intervals via floating-point ink-occupancy sweep-line + 1D Dynamic Programming."""
    n_rows = len(phrase_rows)
    if n_rows == 0:
        return [[x_min, x_max]]

    # Sweep-line ink occupancy across phrase intervals
    events: list[tuple[float, int]] = []
    for pr in phrase_rows:
        for px0, px1, _ in pr:
            if px1 > px0:
                events.append((px0, 1))
                events.append((px1, -1))
    if not events:
        return [[x_min, x_max]]
    events.sort(key=lambda e: (e[0], -e[1]))

    min_zero_w = max(2.0, 0.24 * med_h)
    min_low_w = max(3.6, 0.42 * med_h)
    cmid_edges = {round(r[0], 1) for r in cmidrules} | {round(r[2], 1) for r in cmidrules}
    hdr_gaps: list[tuple[float, float]] = []
    for hr in header_phrases:
        for k in range(len(hr) - 1):
            if hr[k + 1][0] > hr[k][1]:
                hdr_gaps.append((hr[k][1], hr[k + 1][0]))

    # Collect candidate cut points (gutter midpoints)
    cand_cuts: list[tuple[float, float]] = []  # (x_cut, score)
    active = 0
    prev_x = events[0][0]
    idx = 0
    while idx < len(events):
        cur_x = events[idx][0]
        if cur_x > prev_x:
            gw = cur_x - prev_x
            occ_ratio = active / max(1, n_rows)
            if (active == 0 and gw >= min_zero_w) or (occ_ratio <= 0.14 and gw >= min_low_w):
                mid = 0.5 * (prev_x + cur_x)
                purity = 1.0 - occ_ratio
                w_bonus = min(1.6, gw / max(1.0, med_h))
                h_match = 0.8 if any(a - 2.0 <= mid <= b + 2.0 for a, b in hdr_gaps) else 0.0
                c_match = 1.0 if any(abs(mid - ce) <= 4.0 for ce in cmid_edges) else 0.0
                cand_cuts.append((mid, 2.0 * purity + w_bonus + h_match + c_match))
        while idx < len(events) and events[idx][0] == cur_x:
            active += events[idx][1]
            idx += 1
        prev_x = cur_x

    if not cand_cuts:
        return [[x_min, x_max]]

    # Deduplicate cuts closer than 8pt (keep highest score)
    merged_cuts: list[tuple[float, float]] = [cand_cuts[0]]
    for cx, sc in cand_cuts[1:]:
        if cx - merged_cuts[-1][0] < 8.0:
            if sc > merged_cuts[-1][1]:
                merged_cuts[-1] = (cx, sc)
        else:
            merged_cuts.append((cx, sc))

    # 1D DP over boundary sequence [x_min, cut_0, ..., cut_{M-1}, x_max]
    nodes = [x_min] + [c[0] for c in merged_cuts] + [x_max]
    scores = [0.0] + [c[1] for c in merged_cuts] + [0.0]
    m = len(nodes)
    dp = [-1e9] * m
    parent = [-1] * m
    dp[0] = 0.0

    for j in range(1, m):
        for i in range(j):
            if nodes[j] - nodes[i] < 10.0:
                continue
            # Require at least one phrase center in [nodes[i], nodes[j]]
            has_content = any(
                nodes[i] - 2.0 <= 0.5 * (px0 + px1) <= nodes[j] + 2.0
                for pr in phrase_rows
                for px0, px1, _ in pr
            )
            if not has_content:
                continue
            cand = dp[i] + scores[j]
            if cand > dp[j]:
                dp[j] = cand
                parent[j] = i

    if dp[m - 1] <= -1e8:
        # Fallback: accept all merged cuts
        bounds = nodes
    else:
        bounds_idx: list[int] = []
        cur = m - 1
        while cur >= 0:
            bounds_idx.append(cur)
            cur = parent[cur]
        bounds_idx.reverse()
        bounds = [nodes[k] for k in bounds_idx]

    if len(bounds) < 2:
        return [[x_min, x_max]]
    return [[bounds[k], bounds[k + 1]] for k in range(len(bounds) - 1)]


def _join_cell_lines(lines: Sequence[str]) -> str:
    """Join multi-line cell fragments cleanly with hyphenation repair."""
    out = ""
    for ln in lines:
        s = str(ln or "").strip()
        if not s:
            continue
        if not out:
            out = s
        elif out.endswith("-") and len(out) >= 2 and out[-2].isalpha() and s[0].islower():
            out = out[:-1] + s
        else:
            out = f"{out} {s}"
    return _normalize_booktabs_cell_text(out)


def _consolidate_logical_rows(
    body_word_rows: Sequence[Sequence[Any]],
    col_intervals: Sequence[Sequence[float]],
    internal_h_rules: Sequence[tuple[float, float, float]],
    med_h: float,
) -> tuple[list[list[str]], list[list[BBox]]]:
    """Consolidate body lines into logical rows via rule bands (3A) or bimodal Otsu leading (3B)."""
    n_cols = len(col_intervals)
    if not body_word_rows:
        return [], []

    # Helper to snap one word row into col_intervals
    def _snap_row(rw: Sequence[Any]) -> tuple[list[str], list[BBox], float, float]:
        ry0 = min(float(w[1]) for w in rw)
        ry1 = max(float(w[3]) for w in rw)
        cells = [""] * n_cols
        boxes: list[BBox] = [(col_intervals[c][0], ry0, col_intervals[c][1], ry1) for c in range(n_cols)]
        bounds: list[tuple[float, float] | None] = [None] * n_cols
        for px0, px1, ptxt in _atomic_phrases_from_row(rw, tight_numeric=True):
            pcx = 0.5 * (px0 + px1)
            cidx = min(
                range(n_cols),
                key=lambda k: (
                    0.0
                    if col_intervals[k][0] <= pcx <= col_intervals[k][1]
                    else min(abs(pcx - col_intervals[k][0]), abs(pcx - col_intervals[k][1]))
                ),
            )
            cells[cidx] = f"{cells[cidx]} {ptxt}".strip() if cells[cidx] else ptxt
            pb = bounds[cidx]
            bounds[cidx] = (px0, px1) if pb is None else (min(pb[0], px0), max(pb[1], px1))
        for k, wb in enumerate(bounds):
            if wb is not None:
                boxes[k] = (wb[0], ry0, wb[1], ry1)
        return cells, boxes, ry0, ry1

    snapped = [_snap_row(rw) for rw in body_word_rows if rw]
    if not snapped:
        return [], []

    # 3A. Per-row horizontal rule band collapse (e.g. PMC13805293 p15: 65 lines across 5 bands -> 5 rows)
    rule_ys = sorted({round(hr[1], 1) for hr in internal_h_rules})
    if len(rule_ys) >= 2 and len(snapped) >= len(rule_ys):
        # Assign each snapped line to a rule band [y_k, y_{k+1}]
        y_edges = [-1e9] + rule_ys + [1e9]
        bands: list[list[tuple[list[str], list[BBox], float, float]]] = [[] for _ in range(len(y_edges) - 1)]
        for item in snapped:
            yc = 0.5 * (item[2] + item[3])
            for b_i in range(len(y_edges) - 1):
                if y_edges[b_i] <= yc <= y_edges[b_i + 1]:
                    bands[b_i].append(item)
                    break
        non_empty_bands = [bd for bd in bands if bd]
        # Verify bands actually partition multi-line rows (not one giant band of independent data rows)
        if len(non_empty_bands) >= 2:
            multi_line_bands = sum(1 for bd in non_empty_bands if len(bd) >= 2)
            # Reject band collapse if any band contains multiple independent numeric/entity data rows
            looks_like_data_blocks = any(
                (
                    len(bd) >= 4
                    and sum(1 for c, _, _, _ in bd if c[0]) >= 3
                    and all(len(c[0].split()) <= 2 for c, _, _, _ in bd if c[0])
                    and sum(1 for c, _, _, _ in bd if sum(1 for v in c if v) >= max(2, n_cols // 2)) >= 3
                )
                or (
                    len(bd) >= 2
                    and sum(
                        1
                        for c, _, _, _ in bd
                        if sum(1 for v in c[1:] if _is_numeric_phrase(v)) >= max(2, (n_cols - 1) // 2)
                    )
                    >= 2
                )
                for bd in non_empty_bands
            )
            if multi_line_bands >= 1 and not looks_like_data_blocks:
                out_rows: list[list[str]] = []
                out_boxes: list[list[BBox]] = []
                for bd in non_empty_bands:
                    merged_r = [""] * n_cols
                    merged_b: list[BBox] = []
                    for c_i in range(n_cols):
                        col_lines = [it[0][c_i] for it in bd if it[0][c_i]]
                        merged_r[c_i] = _join_cell_lines(col_lines)
                        c_boxes = [it[1][c_i] for it in bd if it[0][c_i]]
                        merged_b.append(
                            union_bboxes(c_boxes)
                            or (col_intervals[c_i][0], bd[0][2], col_intervals[c_i][1], bd[-1][3])
                        )
                    if any(merged_r):
                        out_rows.append(merged_r)
                        out_boxes.append(merged_b)
                if out_rows:
                    return out_rows, out_boxes

    # 3B. Bimodal 1D Otsu / 2-means vertical-leading consolidation (with 5-signal boundary energy guards)
    rows_raw = [it[0] for it in snapped]
    boxes_raw = [it[1] for it in snapped]
    gaps = [snapped[k + 1][2] - snapped[k][3] for k in range(len(snapped) - 1)]
    if len(gaps) >= 4:
        sorted_g = sorted(gaps)
        best_thr: float | None = None
        best_var = float("inf")
        for s_i in range(1, len(sorted_g)):
            if sorted_g[s_i] - sorted_g[s_i - 1] < 0.8:
                continue
            lo = sorted_g[:s_i]
            hi = sorted_g[s_i:]
            if len(lo) < 2 or len(hi) < 2:
                continue
            m_lo = sum(lo) / len(lo)
            m_hi = sum(hi) / len(hi)
            if m_hi >= max(m_lo + 2.2, 1.75 * max(0.5, m_lo)):
                var = sum((x - m_lo) ** 2 for x in lo) + sum((x - m_hi) ** 2 for x in hi)
                if var < best_var:
                    best_var = var
                    best_thr = 0.5 * (sorted_g[s_i - 1] + sorted_g[s_i])
        if best_thr is not None:
            merged_rows: list[list[str]] = [list(rows_raw[0])]
            merged_boxes: list[list[BBox]] = [list(boxes_raw[0])]
            for k in range(1, len(rows_raw)):
                g = gaps[k - 1]
                has_rule = any(snapped[k - 1][3] < ry < snapped[k][2] for ry in rule_ys)
                # Hard Separator 1: Never merge two independent numeric data rows
                prev_dense_num = (
                    bool(merged_rows[-1][0])
                    and sum(1 for c in merged_rows[-1][1:] if _is_numeric_phrase(c)) >= 1
                )
                cur_new_stub = (
                    bool(rows_raw[k][0])
                    and sum(1 for c in rows_raw[k][1:] if _is_numeric_phrase(c)) >= 1
                )
                # Hard Separator 2: Never collide standalone numeric values in the same data column
                has_num_collision = any(
                    _is_numeric_phrase(merged_rows[-1][c_i]) and _is_numeric_phrase(rows_raw[k][c_i])
                    for c_i in range(1, n_cols)
                )
                # Hard Separator 3: Never merge a section subheader (e.g. "Type of follow-up, n (%)") upward
                cur_c0 = str(rows_raw[k][0] or "").strip()
                cur_right_empty = all(not str(c or "").strip() for c in rows_raw[k][1:])
                prev_right_filled = any(str(c or "").strip() for c in merged_rows[-1][1:])
                is_section_subhdr = (
                    bool(cur_c0)
                    and cur_right_empty
                    and prev_right_filled
                    and (
                        bool(re.search(r"(?:,\s*n\s*\(%\)\s*$|:\s*$|\(%\)\s*$|n\s*=\s*\d+)", cur_c0, re.IGNORECASE))
                        or (
                            cur_c0[0].isupper()
                            and prev_dense_num
                            and not str(merged_rows[-1][0] or "").rstrip().endswith(("-", ",", "(", "/"))
                        )
                    )
                )
                # Hard Separator 4: Two non-empty stubs where new stub starts uppercase and previous row is complete
                both_full_rows = (
                    bool(merged_rows[-1][0])
                    and bool(cur_c0)
                    and prev_right_filled
                    and any(str(c or "").strip() for c in rows_raw[k][1:])
                    and cur_c0[0].isupper()
                    and not str(merged_rows[-1][0] or "").rstrip().endswith("-")
                )
                if (
                    not has_rule
                    and g <= best_thr
                    and not (prev_dense_num and cur_new_stub)
                    and not has_num_collision
                    and not is_section_subhdr
                    and not both_full_rows
                ):
                    for c_i in range(n_cols):
                        if rows_raw[k][c_i]:
                            merged_rows[-1][c_i] = _join_cell_lines([merged_rows[-1][c_i], rows_raw[k][c_i]])
                            pb, cb = merged_boxes[-1][c_i], boxes_raw[k][c_i]
                            merged_boxes[-1][c_i] = (
                                min(pb[0], cb[0]),
                                min(pb[1], cb[1]),
                                max(pb[2], cb[2]),
                                max(pb[3], cb[3]),
                            )
                else:
                    merged_rows.append(list(rows_raw[k]))
                    merged_boxes.append(list(boxes_raw[k]))
            return merged_rows, merged_boxes

    # Fallback: safe continuation-row consolidation (now supports 2-column wrapped prose tables too!)
    if n_cols >= 2 and len(rows_raw) >= 2:
        return consolidate_wrapped_table_rows(
            rows_raw, boxes_raw, header_rows=0, med_h=med_h, rule_ys=rule_ys
        )
    return rows_raw, boxes_raw


# ---------------------------------------------------------------------------
# Stage 1: Planar H+V Grid & Shaded Tessellation
# ---------------------------------------------------------------------------

def _solve_planar_grid_tables(
    page_num: int,
    words: Sequence[tuple[Any, ...]],
    h_rules: Sequence[tuple[float, float, float]],
    v_rules: Sequence[tuple[float, float, float]],
    p_width: float,
    p_height: float,
    idx_offset: int = 0,
) -> list[TableNode]:
    """Enumerate exact planar cell faces from intersecting H+V rules with wall-tested spans."""
    long_h = [hr for hr in h_rules if (hr[2] - hr[0]) >= 35.0 and 0.03 * p_height <= hr[1] <= 0.95 * p_height]
    long_v = [vr for vr in v_rules if (vr[2] - vr[1]) >= 14.0]
    if len(long_h) < 2 or len(long_v) < 2 or not words:
        return []

    # Connected components of intersecting H and V rules
    n_h, n_v = len(long_h), len(long_v)
    adj_hv: dict[int, list[int]] = {i: [] for i in range(n_h)}
    adj_vh: dict[int, list[int]] = {j: [] for j in range(n_v)}
    for i, hr in enumerate(long_h):
        for j, vr in enumerate(long_v):
            if hr[0] - 4.5 <= vr[0] <= hr[2] + 4.5 and vr[1] - 4.5 <= hr[1] <= vr[2] + 4.5:
                adj_hv[i].append(j)
                adj_vh[j].append(i)

    seen_h: set[int] = set()
    seen_v: set[int] = set()
    out: list[TableNode] = []
    for start_h in range(n_h):
        if start_h in seen_h or not adj_hv[start_h]:
            continue
        comp_h: list[int] = []
        comp_v: list[int] = []
        q_h = [start_h]
        seen_h.add(start_h)
        while q_h:
            hi = q_h.pop()
            comp_h.append(hi)
            for vj in adj_hv[hi]:
                if vj not in seen_v:
                    seen_v.add(vj)
                    comp_v.append(vj)
                    for nhi in adj_vh[vj]:
                        if nhi not in seen_h:
                            seen_h.add(nhi)
                            q_h.append(nhi)

        if len(comp_h) < 2 or len(comp_v) < 2:
            continue
        ch_rules = [long_h[i] for i in comp_h]
        cv_rules = [long_v[j] for j in comp_v]

        ys_raw = sorted(hr[1] for hr in ch_rules)
        xs_raw = sorted(vr[0] for vr in cv_rules)
        ys: list[float] = []
        for y in ys_raw:
            if not ys or y - ys[-1] > 3.5:
                ys.append(y)
        xs: list[float] = []
        for x in xs_raw:
            if not xs or x - xs[-1] > 3.5:
                xs.append(x)

        # Include outer rule bounds if horizontal rules extend cleanly past outer vertical rules (halo columns)
        min_hx0 = min(hr[0] for hr in ch_rules)
        max_hx1 = max(hr[2] for hr in ch_rules)
        if xs[0] - min_hx0 >= 22.0:
            xs.insert(0, min_hx0)
        if max_hx1 - xs[-1] >= 22.0:
            xs.append(max_hx1)

        if len(ys) == 2 and len(xs) == 2 and (xs[-1] - xs[0]) >= 140.0 and (ys[-1] - ys[0]) >= 45.0:
            outer_tbl = _solve_booktabs_from_word_region(
                page_num,
                words,
                xs[0],
                ys[0],
                xs[-1],
                ys[-1],
                y_midrule=None,
                internal_h_rules=(),
                cmidrules=(),
                seg_cols=None,
                p_height=p_height,
                source_backend="apex_outer_box",
                node_id=f"p{page_num}_tbl_aouter_{idx_offset + len(out)}",
            )
            if outer_tbl is not None:
                r0_txt = " ".join(str(c or "").strip() for c in (outer_tbl.rows[0] if outer_tbl.rows else []))
                is_fig_box = bool(
                    re.match(r"^(?:FIGURE|FIG\.?|SCHEME|CHART|PLATE)\s*\d+", r0_txt, re.IGNORECASE)
                )
                too_short = (
                    outer_tbl.bbox is not None and (outer_tbl.bbox[3] - outer_tbl.bbox[1]) < 42.0
                )
                if len(outer_tbl.rows) >= 3 and not too_short and not is_fig_box:
                    out.append(outer_tbl)
            continue

        if len(ys) < 2 or len(xs) < 3:
            continue
        if (xs[-1] - xs[0]) < 50.0 or (ys[-1] - ys[0]) < 20.0:
            continue

        n_r = len(ys) - 1
        n_c = len(xs) - 1
        grid = [[""] * n_c for _ in range(n_r)]
        cboxes: list[list[BBox]] = [
            [(xs[c], ys[r], xs[c + 1], ys[r + 1]) for c in range(n_c)]
            for r in range(n_r)
        ]

        # Compute merged planar column faces per row from cv_rules BEFORE word snapping
        def _has_v_wall(r_idx_w: int, c_idx_w: int) -> bool:
            wall_x = xs[c_idx_w]
            rh = max(1e-6, ys[r_idx_w + 1] - ys[r_idx_w])
            return any(
                abs(vr[0] - wall_x) <= 3.5
                and min(vr[2], ys[r_idx_w + 1]) - max(vr[1], ys[r_idx_w]) >= 0.45 * rh
                for vr in cv_rules
            )

        col_to_face_start: list[list[int]] = [list(range(n_c)) for _ in range(n_r)]
        pre_explicit_spans: dict[tuple[int, int], tuple[int, int]] = {}
        for r_i in range(n_r):
            if not any(_has_v_wall(r_i, k) for k in range(1, n_c)):
                continue
            c_i = 0
            while c_i < n_c:
                c_end = c_i + 1
                while c_end < n_c and not _has_v_wall(r_i, c_end):
                    c_end += 1
                for k in range(c_i, c_end):
                    col_to_face_start[r_i][k] = c_i
                if c_end - c_i >= 2:
                    pre_explicit_spans[(r_i, c_i)] = (1, c_end - c_i)
                    cboxes[r_i][c_i] = (xs[c_i], ys[r_i], xs[c_end], ys[r_i + 1])
                c_i = c_end

        # Snap words into merged planar faces
        cell_words: dict[tuple[int, int], list[Any]] = {}
        for w in words:
            if len(w) < 5:
                continue
            cx = 0.5 * (float(w[0]) + float(w[2]))
            cy = 0.5 * (float(w[1]) + float(w[3]))
            if not (xs[0] - 3.0 <= cx <= xs[-1] + 3.0 and ys[0] - 3.0 <= cy <= ys[-1] + 3.0):
                continue
            r_idx = min(n_r - 1, max(0, next((k for k in range(n_r) if cy <= ys[k + 1] + 1.5), n_r - 1)))
            raw_c = min(n_c - 1, max(0, next((k for k in range(n_c) if cx <= xs[k + 1] + 1.5), n_c - 1)))
            c_idx = col_to_face_start[r_idx][raw_c]
            cell_words.setdefault((r_idx, c_idx), []).append(w)

        for (r_i, c_i), ws in cell_words.items():
            med_wh = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in ws)
            w_rows = _cluster_words_into_rows(ws, max(3.2, 0.50 * med_wh))
            lines = [" ".join(str(w[4]) for w in sorted(rw, key=lambda z: float(z[0]))) for rw in w_rows]
            grid[r_i][c_i] = _join_cell_lines(lines)

        # If body band has >= 3 unruled rows inside a single tall planar band (outer-box table), subdivide via Stage 3
        if n_r <= 3 and (ys[-1] - ys[-2]) >= 32.0:
            last_band_ws = [w for c_i in range(n_c) for w in cell_words.get((n_r - 1, c_i), [])]
            if last_band_ws:
                med_bh = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in last_band_ws)
                sub_wrows = _cluster_words_into_rows(last_band_ws, max(3.2, 0.52 * med_bh))
                if len(sub_wrows) >= 3 and (ys[-1] - ys[-2]) >= 3.5 * med_bh:
                    col_ivs = [[xs[c], xs[c + 1]] for c in range(n_c)]
                    sub_rows, sub_boxes = _consolidate_logical_rows(sub_wrows, col_ivs, [], med_bh)
                    if len(sub_rows) >= 2:
                        grid = grid[:-1] + sub_rows
                        cboxes = cboxes[:-1] + sub_boxes
                        n_r = len(grid)

        # Wall-tested colspan/rowspan
        explicit_spans: dict[tuple[int, int], tuple[int, int]] = {
            (r_i, c_i): sp
            for (r_i, c_i), sp in pre_explicit_spans.items()
            if r_i < n_r and c_i < n_c and str(grid[r_i][c_i] or "").strip()
        }
        if len(ys) - 1 == n_r:
            for r_i in range(min(2, n_r)):
                c_i = 0
                while c_i < n_c:
                    if (r_i, c_i) in explicit_spans:
                        c_i += explicit_spans[(r_i, c_i)][1]
                        continue
                    if not grid[r_i][c_i]:
                        c_i += 1
                        continue
                    c_end = c_i + 1
                    while c_end < n_c and not grid[r_i][c_end]:
                        wall_x = xs[c_end]
                        has_v_wall = any(
                            abs(vr[0] - wall_x) <= 3.5
                            and min(vr[2], ys[r_i + 1]) - max(vr[1], ys[r_i]) >= 0.50 * (ys[r_i + 1] - ys[r_i])
                            for vr in cv_rules
                        )
                        if has_v_wall:
                            break
                        c_end += 1
                    if c_end - c_i >= 2:
                        explicit_spans[(r_i, c_i)] = (1, c_end - c_i)
                    c_i = c_end

        # Strip leading/trailing 100%-empty rows BEFORE header inference
        lead_drop = 0
        while lead_drop < len(grid) and not any(str(c or "").strip() for c in grid[lead_drop]):
            lead_drop += 1
        trail_drop = len(grid)
        while trail_drop > lead_drop and not any(str(c or "").strip() for c in grid[trail_drop - 1]):
            trail_drop -= 1
        if lead_drop > 0 or trail_drop < len(grid):
            grid = grid[lead_drop:trail_drop]
            cboxes = cboxes[lead_drop:trail_drop]
            explicit_spans = {
                (r_k - lead_drop, c_k): sp
                for (r_k, c_k), sp in explicit_spans.items()
                if lead_drop <= r_k < trail_drop
            }
        if len(grid) < 2:
            continue

        hdr_rows, col_headers, clean_rows = infer_multicolumn_headers(
            grid,
            header_row_count=detect_table_header_rows(grid),
            span_map=explicit_spans,
        )
        tbbox: BBox = (xs[0], ys[0], xs[-1], ys[-1])
        if not is_plausible_table(
            clean_rows, source_backend="apex_planar", page_num=page_num, bbox=tbbox, page_height=p_height
        ):
            continue
        cell_spans = extract_header_and_body_spans(clean_rows, header_row_count=hdr_rows, explicit_spans=explicit_spans)
        conf = max(0.05, table_quality_score(clean_rows))
        cells = _build_cells_from_grid(clean_rows, cboxes, cell_spans, hdr_rows, conf, page_num)
        tnode = TableNode(
            node_id=f"p{page_num}_tbl_aplanar_{idx_offset + len(out)}",
            page=page_num,
            rows=clean_rows,
            bbox=tbbox,
            cells=cells,
            source_backend="apex_planar",
            confidence=conf,
            header_rows=hdr_rows,
            col_headers=col_headers,
        )
        if not audit_table_geometric_defects(tnode, words)["reject"]:
            out.append(tnode)
    return out


def _solve_shaded_tables_apex(
    page_num: int,
    words: Sequence[tuple[Any, ...]],
    h_rules: Sequence[tuple[float, float, float]],
    shaded_rects: Sequence[BBox],
    p_width: float,
    p_height: float,
    idx_offset: int = 0,
) -> list[TableNode]:
    """Shaded-header & zebra-body tessellation with unshaded header/stub recovery and rule-bounded body."""
    shaded_rects = [
        sr for sr in shaded_rects if (sr[2] - sr[0]) >= 16.0 and 6.0 <= (sr[3] - sr[1]) <= 48.0
    ]
    if len(shaded_rects) < 2 or not words:
        return []

    bands: list[list[BBox]] = []
    for sr in sorted(shaded_rects, key=lambda b: (0.5 * (b[1] + b[3]), b[0])):
        placed = False
        for bd in bands:
            if abs(bd[0][1] - sr[1]) <= 3.5 and abs(bd[0][3] - sr[3]) <= 3.5:
                bd.append(sr)
                placed = True
                break
        if not placed:
            bands.append([sr])

    valid_bands: list[list[BBox]] = []
    for bd in bands:
        bd_s = sorted(bd, key=lambda b: b[0])
        if len(bd_s) < 2:
            continue
        ub = union_bboxes(bd_s)
        if ub is None or (ub[2] - ub[0]) < 0.24 * p_width:
            continue
        if all(bd_s[k + 1][0] - bd_s[k][2] <= 10.0 for k in range(len(bd_s) - 1)):
            valid_bands.append(bd_s)
    if not valid_bands:
        return []

    tessellations: list[list[list[BBox]]] = []
    for bd in sorted(valid_bands, key=lambda b: b[0][1]):
        if not tessellations:
            tessellations.append([bd])
            continue
        prev_last = tessellations[-1][-1]
        prev_y1 = max(b[3] for b in prev_last)
        cur_y0 = min(b[1] for b in bd)
        prev_x0, prev_x1 = min(b[0] for b in prev_last), max(b[2] for b in prev_last)
        cur_x0, cur_x1 = min(b[0] for b in bd), max(b[2] for b in bd)
        if 0.0 <= cur_y0 - prev_y1 <= 5.0 and abs(cur_x0 - prev_x0) <= 22.0 and abs(cur_x1 - prev_x1) <= 22.0:
            tessellations[-1].append(bd)
        elif cur_y0 - prev_y1 > 55.0 or abs(cur_x0 - prev_x0) > 30.0:
            tessellations.append([bd])

    out: list[TableNode] = []
    for bands_grp in tessellations:
        # Check if top shaded band is actually body data (e.g. PMC13785271 p5 symbols ●/◐)
        top_bd = bands_grp[0]
        top_texts: list[str] = []
        for rect in top_bd:
            rws = [
                str(w[4]).strip()
                for w in words
                if len(w) >= 5
                and rect[0] - 2.0 <= 0.5 * (float(w[0]) + float(w[2])) <= rect[2] + 2.0
                and rect[1] - 2.0 <= 0.5 * (float(w[1]) + float(w[3])) <= rect[3] + 2.0
            ]
            top_texts.append(" ".join(rws))
        sym_or_num = sum(1 for t in top_texts if t and (not re.search(r"[A-Za-z]{2,}", t)))
        is_body_shaded = (len(top_texts) >= 2 and sym_or_num / len(top_texts) >= 0.50)

        header_bands = [] if is_body_shaded else bands_grp[:3]
        tx0 = min(b[0] for bd in bands_grp for b in bd)
        tx1 = max(b[2] for bd in bands_grp for b in bd)
        ty0 = min(b[1] for bd in bands_grp for b in bd)
        leaf_rects = sorted(bands_grp[-1], key=lambda b: b[0])
        col_intervals: list[list[float]] = [[b[0], b[2]] for b in leaf_rects]

        # Check for unshaded left stub/columns (e.g. PMC13785271 p5 or PMC13554224 p9)
        shade_y1 = max(b[3] for bd in bands_grp for b in bd)
        aligned_hrs = [
            hr
            for hr in h_rules
            if ty0 - 30.0 <= hr[1] <= shade_y1 + 25.0
            and abs(hr[2] - tx1) <= 18.0
            and (hr[2] - hr[0]) >= 0.60 * (tx1 - tx0)
        ]
        if aligned_hrs:
            rule_min_x0 = min(hr[0] for hr in aligned_hrs)
            if tx0 - rule_min_x0 >= 12.0:
                stub_ws = [
                    w
                    for w in words
                    if len(w) >= 5
                    and float(w[0]) >= rule_min_x0 - 2.0
                    and float(w[2]) <= tx0 + 2.0
                    and ty0 - 15.0 <= 0.5 * (float(w[1]) + float(w[3])) <= shade_y1 + 20.0
                ]
                if len(stub_ws) >= 2:
                    stub_x0 = min(float(w[0]) for w in stub_ws)
                    if tx0 - stub_x0 >= 12.0:
                        if tx0 - stub_x0 >= 0.22 * p_width:
                            med_sh = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in stub_ws)
                            s_wrows = _cluster_words_into_rows(stub_ws, max(3.4, 0.52 * med_sh))
                            s_phrases = [_atomic_phrases_from_row(rw, tight_numeric=True) for rw in s_wrows]
                            left_cols = _solve_columns_1d_dp(
                                s_phrases, x_min=stub_x0 - 2.0, x_max=tx0, med_h=med_sh
                            )
                            col_intervals = left_cols + col_intervals
                        else:
                            col_intervals.insert(0, [stub_x0 - 2.0, tx0])
                        tx0 = stub_x0 - 2.0
        elif tx0 >= 30.0 and tx0 < 0.44 * p_width:
            stub_ws = [
                w
                for w in words
                if len(w) >= 5
                and float(w[2]) <= tx0 + 2.0
                and float(w[0]) >= max(10.0, tx0 - 0.30 * p_width)
                and ty0 - 15.0 <= 0.5 * (float(w[1]) + float(w[3])) <= shade_y1 + 20.0
            ]
            if len(stub_ws) >= 2:
                med_sh = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in stub_ws)
                s_wrows = _cluster_words_into_rows(stub_ws, max(3.4, 0.52 * med_sh))
                w_counts = [len(rw) for rw in s_wrows]
                med_wc = statistics.median(w_counts) if w_counts else 0.0
                prose_frac = (sum(1 for c in w_counts if c >= 6) / len(w_counts)) if w_counts else 1.0
                if med_wc <= 4.5 and prose_frac < 0.40:
                    stub_x0 = min(float(w[0]) for w in stub_ws)
                    if tx0 - stub_x0 >= 20.0:
                        if tx0 - stub_x0 >= 0.22 * p_width:
                            s_phrases = [_atomic_phrases_from_row(rw, tight_numeric=True) for rw in s_wrows]
                            left_cols = _solve_columns_1d_dp(
                                s_phrases, x_min=stub_x0 - 2.0, x_max=tx0, med_h=med_sh
                            )
                            col_intervals = left_cols + col_intervals
                        else:
                            col_intervals.insert(0, [stub_x0 - 2.0, tx0])
                        tx0 = stub_x0 - 2.0

        n_cols = len(col_intervals)
        if n_cols < 2:
            continue

        # If body-shaded, find unshaded header row immediately above ty0
        orig_shade_y0 = ty0
        unshaded_hdr_rows: list[list[Any]] = []
        if is_body_shaded:
            above_ws = [
                w
                for w in words
                if len(w) >= 5
                and float(w[2]) >= tx0 - 6.0
                and float(w[0]) <= tx1 + 6.0
                and orig_shade_y0 - 32.0 <= 0.5 * (float(w[1]) + float(w[3])) < orig_shade_y0 - 0.5
            ]
            if above_ws:
                med_ah = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in above_ws)
                unshaded_hdr_rows = _cluster_words_into_rows(above_ws, max(3.5, 0.55 * med_ah))
                # Keep only rows that don't start with Table N caption
                unshaded_hdr_rows = [
                    rw
                    for rw in unshaded_hdr_rows
                    if not _TABLE_CAP_RE.match(" ".join(str(w[4]) for w in sorted(rw, key=lambda z: float(z[0]))))
                ]
                if unshaded_hdr_rows:
                    ty0 = min(float(w[1]) for rw in unshaded_hdr_rows for w in rw)

        hdr_y1 = orig_shade_y0 if is_body_shaded else max(b[3] for bd in header_bands for b in bd)
        span_w = max(1.0, tx1 - tx0)

        # Bottom rule stop
        raw_bot_ys = sorted(
            hr[1]
            for hr in h_rules
            if hr[1] > hdr_y1 + 10.0
            and (hr[2] - hr[0]) >= 0.60 * span_w
            and min(hr[2], tx1 + 18.0) - max(hr[0], tx0 - 18.0) >= 0.55 * span_w
        )
        bot_ys: list[float] = []
        for ry in raw_bot_ys:
            if not bot_ys or ry - bot_ys[-1] > 3.5:
                bot_ys.append(ry)
        y_bottom_rule: float | None = None
        if bot_ys:
            if bot_ys[0] - hdr_y1 >= 28.0:
                y_bottom_rule = bot_ys[0]
            else:
                y_bottom_rule = bot_ys[0]
                for k in range(1, len(bot_ys)):
                    if bot_ys[k] - bot_ys[k - 1] <= 36.0:
                        y_bottom_rule = bot_ys[k]
                    else:
                        break

        below_ws = [
            w
            for w in words
            if len(w) >= 5
            and float(w[2]) >= tx0 - 6.0
            and float(w[0]) <= tx1 + 6.0
            and hdr_y1 - 1.0 <= 0.5 * (float(w[1]) + float(w[3])) <= 0.94 * p_height
        ]
        if not below_ws:
            continue
        med_h = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in below_ws)
        below_rows = _cluster_words_into_rows(below_ws, max(3.5, 0.55 * med_h))

        body_word_rows: list[list[Any]] = []
        prev_y1 = hdr_y1
        for brw in below_rows:
            br_s = sorted(brw, key=lambda w: float(w[0]))
            ry0 = min(float(w[1]) for w in br_s)
            ry1 = max(float(w[3]) for w in br_s)
            if y_bottom_rule is not None and 0.5 * (ry0 + ry1) > y_bottom_rule + 1.5:
                break
            max_gap = max(65.0, 6.0 * med_h) if y_bottom_rule is not None else max(26.0, 2.8 * med_h)
            if (ry0 - prev_y1) > max_gap:
                break
            line_txt = " ".join(str(w[4]) for w in br_s).strip()
            if _CAPTION_STOP_RE.match(line_txt) or _FOOTNOTE_STOP_RE.match(line_txt) or _BANNER_STOP_RE.match(line_txt):
                break
            phrases = _atomic_phrases_from_row(br_s, tight_numeric=False)
            line_w = float(br_s[-1][2]) - float(br_s[0][0])
            stop_hits = sum(1 for w in br_s if str(w[4]).strip(".,;:()").lower() in _PROSE_STOP_WORDS)
            if len(phrases) == 1 and line_w >= 0.72 * span_w and stop_hits >= 2:
                break
            body_word_rows.append(br_s)
            prev_y1 = ry1

        if not body_word_rows:
            continue

        # Scale-invariant ink-gutter subdivision inside shaded columns (handles both wide full-page
        # shaded bands AND compact 2-column journal shaded blocks like ACS JPCL/Omega!)
        expanded_cols: list[list[float]] = []
        subdivided_parent_rects: set[tuple[float, float]] = set()
        for cx0, cx1 in col_intervals:
            col_w = cx1 - cx0
            if col_w >= 30.0:
                sub_ws = [
                    w
                    for rw in body_word_rows
                    for w in rw
                    if cx0 - 2.0 <= 0.5 * (float(w[0]) + float(w[2])) <= cx1 + 2.0
                ]
                hdr_sub_ws = [
                    w
                    for w in words
                    if len(w) >= 5
                    and cx0 - 2.0 <= 0.5 * (float(w[0]) + float(w[2])) <= cx1 + 2.0
                    and ty0 - 2.0 <= 0.5 * (float(w[1]) + float(w[3])) <= hdr_y1 + 2.0
                ]
                use_ws = (hdr_sub_ws + sub_ws) if len(body_word_rows) <= 2 else sub_ws
                if len(use_ws) >= 2:
                    sub_wrows = _cluster_words_into_rows(use_ws, max(3.4, 0.52 * med_h))
                    sub_phrases = [_atomic_phrases_from_row(rw, tight_numeric=True) for rw in sub_wrows]
                    multi_phrase_frac = (
                        sum(1 for pr in sub_phrases if len(pr) >= 2) / max(1, len(sub_phrases))
                    )
                    if col_w >= 0.35 * p_width or (len(sub_phrases) >= 2 and multi_phrase_frac >= 0.60):
                        hdr_sub_phrases = [
                            _atomic_phrases_from_row(rw, tight_numeric=True)
                            for rw in _cluster_words_into_rows(hdr_sub_ws, max(3.4, 0.52 * med_h))
                        ] if hdr_sub_ws else []
                        sub_cols = _solve_columns_1d_dp(
                            sub_phrases,
                            x_min=cx0,
                            x_max=cx1,
                            med_h=med_h,
                            header_phrases=hdr_sub_phrases,
                        )
                        if len(sub_cols) >= 2:
                            expanded_cols.extend(sub_cols)
                            subdivided_parent_rects.add((round(cx0, 1), round(cx1, 1)))
                            continue
            expanded_cols.append([cx0, cx1])
        col_intervals = expanded_cols
        n_cols = len(col_intervals)

        grid: list[list[str]] = []
        cell_bboxes: list[list[BBox]] = []
        span_map: dict[tuple[int, int], tuple[int, int]] = {}

        if is_body_shaded and unshaded_hdr_rows:
            h_rows, h_boxes = _consolidate_logical_rows(unshaded_hdr_rows[-1:], col_intervals, [], med_h)
            grid.extend(h_rows)
            cell_bboxes.extend(h_boxes)
        else:
            for b_idx, bd in enumerate(header_bands):
                row_cells = [""] * n_cols
                band_y0 = min(b[1] for b in bd)
                band_y1 = max(b[3] for b in bd)
                row_boxes: list[BBox] = [(col_intervals[c][0], band_y0, col_intervals[c][1], band_y1) for c in range(n_cols)]
                for rect in bd:
                    rx0, ry0, rx1, ry1 = rect
                    r_words = [
                        w
                        for w in words
                        if len(w) >= 5
                        and rx0 - 2.0 <= 0.5 * (float(w[0]) + float(w[2])) <= rx1 + 2.0
                        and ry0 - 2.0 <= 0.5 * (float(w[1]) + float(w[3])) <= ry1 + 2.0
                    ]
                    r_words.sort(key=lambda w: (round(float(w[1]) / max(3.0, 0.5 * med_h)), float(w[0])))
                    cell_txt = " ".join(str(w[4]).strip() for w in r_words if str(w[4]).strip()).strip()
                    spanned_cols = [
                        c
                        for c, (cx0, cx1) in enumerate(col_intervals)
                        if min(rx1, cx1) - max(rx0, cx0) >= 0.45 * max(1.0, min(rx1 - rx0, cx1 - cx0))
                    ]
                    if not spanned_cols:
                        cx = 0.5 * (rx0 + rx1)
                        spanned_cols = [min(range(n_cols), key=lambda c: abs(0.5 * (col_intervals[c][0] + col_intervals[c][1]) - cx))]
                    c_start, c_end = min(spanned_cols), max(spanned_cols)
                    if not cell_txt:
                        continue
                    if c_start == c_end or (
                        (col_intervals[c_end][1] - col_intervals[c_start][0]) <= 0.35 * p_width
                        and (round(rx0, 1), round(rx1, 1)) not in subdivided_parent_rects
                    ):
                        row_cells[c_start] = cell_txt
                        row_boxes[c_start] = rect
                        if c_end > c_start:
                            span_map[(b_idx, c_start)] = (1, c_end - c_start + 1)
                    else:
                        # Subdivided rect: snap individual header phrases into sub-columns
                        r_wrows = _cluster_words_into_rows(r_words, max(3.2, 0.5 * med_h))
                        for rw_h in r_wrows:
                            for px0, px1, ptxt in _atomic_phrases_from_row(rw_h, tight_numeric=True):
                                pcx = 0.5 * (px0 + px1)
                                sc_idx = min(
                                    range(c_start, c_end + 1),
                                    key=lambda c: (
                                        0.0
                                        if col_intervals[c][0] <= pcx <= col_intervals[c][1]
                                        else min(abs(pcx - col_intervals[c][0]), abs(pcx - col_intervals[c][1]))
                                    ),
                                )
                                row_cells[sc_idx] = f"{row_cells[sc_idx]} {ptxt}".strip() if row_cells[sc_idx] else ptxt
                                row_boxes[sc_idx] = (px0, ry0, px1, ry1)
                grid.append(row_cells)
                cell_bboxes.append(row_boxes)

        hdr_count = len(grid) if grid else 1
        internal_h = [hr for hr in h_rules if hdr_y1 + 4.0 < hr[1] < (y_bottom_rule or p_height) - 4.0 and (hr[2] - hr[0]) >= 0.5 * span_w]
        body_rows, body_boxes = _consolidate_logical_rows(body_word_rows, col_intervals, internal_h, med_h)
        grid.extend(body_rows)
        cell_bboxes.extend(body_boxes)
        if len(grid) < 2:
            continue

        ty1 = max(float(w[3]) for rw in body_word_rows for w in rw) + 2.0
        tbbox: BBox = (tx0, ty0, tx1, ty1)
        hdr_rows, col_headers, clean_rows = infer_multicolumn_headers(
            grid, header_row_count=min(hdr_count, len(grid)), span_map=span_map
        )
        if not is_plausible_table(
            clean_rows, source_backend="apex_tessellation", page_num=page_num, bbox=tbbox, page_height=p_height
        ):
            continue
        cell_spans = extract_header_and_body_spans(clean_rows, header_row_count=hdr_rows, explicit_spans=span_map)
        conf = max(0.05, table_quality_score(clean_rows))
        cells = _build_cells_from_grid(clean_rows, cell_bboxes, cell_spans, hdr_rows, conf, page_num)
        tnode = TableNode(
            node_id=f"p{page_num}_tbl_atess_{idx_offset + len(out)}",
            page=page_num,
            rows=clean_rows,
            bbox=tbbox,
            cells=cells,
            source_backend="apex_tessellation",
            confidence=conf,
            header_rows=hdr_rows,
            col_headers=col_headers,
        )
        if not audit_table_geometric_defects(tnode, words)["reject"]:
            out.append(tnode)
    return out


# ---------------------------------------------------------------------------
# Stage 2: Rule-Banded & Word-Level 1D-DP Column-Gutter Booktabs Solver
# ---------------------------------------------------------------------------

def _solve_booktabs_from_word_region(
    page_num: int,
    words: Sequence[tuple[Any, ...]],
    tx0: float,
    ty0: float,
    tx1: float,
    ty1: float,
    *,
    y_midrule: float | None,
    internal_h_rules: Sequence[tuple[float, float, float]],
    cmidrules: Sequence[tuple[float, float, float]],
    seg_cols: Sequence[tuple[float, float]] | None,
    p_height: float,
    source_backend: str,
    node_id: str,
) -> TableNode | None:
    """Solve columns via 1D-DP (or seg_cols), project bipartite headers, and consolidate rows."""
    reg_words = [
        w
        for w in words
        if len(w) >= 5
        and float(w[2]) >= tx0 - 6.0
        and float(w[0]) <= tx1 + 6.0
        and ty0 - 2.0 <= 0.5 * (float(w[1]) + float(w[3])) <= ty1 + 2.0
    ]
    if len(reg_words) < 4:
        return None
    med_h = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in reg_words)
    row_tol = max(3.4, 0.52 * med_h)

    if y_midrule is not None:
        hdr_ws = [w for w in reg_words if 0.5 * (float(w[1]) + float(w[3])) < y_midrule]
        body_ws = [w for w in reg_words if 0.5 * (float(w[1]) + float(w[3])) >= y_midrule]
    else:
        all_wrows = _cluster_words_into_rows(reg_words, row_tol)
        if len(all_wrows) < 2:
            return None
        hdr_ws = list(all_wrows[0])
        body_ws = [w for rw in all_wrows[1:] for w in rw]

    if not hdr_ws or not body_ws:
        return None

    hdr_wrows = _cluster_words_into_rows(hdr_ws, row_tol)
    body_wrows = _cluster_words_into_rows(body_ws, row_tol)
    if not hdr_wrows or not body_wrows:
        return None

    # 1. Solve column intervals
    if seg_cols and len(seg_cols) >= 3:
        col_intervals = [[a, b] for a, b in seg_cols]
        # A segmented rule can cover only the main grid when a stub is
        # separated by a gutter. Preserve its boundaries and solve the
        # uncovered portion independently from the aligned body text.
        left_edge, right_edge = seg_cols[0][0], seg_cols[-1][1]
        side_regions = ((tx0, left_edge), (right_edge, tx1))
        for (lo, hi), is_left in zip(side_regions, (True, False)):
            if hi - lo < 10.0:
                continue
            side_phrases = [
                _atomic_phrases_from_row(
                    [w for w in row if lo <= 0.5 * (float(w[0]) + float(w[2])) < hi],
                    tight_numeric=True,
                )
                for row in body_wrows
            ]
            if sum(bool(row) for row in side_phrases) < 2:
                continue
            side_cols = _solve_columns_1d_dp(
                side_phrases, x_min=lo, x_max=hi, med_h=med_h
            )
            col_intervals = side_cols + col_intervals if is_left else col_intervals + side_cols
    else:
        hdr_phrases = [_atomic_phrases_from_row(rw, tight_numeric=True) for rw in hdr_wrows]
        body_phrases = [_atomic_phrases_from_row(rw, tight_numeric=True) for rw in body_wrows]
        solve_phrases = body_phrases if len(body_phrases) >= 3 else (hdr_phrases + body_phrases)
        col_intervals = _solve_columns_1d_dp(
            solve_phrases,
            x_min=min(tx0, min(float(w[0]) for w in reg_words)),
            x_max=max(tx1, max(float(w[2]) for w in reg_words)),
            med_h=med_h,
            cmidrules=cmidrules,
            header_phrases=hdr_phrases,
        )

    n_cols = len(col_intervals)
    if n_cols < 2:
        return None

    # 2. Project header lines onto solved leaf columns (exact cmidrule-banded hierarchy when present!)
    hdr_grid: list[list[str]] = []
    hdr_boxes: list[list[BBox]] = []
    span_map: dict[tuple[int, int], tuple[int, int]] = {}

    cmid_ys: list[float] = []
    for cr in sorted(cmidrules, key=lambda r: r[1]):
        if not cmid_ys or cr[1] - cmid_ys[-1] > 4.0:
            cmid_ys.append(cr[1])

    if cmid_ys and y_midrule is not None:
        # Exact cmidrule-banded multi-level header projection (e.g. MDPI/Elsevier/Nature spanning headers):
        # Level boundaries are [ty0, cmid_y_0, ..., cmid_y_{k-1}, y_midrule].
        # Words in columns outside all cmidrules are placed in Level 0 (for clean rowspan).
        band_edges = [ty0 - 2.0] + cmid_ys + [y_midrule + 1.0]
        n_levels = len(band_edges) - 1
        hdr_grid = [[""] * n_cols for _ in range(n_levels)]
        hdr_boxes = [
            [(col_intervals[c][0], band_edges[lv], col_intervals[c][1], band_edges[lv + 1]) for c in range(n_cols)]
            for lv in range(n_levels)
        ]
        # Map each cmidrule at level lv to its exact leaf column span [c_start..c_end]
        cmid_spans_by_level: dict[int, list[tuple[int, int]]] = {}
        cmid_covered_cols: set[int] = set()
        for lv, cy in enumerate(cmid_ys):
            lv_rules = [r for r in cmidrules if abs(r[1] - cy) <= 4.0]
            for r_x0, _, r_x1 in lv_rules:
                sp_cols = [
                    c
                    for c, (cx0, cx1) in enumerate(col_intervals)
                    if min(r_x1, cx1) - max(r_x0, cx0) >= 0.35 * max(1.0, min(r_x1 - r_x0, cx1 - cx0))
                ]
                if len(sp_cols) >= 2:
                    c_lo, c_hi = min(sp_cols), max(sp_cols)
                    cmid_spans_by_level.setdefault(lv, []).append((c_lo, c_hi))
                    span_map[(lv, c_lo)] = (1, c_hi - c_lo + 1)
                    cmid_covered_cols.update(range(c_lo, c_hi + 1))

        # Snap each header word row into its exact level & column:
        # Only collapse into span start c_lo when a visual line has a SINGLE phrase spanning [c_lo..c_hi]
        # (never collapse distinct leaf sub-headers like "5% | 10% | 25% | 50%" into c_lo!).
        hdr_grid = []
        hdr_boxes = []
        span_map = {}
        # Group hdr_wrows by visual band; keep distinct visual rows if a band has both a spanning title
        # row (1 phrase in span) AND a multi-column sub-header row (>=2 phrases in span).
        band_visual_rows: list[list[list[Any]]] = [[] for _ in range(n_levels)]
        stub_accum: dict[int, list[tuple[float, float, float, float, str]]] = {}
        for rw in hdr_wrows:
            ry0 = min(float(w[1]) for w in rw)
            ry1 = max(float(w[3]) for w in rw)
            ryc = 0.5 * (ry0 + ry1)
            raw_lv = min(n_levels - 1, max(0, next((k for k in range(n_levels) if ryc <= band_edges[k + 1]), n_levels - 1)))
            band_visual_rows[raw_lv].append(rw)

        for lv in range(n_levels):
            vrows = band_visual_rows[lv]
            if not vrows:
                continue
            # Check if this level has multiple visual rows with differing phrase structure
            # (e.g. "Mass Loss" on line 1, "5% | 10% | 25% | 50%" on line 2)
            lv_emitted_rows: list[list[str]] = []
            lv_emitted_boxes: list[list[BBox]] = []
            for rw in vrows:
                ry0 = min(float(w[1]) for w in rw)
                ry1 = max(float(w[3]) for w in rw)
                phrases_rw = _atomic_phrases_from_row(rw, tight_numeric=True)
                row_cells = [""] * n_cols
                row_boxes: list[BBox] = [(col_intervals[c][0], ry0, col_intervals[c][1], ry1) for c in range(n_cols)]
                # Count how many distinct leaf columns in each cmidrule span have phrases on THIS visual line
                assigned: list[tuple[int, float, float, str]] = []
                for px0, px1, ptxt in phrases_rw:
                    pcx = 0.5 * (px0 + px1)
                    c_best = min(
                        range(n_cols),
                        key=lambda k: (
                            0.0
                            if col_intervals[k][0] <= pcx <= col_intervals[k][1]
                            else min(abs(pcx - col_intervals[k][0]), abs(pcx - col_intervals[k][1]))
                        ),
                    )
                    if c_best not in cmid_covered_cols:
                        stub_accum.setdefault(c_best, []).append((px0, ry0, px1, ry1, ptxt))
                    else:
                        assigned.append((c_best, px0, px1, ptxt))
                if not assigned:
                    continue
                for c_best, px0, px1, ptxt in assigned:
                    target_c = c_best
                    sp_for_c = next(
                        ((c_lo, c_hi) for (c_lo, c_hi) in cmid_spans_by_level.get(lv, ()) if c_lo <= c_best <= c_hi),
                        None,
                    )
                    if sp_for_c is not None:
                        c_lo, c_hi = sp_for_c
                        in_span_cnt = sum(1 for cc, _, _, _ in assigned if c_lo <= cc <= c_hi)
                        sp_x0, sp_x1 = col_intervals[c_lo][0], col_intervals[c_hi][1]
                        sp_mid = 0.5 * (sp_x0 + sp_x1)
                        pcx_cur = 0.5 * (px0 + px1)
                        is_centered_in_span = abs(pcx_cur - sp_mid) <= 0.30 * max(1.0, sp_x1 - sp_x0)
                        if in_span_cnt == 1 and is_centered_in_span:
                            target_c = c_lo
                            span_map[(len(hdr_grid) + len(lv_emitted_rows), c_lo)] = (1, c_hi - c_lo + 1)
                    row_cells[target_c] = _join_cell_lines([row_cells[target_c], ptxt])
                    row_boxes[target_c] = (px0, ry0, px1, ry1)
                if any(row_cells):
                    # Merge disjoint-column rows within the same cmidrule band (e.g. vertically offset
                    # "Residue" in col 6 alongside "Mass Loss" spanning cols 2..5).
                    merged_disjoint = False
                    if lv_emitted_rows:
                        prev_r = lv_emitted_rows[-1]
                        prev_b = lv_emitted_boxes[-1]
                        prev_row_idx = len(hdr_grid) + len(lv_emitted_rows) - 1
                        cur_cols = {c for c, v in enumerate(row_cells) if v}
                        prev_cols = {c for c, v in enumerate(prev_r) if v}
                        # Also expand prev_cols by any span_map on prev_row_idx
                        prev_covered = set(prev_cols)
                        for (sr, sc), (_, scs) in span_map.items():
                            if sr == prev_row_idx:
                                prev_covered.update(range(sc, min(n_cols, sc + scs)))
                        # Only merge if cur_cols is strictly outside prev_cols AND has <= 2 cells (unspanned side label)
                        if not (cur_cols & prev_cols) and len(cur_cols) <= 2 and len(prev_cols) <= 2:
                            # If prev_row had a span covering cur_cols, trim that span so it stops before cur_cols!
                            for c_new in cur_cols:
                                for (sr, sc), (srs, scs) in list(span_map.items()):
                                    if sr == prev_row_idx and sc < c_new < sc + scs:
                                        new_scs = c_new - sc
                                        if new_scs >= 2:
                                            span_map[(sr, sc)] = (srs, new_scs)
                                        else:
                                            span_map.pop((sr, sc), None)
                                prev_r[c_new] = row_cells[c_new]
                                prev_b[c_new] = row_boxes[c_new]
                            merged_disjoint = True
                    if not merged_disjoint:
                        lv_emitted_rows.append(row_cells)
                        lv_emitted_boxes.append(row_boxes)
            # If this cmidrule band has multiple visual lines where the first line is NOT a single
            # spanning super-header (i.e. >=2 distinct column phrases already exist on line 0, such as
            # wrapped "Mass Loss / 5%" headers), collapse the band's wrapped lines into ONE header row!
            if len(lv_emitted_rows) >= 2:
                first_non_e = sum(1 for v in lv_emitted_rows[0] if v)
                band_base_idx = len(hdr_grid)
                has_explicit_span_in_band = any(
                    band_base_idx <= sr < band_base_idx + len(lv_emitted_rows)
                    for (sr, _), (_, scs) in span_map.items()
                    if scs >= 2
                )
                if first_non_e >= 2 and not has_explicit_span_in_band:
                    collapsed_lv = [""] * n_cols
                    collapsed_lv_b: list[BBox] = []
                    for c_i in range(n_cols):
                        collapsed_lv[c_i] = _join_cell_lines([er[c_i] for er in lv_emitted_rows if er[c_i]])
                        c_bs = [eb[c_i] for er, eb in zip(lv_emitted_rows, lv_emitted_boxes) if er[c_i]]
                        collapsed_lv_b.append(union_bboxes(c_bs) or lv_emitted_boxes[0][c_i])
                    lv_emitted_rows = [collapsed_lv]
                    lv_emitted_boxes = [collapsed_lv_b]
            hdr_grid.extend(lv_emitted_rows)
            hdr_boxes.extend(lv_emitted_boxes)

        # Place ungrouped stub columns (e.g. "No.", "Material") in Row 0 so they get clean rowspan
        if hdr_grid and stub_accum:
            for c_st, items in stub_accum.items():
                hdr_grid[0][c_st] = _join_cell_lines([it[4] for it in items])
                hdr_boxes[0][c_st] = (
                    min(it[0] for it in items),
                    min(it[1] for it in items),
                    max(it[2] for it in items),
                    max(it[3] for it in items),
                )
    else:
        for rw in hdr_wrows:
            ry0 = min(float(w[1]) for w in rw)
            ry1 = max(float(w[3]) for w in rw)
            row_cells = [""] * n_cols
            row_boxes: list[BBox] = [(col_intervals[c][0], ry0, col_intervals[c][1], ry1) for c in range(n_cols)]
            for px0, px1, ptxt in _atomic_phrases_from_row(rw, tight_numeric=True):
                overlapping = [
                    c
                    for c, (cx0, cx1) in enumerate(col_intervals)
                    if min(px1, cx1) - max(px0, cx0) >= 0.35 * max(1.0, min(px1 - px0, cx1 - cx0))
                ]
                if not overlapping:
                    pcx = 0.5 * (px0 + px1)
                    overlapping = [
                        min(
                            range(n_cols),
                            key=lambda k: (
                                0.0
                                if col_intervals[k][0] <= pcx <= col_intervals[k][1]
                                else min(abs(pcx - col_intervals[k][0]), abs(pcx - col_intervals[k][1]))
                            ),
                        )
                    ]
                c0 = overlapping[0]
                row_cells[c0] = f"{row_cells[c0]} {ptxt}".strip() if row_cells[c0] else ptxt
                row_boxes[c0] = (px0, ry0, px1, ry1)
                if len(overlapping) >= 2:
                    span_map[(len(hdr_grid), c0)] = (1, overlapping[-1] - c0 + 1)
            if any(row_cells):
                hdr_grid.append(row_cells)
                hdr_boxes.append(row_boxes)

    # Strip any 100%-empty rows inside hdr_grid and remap span_map indices cleanly
    non_empty_hdr_idxs = [idx for idx, hr in enumerate(hdr_grid) if any(str(c or "").strip() for c in hr)]
    if len(non_empty_hdr_idxs) < len(hdr_grid):
        old_to_new = {old: new for new, old in enumerate(non_empty_hdr_idxs)}
        hdr_grid = [hdr_grid[idx] for idx in non_empty_hdr_idxs]
        hdr_boxes = [hdr_boxes[idx] for idx in non_empty_hdr_idxs]
        span_map = {
            (old_to_new[r_k], c_k): sp
            for (r_k, c_k), sp in span_map.items()
            if r_k in old_to_new
        }
    if not hdr_grid:
        return None

    # Collapse wrapped multi-line single-level headers (e.g. PMC13786847 p2, PMC13805293 p15)
    if len(hdr_grid) >= 2 and not cmidrules and not span_map:
        collapsed_h = [""] * n_cols
        collapsed_hb: list[BBox] = []
        for c_i in range(n_cols):
            collapsed_h[c_i] = _join_cell_lines([hr[c_i] for hr in hdr_grid if hr[c_i]])
            c_bs = [hb[c_i] for hr, hb in zip(hdr_grid, hdr_boxes) if hr[c_i]]
            collapsed_hb.append(union_bboxes(c_bs) or hdr_boxes[0][c_i])
        hdr_grid = [collapsed_h]
        hdr_boxes = [collapsed_hb]

    # 3. Consolidate logical body rows
    body_rows, body_boxes = _consolidate_logical_rows(body_wrows, col_intervals, internal_h_rules, med_h)
    filtered = [(r, b) for r, b in zip(body_rows, body_boxes) if any(str(c or "").strip() for c in r)]
    if not filtered:
        return None
    body_rows = [r for r, _ in filtered]
    body_boxes = [b for _, b in filtered]

    grid = hdr_grid + body_rows
    cell_bboxes = hdr_boxes + body_boxes
    hdr_count = min(
        max(len(hdr_grid), detect_table_header_rows(grid)),
        max(1, len(grid) - 1),
    )
    hdr_rows, col_headers, clean_rows = infer_multicolumn_headers(
        grid, header_row_count=hdr_count, span_map=span_map
    )
    tbbox: BBox = (
        min(float(w[0]) for w in reg_words),
        min(float(w[1]) for w in reg_words),
        max(float(w[2]) for w in reg_words),
        max(float(w[3]) for w in reg_words),
    )
    if not is_plausible_table(
        clean_rows, source_backend=source_backend, page_num=page_num, bbox=tbbox, page_height=p_height
    ):
        return None
    cell_spans = extract_header_and_body_spans(clean_rows, header_row_count=hdr_rows, explicit_spans=span_map)
    conf = max(0.05, table_quality_score(clean_rows))
    cells = _build_cells_from_grid(clean_rows, cell_bboxes, cell_spans, hdr_rows, conf, page_num)
    tnode = TableNode(
        node_id=node_id,
        page=page_num,
        rows=clean_rows,
        bbox=tbbox,
        cells=cells,
        source_backend=source_backend,
        confidence=conf,
        header_rows=hdr_rows,
        col_headers=col_headers,
    )
    if audit_table_geometric_defects(tnode, words)["reject"]:
        return None
    return tnode


def _solve_rule_banded_booktabs_tables(
    page_num: int,
    words: Sequence[tuple[Any, ...]],
    h_rules: Sequence[tuple[float, float, float]],
    seg_splits: dict[int, list[tuple[float, float]]],
    p_width: float,
    p_height: float,
    existing_bboxes: Sequence[BBox],
    idx_offset: int = 0,
) -> list[TableNode]:
    """Extract booktabs & open-bottom rule-banded tables via 1D-DP columns and rule-band rows."""
    if not words:
        return []
    min_w = max(70.0, 0.14 * p_width)
    cand_h = [
        (idx, hr)
        for idx, hr in enumerate(h_rules)
        if (hr[2] - hr[0]) >= min_w and 0.045 * p_height <= hr[1] <= 0.94 * p_height
    ]
    if len(cand_h) < 2:
        return []

    # Group aligned full-width rules into vertical table stacks (allow tall tables up to 540pt unless caption/banner intervenes)
    groups: list[list[tuple[int, tuple[float, float, float]]]] = []
    for idx, hr in sorted(cand_h, key=lambda item: item[1][1]):
        placed = False
        for grp in groups:
            ref_x0 = min(r[1][0] for r in grp)
            ref_x1 = max(r[1][2] for r in grp)
            prev_y = grp[-1][1][1]
            v_gap = hr[1] - prev_y
            same_width = abs(hr[0] - ref_x0) <= 18.0 and abs(hr[2] - ref_x1) <= 18.0
            within_span = hr[0] >= ref_x0 - 28.0 and hr[2] <= ref_x1 + 28.0
            if not within_span:
                continue
            if (same_width and v_gap <= 540.0) or (v_gap <= 65.0):
                # Do not merge across a Table/Figure caption, section banner, or multi-line body prose
                has_stopper_between = False
                if v_gap >= 6.0:
                    between_ws = [
                        w
                        for w in words
                        if len(w) >= 5
                        and float(w[2]) >= ref_x0 - 10.0
                        and float(w[0]) <= ref_x1 + 10.0
                        and prev_y + 1.5 < 0.5 * (float(w[1]) + float(w[3])) < hr[1] - 1.5
                    ]
                    if between_ws:
                        med_bw = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in between_ws)
                        b_wrows = _cluster_words_into_rows(between_ws, max(3.4, 0.52 * med_bw))
                        prose_line_cnt = 0
                        span_ref_w = max(1.0, ref_x1 - ref_x0)
                        for brw in b_wrows:
                            br_s = sorted(brw, key=lambda z: float(z[0]))
                            ltxt = " ".join(str(w[4]) for w in br_s).strip()
                            if _CAPTION_STOP_RE.match(ltxt) or _BANNER_STOP_RE.match(ltxt):
                                has_stopper_between = True
                                break
                            if (
                                len(br_s) >= 8
                                and float(br_s[0][0]) <= ref_x0 + 24.0
                                and (float(br_s[-1][2]) - float(br_s[0][0])) >= 0.72 * span_ref_w
                            ):
                                phrases_b = _atomic_phrases_from_row(br_s, tight_numeric=False)
                                stop_hits_b = sum(
                                    1
                                    for w in br_s
                                    if str(w[4]).strip(".,;:()").lower() in _PROSE_STOP_WORDS
                                )
                                if len(phrases_b) == 1 and stop_hits_b >= 2:
                                    prose_line_cnt += 1
                        if prose_line_cnt >= 3:
                            has_stopper_between = True
                if not has_stopper_between:
                    grp.append((idx, hr))
                    placed = True
                    break
        if not placed:
            groups.append([(idx, hr)])

    out: list[TableNode] = []
    for grp in groups:
        if len(grp) < 2:
            continue
        tx0 = min(r[1][0] for r in grp)
        tx1 = max(r[1][2] for r in grp)
        span_w = max(1.0, tx1 - tx0)
        full_rules = [(idx, hr) for idx, hr in grp if (hr[2] - hr[0]) >= 0.72 * span_w]
        cmid_rules = [hr for _, hr in grp if (hr[2] - hr[0]) < 0.72 * span_w]
        if len(full_rules) < 2:
            continue

        # Drop any leading rules above an embedded Table N caption (e.g. RSC rule-boxed caption above header)
        while len(full_rules) >= 3:
            cap_idx: int | None = None
            for k_c in range(len(full_rules) - 2):
                cap_between = " ".join(
                    str(w[4])
                    for w in words
                    if len(w) >= 5
                    and full_rules[k_c][1][1] <= 0.5 * (float(w[1]) + float(w[3])) < full_rules[k_c + 1][1][1]
                ).strip()
                if _TABLE_CAP_RE.match(cap_between):
                    cap_idx = k_c
                    break
            if cap_idx is not None:
                full_rules = full_rules[cap_idx + 1 :]
            else:
                break

        # Recover collinear gapped left/right stub horizontal rules sharing >=2 exact y-coordinates
        # with this rule stack BEFORE computing mid_idx/headers (e.g. Scientific Reports broken stub rules).
        stack_ys = [hr[1] for _, hr in full_rules]
        stub_left_cands = [
            hr
            for _, hr in enumerate(h_rules)
            if hr[2] < tx0
            and 0.0 < tx0 - hr[2] <= 28.0
            and any(abs(hr[1] - sy) <= 1.8 for sy in stack_ys)
        ]
        if len(stub_left_cands) >= 2:
            tx0 = min(tx0, min(hr[0] for hr in stub_left_cands))
        stub_right_cands = [
            hr
            for _, hr in enumerate(h_rules)
            if hr[0] > tx1
            and 0.0 < hr[0] - tx1 <= 28.0
            and any(abs(hr[1] - sy) <= 1.8 for sy in stack_ys)
        ]
        if len(stub_right_cands) >= 2:
            tx1 = max(tx1, max(hr[2] for hr in stub_right_cands))

        ty0 = full_rules[0][1][1]
        mid_idx = 1
        # If top two rules enclose no header text (e.g. thick/double toprule), advance mid_idx
        while mid_idx + 1 < len(full_rules):
            between_cnt = sum(
                1
                for w in words
                if len(w) >= 5
                and float(w[2]) >= tx0 - 6.0
                and float(w[0]) <= tx1 + 6.0
                and full_rules[mid_idx - 1][1][1] <= 0.5 * (float(w[1]) + float(w[3])) < full_rules[mid_idx][1][1]
            )
            if between_cnt >= 2:
                break
            mid_idx += 1

        last_is_segmented = (
            full_rules[-1][0] in seg_splits
            and full_rules[-1][1][1] - ty0 <= 75.0
            and not any(idx in seg_splits for idx, _ in full_rules[1:-1])
        )
        is_open_bottom = (
            (len(full_rules) == 2 and (full_rules[1][1][1] - ty0) < 90.0)
            or last_is_segmented
        )
        if last_is_segmented:
            mid_idx = len(full_rules) - 1

        y_midrule = full_rules[mid_idx][1][1]
        seg_cols = seg_splits.get(full_rules[mid_idx][0])

        # Open-bottom booktabs (no bottomrule)
        if is_open_bottom:
            below_ws = [
                w
                for w in words
                if len(w) >= 5
                and float(w[2]) >= tx0 - 6.0
                and float(w[0]) <= tx1 + 6.0
                and y_midrule <= 0.5 * (float(w[1]) + float(w[3])) <= 0.935 * p_height
            ]
            if not below_ws:
                continue
            med_bh = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in below_ws)
            b_rows = _cluster_words_into_rows(below_ws, max(3.5, 0.55 * med_bh))
            prev_y1 = y_midrule
            ty1 = y_midrule + 10.0
            for rw in b_rows:
                rw_s = sorted(rw, key=lambda w: float(w[0]))
                ry0, ry1 = min(float(w[1]) for w in rw_s), max(float(w[3]) for w in rw_s)
                if (ry0 - prev_y1) > max(26.0, 2.8 * med_bh):
                    break
                ltxt = " ".join(str(w[4]) for w in rw_s).strip()
                if _CAPTION_STOP_RE.match(ltxt) or _FOOTNOTE_STOP_RE.match(ltxt) or _BANNER_STOP_RE.match(ltxt):
                    break
                phrases = _atomic_phrases_from_row(rw_s, tight_numeric=False)
                stops = sum(1 for w in rw_s if str(w[4]).strip(".,;:()").lower() in _PROSE_STOP_WORDS)
                if len(phrases) == 1 and (float(rw_s[-1][2]) - float(rw_s[0][0])) >= 0.72 * span_w and stops >= 3:
                    break
                ty1 = ry1 + 2.0
                prev_y1 = ry1
            internal_h: list[tuple[float, float, float]] = []
        else:
            ty1 = full_rules[-1][1][1]
            internal_h = [hr for _, hr in full_rules[mid_idx + 1 : -1]]

        if ty1 - ty0 < 16.0:
            continue

        cand_box: BBox = (tx0, ty0, tx1, ty1)
        if any(
            min(cand_box[2], eb[2]) > max(cand_box[0], eb[0])
            and min(cand_box[3], eb[3]) > max(cand_box[1], eb[1])
            and (
                (min(cand_box[2], eb[2]) - max(cand_box[0], eb[0]))
                * (min(cand_box[3], eb[3]) - max(cand_box[1], eb[1]))
            )
            >= 0.45 * max(1.0, (cand_box[2] - cand_box[0]) * (cand_box[3] - cand_box[1]))
            for eb in existing_bboxes
        ):
            continue

        tnode = _solve_booktabs_from_word_region(
            page_num,
            words,
            tx0,
            ty0,
            tx1,
            ty1,
            y_midrule=y_midrule,
            internal_h_rules=internal_h,
            cmidrules=[r for r in cmid_rules if ty0 <= r[1] <= y_midrule],
            seg_cols=seg_cols,
            p_height=p_height,
            source_backend="apex_booktabs",
            node_id=f"p{page_num}_tbl_abk_{idx_offset + len(out)}",
        )
        if tnode is not None:
            out.append(tnode)
    return out


# ---------------------------------------------------------------------------
# Stage 4: Zero-Copy 2D Affine Landscape Table Engine
# ---------------------------------------------------------------------------

def _extract_affine_rotated_tables(
    page_num: int,
    page_dict: dict[str, Any],
    words: Sequence[tuple[Any, ...]],
    h_rules: Sequence[tuple[float, float, float]],
    v_rules: Sequence[tuple[float, float, float]],
    shaded_rects: Sequence[BBox],
    p_width: float,
    p_height: float,
) -> list[TableNode]:
    """Rotate primitives in-memory (0 MB temp PDF) when >= 12 vertical text lines exist."""
    up_cnt = 0
    down_cnt = 0
    for blk in page_dict.get("blocks", ()):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", ()):
            d = ln.get("dir", (1.0, 0.0))
            if len(d) < 2:
                continue
            if abs(float(d[0])) < 0.25 and float(d[1]) < -0.75:
                up_cnt += 1
            elif abs(float(d[0])) < 0.25 and float(d[1]) > 0.75:
                down_cnt += 1
    if max(up_cnt, down_cnt) < 12:
        return []

    is_up = up_cnt >= down_cnt
    rot_page_w, rot_page_h = p_height, p_width

    def _rot_box(b: BBox) -> BBox:
        x0, y0, x1, y1 = b
        if is_up:
            # up_lines (dy < 0): bottom-to-top -> rotate 90 deg CW: x' = p_height - y, y' = x
            return (p_height - y1, x0, p_height - y0, x1)
        # down_lines (dy > 0): top-to-bottom -> rotate 90 deg CCW: x' = y, y' = p_width - x
        return (y0, p_width - x1, y1, p_width - x0)

    def _inv_box(b: BBox) -> BBox:
        rx0, ry0, rx1, ry1 = b
        if is_up:
            return (ry0, p_height - rx1, ry1, p_height - rx0)
        return (p_width - ry1, rx0, p_width - ry0, rx1)

    rot_words = [
        (*_rot_box((float(w[0]), float(w[1]), float(w[2]), float(w[3]))), w[4], *w[5:])
        for w in words
        if len(w) >= 5
    ]
    # Vertical lines on original page become horizontal rules in rotated space!
    rot_h_raw = [
        (min(_rot_box((vr[0], vr[1], vr[0], vr[2]))[0], _rot_box((vr[0], vr[1], vr[0], vr[2]))[2]),
         0.5 * (_rot_box((vr[0], vr[1], vr[0], vr[2]))[1] + _rot_box((vr[0], vr[1], vr[0], vr[2]))[3]),
         max(_rot_box((vr[0], vr[1], vr[0], vr[2]))[0], _rot_box((vr[0], vr[1], vr[0], vr[2]))[2]))
        for vr in v_rules
    ]
    rot_v_raw = [
        (0.5 * (_rot_box((hr[0], hr[1], hr[2], hr[1]))[0] + _rot_box((hr[0], hr[1], hr[2], hr[1]))[2]),
         min(_rot_box((hr[0], hr[1], hr[2], hr[1]))[1], _rot_box((hr[0], hr[1], hr[2], hr[1]))[3]),
         max(_rot_box((hr[0], hr[1], hr[2], hr[1]))[1], _rot_box((hr[0], hr[1], hr[2], hr[1]))[3]))
        for hr in h_rules
    ]
    rot_h_rules, rot_splits = _fuse_collinear_h_rules(rot_h_raw)
    rot_v_rules = _fuse_collinear_v_rules(rot_v_raw)
    rot_sh = [_rot_box(sr) for sr in shaded_rects]

    rot_tables = _solve_planar_grid_tables(page_num, rot_words, rot_h_rules, rot_v_rules, rot_page_w, rot_page_h)
    rot_tables.extend(_solve_shaded_tables_apex(page_num, rot_words, rot_h_rules, rot_sh, rot_page_w, rot_page_h, idx_offset=len(rot_tables)))
    rot_tables.extend(
        _solve_booktabs_from_h_stack(
            page_num,
            rot_words,
            rot_h_rules,
            rot_splits,
            rot_page_w,
            rot_page_h,
            [t.bbox for t in rot_tables if t.bbox is not None],
            idx_offset=len(rot_tables),
        )
    )

    out: list[TableNode] = []
    for rt in rot_tables:
        # Strip leading sparse chemical-scheme row above true header when >= 75% empty
        if len(rt.rows) >= 4:
            n_c = max((len(r) for r in rt.rows), default=0)
            while len(rt.rows) >= 4 and n_c >= 3:
                fill_0 = sum(1 for c in rt.rows[0] if str(c or "").strip()) / n_c
                fill_1 = sum(1 for c in rt.rows[1] if str(c or "").strip()) / n_c
                if fill_0 <= 0.25 and fill_1 >= 0.50:
                    rt.rows = rt.rows[1:]
                    rt.col_headers = list(rt.rows[0])
                    new_cells = []
                    for c in rt.cells or []:
                        if c.row > 0:
                            c.row -= 1
                            c.is_header = c.row < rt.header_rows
                            new_cells.append(c)
                    rt.cells = new_cells
                else:
                    break
        rt.source_backend = f"{rt.source_backend}_rotated"
        if rt.bbox is not None:
            rt.bbox = _inv_box(rt.bbox)
        for c in rt.cells or []:
            if c.bbox is not None:
                c.bbox = _inv_box(c.bbox)
        out.append(rt)
    return out


def _solve_booktabs_from_h_stack(
    page_num: int,
    words: Sequence[tuple[Any, ...]],
    h_rules: Sequence[tuple[float, float, float]],
    seg_splits: dict[int, list[tuple[float, float]]],
    p_width: float,
    p_height: float,
    existing_bboxes: Sequence[BBox],
    idx_offset: int = 0,
) -> list[TableNode]:
    return _solve_rule_banded_booktabs_tables(
        page_num, words, h_rules, seg_splits, p_width, p_height, existing_bboxes, idx_offset=idx_offset
    )


# ---------------------------------------------------------------------------
# Stage 5: Caption-Anchored Borderless Table Radar
# ---------------------------------------------------------------------------

def _widen_search_box_right(
    words: Sequence[tuple[Any, ...]],
    search_box: BBox,
    in_box_words: Sequence[tuple[Any, ...]],
    med_h: float,
    p_width: float,
) -> BBox:
    """Extend a caption-derived borderless search box rightward on evidence.

    Short captions above wide borderless tables used to clip the box at
    ~51% page width, silently dropping right-hand columns from the solver.
    Words beyond the box are admitted only when they form cell-like rows
    (few short phrases) that vertically align with rows inside the box;
    prose columns fail the cell-like test and never trigger widening.
    """
    sx0, sy0, sx1, sy1 = search_box
    tol = max(3.4, 0.52 * med_h)
    band = [
        w
        for w in words
        if len(w) >= 5
        and float(w[0]) > sx1 + 6.0
        and float(w[2]) <= p_width - 2.0
        and sy0 <= 0.5 * (float(w[1]) + float(w[3])) <= sy1
    ]
    if len(band) < 4:
        return search_box
    beyond_rows = _cluster_words_into_rows(band, tol)
    if len(beyond_rows) < 3:
        return search_box
    for rw in beyond_rows:
        phrases = _atomic_phrases_from_row(rw, tight_numeric=True)
        row_txt = " ".join(str(w[4]) for w in sorted(rw, key=lambda z: float(z[0])))
        if len(phrases) > 5 or len(row_txt) > 60:
            return search_box  # prose-like column; refuse to widen
    in_rows = _cluster_words_into_rows(list(in_box_words), tol)
    in_y = [(min(float(w[1]) for w in rw), max(float(w[3]) for w in rw)) for rw in in_rows]
    aligned = 0
    new_right = sx1
    for rw in beyond_rows:
        by0 = min(float(w[1]) for w in rw)
        by1 = max(float(w[3]) for w in rw)
        if any(max(by0, iy0) <= min(by1, iy1) for iy0, iy1 in in_y):
            aligned += 1
            new_right = max(new_right, max(float(w[2]) for w in rw))
    if aligned < 2 or new_right <= sx1 + 10.0:
        return search_box
    return (sx0, sy0, min(p_width - 4.0, new_right + 6.0), sy1)


def _rescue_borderless_caption_tables(
    page_num: int,
    page_dict: dict[str, Any],
    words: Sequence[tuple[Any, ...]],
    p_width: float,
    p_height: float,
    existing_bboxes: Sequence[BBox],
    idx_offset: int = 0,
) -> list[TableNode]:
    """Rescue purely borderless tables ONLY when a Table N caption has zero overlapping tables."""
    if not words or not page_dict:
        return []
    out: list[TableNode] = []
    for blk in page_dict.get("blocks", ()):
        if blk.get("type", 0) != 0:
            continue
        raw_lines = [
            " ".join(str(sp.get("text", "") or "") for sp in ln.get("spans", ())).strip()
            for ln in blk.get("lines", ())
        ]
        raw_lines = [ln for ln in raw_lines if ln]
        if not raw_lines:
            continue
        first_ln = raw_lines[0]
        btxt = " ".join(raw_lines).strip()
        is_cap = bool(
            re.match(r"^(?:Table|TABLE)\s+(?:[S]?\d+|[IVXLCDM]+)(?:\s*[\.:|—–-]|\s*$)", first_ln)
            or (
                re.match(r"^(?:Table|TABLE)\s+(?:[S]?\d+|[IVXLCDM]+)\s+[A-Z]", btxt)
                and not re.match(
                    r"^(?:Table|TABLE)\s+(?:[S]?\d+|[IVXLCDM]+)\s+"
                    r"(?:shows?|presents?|lists?|summarizes?|compares?|reports?|gives?|provides?|illustrates?|is|are|was|were)\b",
                    btxt,
                    re.IGNORECASE,
                )
            )
        )
        if not is_cap:
            continue
        bb = blk.get("bbox")
        if not bb or len(bb) < 4:
            continue
        bx0, by0, bx1, by1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
        sx0 = 0.0 if bx0 < 0.45 * p_width else max(0.0, bx0 - 20.0)
        sx1 = p_width if bx1 > 0.55 * p_width else min(p_width, max(bx1 + 20.0, 0.53 * p_width))
        if not (bx0 < 0.45 * p_width and bx1 > 0.55 * p_width):
            if bx1 <= 0.53 * p_width:
                sx1 = min(sx1, 0.51 * p_width)
            if bx0 >= 0.47 * p_width:
                sx0 = max(sx0, 0.49 * p_width)
        if any(
            min(sx1, eb[2]) > max(sx0, eb[0]) + 15.0
            and min(by1 + 110.0, eb[3]) > max(by0 - 110.0, eb[1]) + 15.0
            for eb in existing_bboxes
        ):
            continue
        search_box: BBox = (
            (sx0, max(12.0, by0 - 340.0), sx1, by0 + 2.0)
            if by1 >= 0.68 * p_height
            else (sx0, max(0.0, by1 - 2.0), sx1, min(p_height - 12.0, by1 + 340.0))
        )

        cand_ws = [
            w
            for w in words
            if len(w) >= 5
            and float(w[2]) >= search_box[0]
            and float(w[0]) <= search_box[2]
            and search_box[1] <= 0.5 * (float(w[1]) + float(w[3])) <= search_box[3]
        ]
        if len(cand_ws) < 8:
            continue
        med_h = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in cand_ws)
        # Evidence-driven widening: short captions over wide borderless tables
        # previously clipped the search box (dropping right-hand columns).
        widened = _widen_search_box_right(words, search_box, cand_ws, med_h, p_width)
        if widened[2] > search_box[2]:
            search_box = widened
            cand_ws = [
                w
                for w in words
                if len(w) >= 5
                and float(w[2]) >= search_box[0]
                and float(w[0]) <= search_box[2]
                and search_box[1] <= 0.5 * (float(w[1]) + float(w[3])) <= search_box[3]
            ]
            if len(cand_ws) < 8:
                continue
        wrows = _cluster_words_into_rows(cand_ws, max(3.4, 0.52 * med_h))
        if len(wrows) < 3:
            continue

        # Keep contiguous multi-column rows (preserving a leading single-phrase section/header row
        # like "Sex, n (%)" immediately above the first multi-column row!)
        table_wrows: list[list[Any]] = []
        pending_lead_row: list[Any] | None = None
        prev_y1: float | None = None
        for rw in wrows:
            ry0, ry1 = min(float(w[1]) for w in rw), max(float(w[3]) for w in rw)
            if prev_y1 is not None and (ry0 - prev_y1) > max(24.0, 2.6 * med_h):
                if len(table_wrows) >= 3:
                    break
                table_wrows = []
                pending_lead_row = None
            ltxt = " ".join(str(w[4]) for w in sorted(rw, key=lambda z: float(z[0]))).strip()
            if table_wrows and (_FOOTNOTE_STOP_RE.match(ltxt) or _CAPTION_STOP_RE.match(ltxt)):
                break
            phrases = _atomic_phrases_from_row(rw, tight_numeric=True)
            if len(phrases) >= 2:
                if not table_wrows and pending_lead_row is not None:
                    p_ry1 = max(float(w[3]) for w in pending_lead_row)
                    if 0.0 <= ry0 - p_ry1 <= max(20.0, 2.2 * med_h):
                        table_wrows.append(pending_lead_row)
                    pending_lead_row = None
                table_wrows.append(rw)
                prev_y1 = ry1
            elif not table_wrows:
                # Candidate leading header/section title row (e.g. "Sex, n (%)")
                if len(ltxt) <= 80 and not _CAPTION_STOP_RE.match(ltxt) and not _FOOTNOTE_STOP_RE.match(ltxt):
                    pending_lead_row = rw
                    prev_y1 = ry1
            elif len(table_wrows) >= 3:
                # Allow an internal single-phrase section subheader inside a multi-section borderless table
                # (e.g. "Type of follow-up, n (%)") if followed by more multi-column rows
                if len(ltxt) <= 75 and re.search(r"(?:,\s*n\s*\(%\)|:\s*$|\(%\)\s*$|n\s*=\s*\d+)", ltxt, re.IGNORECASE):
                    table_wrows.append(rw)
                    prev_y1 = ry1
                else:
                    break

        if len(table_wrows) < 3:
            continue
        ry_min = min(float(w[1]) for rw in table_wrows for w in rw)
        ry_max = max(float(w[3]) for rw in table_wrows for w in rw)
        tnode = _solve_booktabs_from_word_region(
            page_num,
            words,
            search_box[0],
            ry_min,
            search_box[2],
            ry_max,
            y_midrule=None,
            internal_h_rules=(),
            cmidrules=(),
            seg_cols=None,
            p_height=p_height,
            source_backend="apex_borderless",
            node_id=f"p{page_num}_tbl_aborderless_{idx_offset + len(out)}",
        )
        if tnode is not None:
            max_c = max((len(r) for r in tnode.rows), default=0)
            if max_c <= 3 and len(tnode.rows) >= 2:
                non_empty_cells = [str(c or "").strip() for r in tnode.rows for c in r if str(c or "").strip()]
                med_len = statistics.median(len(c) for c in non_empty_cells) if non_empty_cells else 0.0
                num_frac = (
                    sum(1 for c in non_empty_cells if re.search(r"\d", c)) / len(non_empty_cells)
                    if non_empty_cells
                    else 0.0
                )
                body_rows_b = tnode.rows[1:]
                prose_rows = sum(
                    1
                    for r in body_rows_b
                    if any(len(re.findall(r"[A-Za-z]{2,}", str(c or ""))) >= 6 for c in r)
                )
                if (med_len > 28.0 and num_frac < 0.15) or (
                    body_rows_b and prose_rows / len(body_rows_b) >= 0.35
                ):
                    continue
            out.append(tnode)
    return out


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------

def extract_apex_tables_for_page(
    page: Any,
    page_num: int,
    page_dict: dict[str, Any],
    words: Sequence[tuple[Any, ...]],
    p_width: float,
    p_height: float,
    thresholds: "PrimitiveThresholds | None" = None,
    *,
    observations: ObservationCapture | None = None,
) -> tuple[list[TableNode], bool]:
    """Run the 5-stage pure-PDF Apex table engine on ``page`` (0 neural RAM, 0 find_tables, 0 pdfplumber).

    ``thresholds`` overrides the primitive-detection constants (JGPS perturbs
    them on conservation-alarmed pages).
    """
    native_words = words
    h_rules, v_rules, shaded_rects, seg_splits = _extract_apex_primitives(page, thresholds=thresholds)

    tables: list[TableNode] = []
    # Stage 1A: Exact planar H+V grid
    tables.extend(_solve_planar_grid_tables(page_num, words, h_rules, v_rules, p_width, p_height, idx_offset=0))
    # Stage 1B: Shaded-header & zebra-body tessellation
    tables.extend(
        _solve_shaded_tables_apex(
            page_num, words, h_rules, shaded_rects, p_width, p_height, idx_offset=len(tables)
        )
    )
    # Stage 2 & 3: Rule-banded booktabs & open-bottom 1D-DP solver
    existing_boxes = [t.bbox for t in tables if t.bbox is not None]
    tables.extend(
        _solve_rule_banded_booktabs_tables(
            page_num, words, h_rules, seg_splits, p_width, p_height, existing_boxes, idx_offset=len(tables)
        )
    )
    # Stage 4: Zero-copy 2D affine landscape tables
    rot_tables = _extract_affine_rotated_tables(
        page_num, page_dict, words, h_rules, v_rules, shaded_rects, p_width, p_height
    )
    if rot_tables:
        rot_boxes = [rt.bbox for rt in rot_tables if rt.bbox is not None]
        tables = [
            t
            for t in tables
            if t.bbox is None
            or not any(
                min(t.bbox[2], rb[2]) > max(t.bbox[0], rb[0])
                and min(t.bbox[3], rb[3]) > max(t.bbox[1], rb[1])
                for rb in rot_boxes
            )
        ] + rot_tables

    # Stage 5: Caption-anchored borderless radar (only for un-tabled Table N captions)
    existing_boxes = [t.bbox for t in tables if t.bbox is not None]
    tables.extend(
        _rescue_borderless_caption_tables(
            page_num, page_dict, words, p_width, p_height, existing_boxes, idx_offset=len(tables)
        )
    )
    if observations is not None and tables:
        observations.retain(page_num, native_words)
    return tables, bool(rot_tables)


__all__ = ["extract_apex_tables_for_page"]
