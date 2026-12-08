"""Exact vector-tessellation & cohesive 2D morphological table solver + PDF-space defect auditor."""

from __future__ import annotations

import re
import statistics
from typing import Any, Sequence

from ..graph.model import BBox, TableCellNode, TableNode, union_bboxes
from .tables import (
    _cluster_words_into_rows,
    _phrases_from_word_row,
    _solve_column_intervals,
    consolidate_wrapped_table_rows,
    extract_header_and_body_spans,
    infer_multicolumn_headers,
    is_plausible_table,
    table_quality_score,
)

_CAPTION_STOP_RE = re.compile(
    r"^\s*(?:Table|Tab\.?|Figure|Fig\.?|Scheme|Chart)\s*(?:[SA]?\d+|[IVXLC]+)\b",
    re.IGNORECASE,
)
_FOOTNOTE_STOP_RE = re.compile(
    r"^(?:[a-f*†‡§¶]\s+[A-Za-z]|Notes?\s*:|Sources?\s*:|Abbreviations?\s*:)",
    re.IGNORECASE,
)
_PROSE_STOP_WORDS = frozenset(
    {
        "the", "and", "of", "in", "to", "for", "with", "that", "this", "is",
        "are", "was", "were", "by", "from", "as", "on", "at", "an", "which",
        "can", "be", "shown", "table", "figure", "fig", "respectively", "between",
    }
)
_EQ_TAG_RE = re.compile(r"^(?:\(\d+[a-z]?\)|\[\d+[a-z]?\])$", re.IGNORECASE)


def _cohesive_phrases_from_word_row(
    rw: Sequence[Any],
    gap_thr: float,
) -> list[tuple[float, float, str]]:
    """Group words on a row into phrases while keeping unclosed ``(...)``/``[...]`` cohesive."""
    base_phrases = _phrases_from_word_row(list(rw), gap_thr)
    if len(base_phrases) <= 1:
        return base_phrases
    med_h = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in rw)
    max_paren_gap = max(14.0, 2.5 * med_h)

    merged: list[tuple[float, float, str]] = [base_phrases[0]]
    for px0, px1, ptxt in base_phrases[1:]:
        lx0, lx1, ltxt = merged[-1]
        open_p = ltxt.count("(") - ltxt.count(")")
        open_b = ltxt.count("[") - ltxt.count("]")
        gap = px0 - lx1
        is_pm_join = ltxt.endswith(("±", "×")) or ptxt.startswith(("±", "×", ")"))
        if ((open_p > 0 or open_b > 0) and gap <= max_paren_gap) or (is_pm_join and gap <= max_paren_gap):
            merged[-1] = (lx0, max(lx1, px1), f"{ltxt} {ptxt}".strip())
        else:
            merged.append((px0, px1, ptxt))
    return merged


def _build_cells_from_grid(
    rows: list[list[str]],
    cell_bboxes: list[list[BBox]],
    cell_spans: dict[tuple[int, int], tuple[int, int]],
    header_rows: int,
    confidence: float,
    page_num: int,
) -> list[TableCellNode]:
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=0)
    covered: set[tuple[int, int]] = set()
    cells: list[TableCellNode] = []
    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            if (r_idx, c_idx) in covered:
                continue
            rs, cs = cell_spans.get((r_idx, c_idx), (1, 1))
            rs = max(1, min(rs, n_rows - r_idx))
            cs = max(1, min(cs, n_cols - c_idx))
            for rr in range(r_idx, r_idx + rs):
                for cc in range(c_idx, c_idx + cs):
                    if (rr, cc) != (r_idx, c_idx):
                        covered.add((rr, cc))
            txt = rows[r_idx][c_idx] if c_idx < len(rows[r_idx]) else ""
            box = (
                cell_bboxes[r_idx][c_idx]
                if r_idx < len(cell_bboxes) and c_idx < len(cell_bboxes[r_idx])
                else None
            )
            cells.append(
                TableCellNode(
                    row=r_idx,
                    col=c_idx,
                    text=txt,
                    bbox=box,
                    is_header=(r_idx < header_rows),
                    colspan=cs,
                    rowspan=rs,
                    confidence=confidence,
                    page=page_num,
                )
            )
    return cells


def audit_table_geometric_defects(
    table: TableNode,
    words: Sequence[tuple[Any, ...]],
) -> dict[str, Any]:
    """Audit a TableNode in PDF word-space for mid-word slicing, shattered parens, and equations."""
    rows = table.rows or []
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=0)
    if n_rows < 2 or n_cols < 2:
        return {
            "midword_slice_ratio": 0.0,
            "shattered_paren_pairs": 0,
            "is_display_equation": False,
            "empty_hdr_cols": 0,
            "word_conservation": 0.0,
            "reject": True,
            "reject_reason": "too_small",
        }

    # 1. Display-equation check (e.g. ["= 1/( R sh d )", "(1)"])
    is_display_eq = False
    if n_cols == 2:
        col1_vals = [str(r[1] or "").strip() for r in rows if len(r) > 1 and str(r[1] or "").strip()]
        r0_c0 = str(rows[0][0] or "").strip() if rows[0] else ""
        eq_tags = sum(1 for v in col1_vals if _EQ_TAG_RE.match(v))
        if (col1_vals and eq_tags / len(col1_vals) >= 0.45) or r0_c0.startswith("="):
            is_display_eq = True

    # 2. Shattered parentheses/brackets across adjacent cells in headers or body
    shattered_paren_pairs = 0
    for r in rows:
        for c in range(len(r) - 1):
            left = str(r[c] or "").strip()
            right = str(r[c + 1] or "").strip()
            if not left or not right:
                continue
            if (left.count("(") > left.count(")") and ")" in right) or (
                left.count("[") > left.count("]") and "]" in right
            ):
                shattered_paren_pairs += 1

    # 3. Empty header columns
    hdr_n = max(1, min(int(table.header_rows or 1), n_rows))
    empty_hdr_cols = sum(
        1
        for c_i in range(n_cols)
        if all(not (c_i < len(r) and str(r[c_i] or "").strip()) for r in rows[:hdr_n])
    )

    # 4. Mid-word slice check against native PDF words inside table.bbox
    midword_hits = 0
    adj_pairs = 0
    native_vocab: set[str] = set()
    tb = table.bbox
    inside_words: list[tuple[float, float, float, float, str]] = []
    if words and tb is not None:
        bx0, by0, bx1, by1 = tb
        for w in words:
            if len(w) < 5:
                continue
            wx0, wy0, wx1, wy1, wtxt = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip()
            if not wtxt:
                continue
            wcx, wcy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
            if bx0 - 3.0 <= wcx <= bx1 + 3.0 and by0 - 3.0 <= wcy <= by1 + 3.0:
                inside_words.append((wx0, wy0, wx1, wy1, wtxt))
                for tok in re.findall(r"[A-Za-z]{4,}", wtxt.lower()):
                    native_vocab.add(tok)

    if native_vocab:
        for r in rows:
            for c in range(len(r) - 1):
                left = str(r[c] or "").strip()
                right = str(r[c + 1] or "").strip()
                if not left or not right:
                    continue
                adj_pairs += 1
                # Check both cell ends AND line-by-line splits (catches multi-line pdfplumber-text slices)
                left_lines = [ln.strip() for ln in left.splitlines() if ln.strip()] or [left]
                right_lines = [ln.strip() for ln in right.splitlines() if ln.strip()] or [right]
                found_slice = False
                for ll, rl in zip(left_lines, right_lines):
                    m_l = re.search(r"([A-Za-z]{2,})$", ll)
                    m_r = re.match(r"^([A-Za-z]{2,})", rl)
                    if m_l and m_r:
                        joined = (m_l.group(1) + m_r.group(1)).lower()
                        if joined in native_vocab and m_l.group(1).lower() not in native_vocab:
                            found_slice = True
                            break
                if not found_slice and "text" in str(getattr(table, "source_backend", "") or "").lower():
                    l_toks = [t for t in re.findall(r"[A-Za-z]{3,}", left) if t.lower() not in native_vocab]
                    r_toks = [t for t in re.findall(r"[A-Za-z]{1,}", right)]
                    for lt in l_toks[:8]:
                        for rt in r_toks[:8]:
                            if (lt + rt).lower() in native_vocab:
                                found_slice = True
                                break
                        if found_slice:
                            break
                if found_slice:
                    midword_hits += 1

    midword_ratio = midword_hits / max(1, adj_pairs)

    # 5. Native word conservation
    word_cons = 1.0
    if inside_words:
        tokens = [
            t
            for _, _, _, _, wt in inside_words
            for tok in wt.lower().split()
            if (t := tok.strip(".,;:!?()[]{}"))
        ]
        if tokens:
            row_text = " ".join(str(c or "").lower() for r in rows for c in r)
            word_cons = sum(1 for t in tokens if t in row_text) / len(tokens)

    reject = False
    reject_reason = ""
    if is_display_eq:
        reject = True
        reject_reason = "display_equation"
    elif midword_hits >= 2 and midword_ratio >= 0.12:
        reject = True
        reject_reason = "midword_sliced_prose"

    return {
        "midword_slice_ratio": round(midword_ratio, 4),
        "shattered_paren_pairs": shattered_paren_pairs,
        "is_display_equation": is_display_eq,
        "empty_hdr_cols": empty_hdr_cols,
        "word_conservation": round(word_cons, 4),
        "reject": reject,
        "reject_reason": reject_reason,
    }


def extract_shaded_tessellation_tables(
    page: Any,
    page_num: int,
    words: Sequence[tuple[Any, ...]],
    h_rules: Sequence[tuple[float, float, float]],
    shaded_rects: Sequence[BBox],
    p_width: float,
    p_height: float,
) -> list[TableNode]:
    """Reconstruct tables whose headers are tiled shaded rectangles (ACS/MDPI/Elsevier)."""
    if len(shaded_rects) < 2 or not words:
        return []

    # Group shaded rects into horizontal bands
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

    # Keep bands with >=2 adjacent/tiled rects spanning >= 0.25 * p_width
    valid_bands: list[list[BBox]] = []
    for bd in bands:
        bd_s = sorted(bd, key=lambda b: b[0])
        if len(bd_s) < 2:
            continue
        ub = union_bboxes(bd_s)
        if ub is None or (ub[2] - ub[0]) < 0.25 * p_width:
            continue
        # Check tiling continuity (rects touch or have <= 8pt gap)
        if all(bd_s[k + 1][0] - bd_s[k][2] <= 8.0 for k in range(len(bd_s) - 1)):
            valid_bands.append(bd_s)

    if not valid_bands:
        return []

    # Group vertically contiguous shaded bands into header tessellations
    # (Skip alternating zebra body rows by only merging bands separated by <= 4pt,
    #  or keep only the top 1-3 header bands of each table)
    tessellations: list[list[list[BBox]]] = []
    for bd in sorted(valid_bands, key=lambda b: b[0][1]):
        if not tessellations:
            tessellations.append([bd])
            continue
        prev_last = tessellations[-1][-1]
        prev_y1 = max(b[3] for b in prev_last)
        cur_y0 = min(b[1] for b in bd)
        prev_x0 = min(b[0] for b in prev_last)
        prev_x1 = max(b[2] for b in prev_last)
        cur_x0 = min(b[0] for b in bd)
        cur_x1 = max(b[2] for b in bd)
        if 0.0 <= cur_y0 - prev_y1 <= 4.5 and abs(cur_x0 - prev_x0) <= 20.0 and abs(cur_x1 - prev_x1) <= 20.0:
            tessellations[-1].append(bd)
        elif cur_y0 - prev_y1 > 60.0 or abs(cur_x0 - prev_x0) > 30.0:
            tessellations.append([bd])

    out: list[TableNode] = []
    for t_idx, header_bands in enumerate(tessellations):
        # Cap header bands at 3 (if zebra-striped table, top bands are header)
        header_bands = header_bands[:3]
        tx0 = min(b[0] for bd in header_bands for b in bd)
        ty0 = min(b[1] for bd in header_bands for b in bd)
        tx1 = max(b[2] for bd in header_bands for b in bd)
        hdr_y1 = max(b[3] for bd in header_bands for b in bd)

        # Leaf column x-intervals from the lowest header band's rect edges
        leaf_rects = sorted(header_bands[-1], key=lambda b: b[0])
        col_intervals: list[list[float]] = [[b[0], b[2]] for b in leaf_rects]
        n_cols = len(col_intervals)
        if n_cols < 2:
            continue

        # Collect body words below hdr_y1 until footnote, caption, prose stopper, or large gap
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
        row_tol = max(3.5, 0.55 * med_h)
        gap_thr = max(3.4, 0.42 * med_h)
        below_rows = _cluster_words_into_rows(below_ws, row_tol)

        # Find bottom boundary (respect explicit bottom horizontal rule & journal section banners)
        span_w = max(1.0, tx1 - tx0)
        raw_bot_ys = sorted(
            hr[1]
            for hr in h_rules
            if hr[1] > hdr_y1 + 10.0
            and (hr[2] - hr[0]) >= 0.65 * span_w
            and min(hr[2], tx1 + 18.0) - max(hr[0], tx0 - 18.0) >= 0.60 * span_w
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

        body_word_rows: list[list[Any]] = []
        prev_y1 = hdr_y1
        for brw in below_rows:
            br_s = sorted(brw, key=lambda w: float(w[0]))
            ry0 = min(float(w[1]) for w in br_s)
            ry1 = max(float(w[3]) for w in br_s)
            if y_bottom_rule is not None and 0.5 * (ry0 + ry1) > y_bottom_rule + 1.5:
                break
            if (ry0 - prev_y1) > max(26.0, 2.8 * med_h):
                break
            line_txt = " ".join(str(w[4]) for w in br_s).strip()
            if (
                _CAPTION_STOP_RE.match(line_txt)
                or _FOOTNOTE_STOP_RE.match(line_txt)
                or re.match(
                    r"^(?:[\u25A0\u25AA■▪]\s*)?(?:ASSOCIATED\s+CONTENT|SUPPORTING\s+INFORMATION|AUTHOR\s+INFORMATION|REFERENCES|ACKNOWLEDGMENTS?)\b",
                    line_txt,
                    re.IGNORECASE,
                )
            ):
                break
            phrases = _cohesive_phrases_from_word_row(br_s, gap_thr)
            line_w = float(br_s[-1][2]) - float(br_s[0][0])
            stop_hits = sum(1 for w in br_s if str(w[4]).strip(".,;:()").lower() in _PROSE_STOP_WORDS)
            if len(phrases) == 1 and line_w >= 0.72 * span_w and stop_hits >= 2:
                break
            body_word_rows.append(br_s)
            prev_y1 = ry1

        if not body_word_rows:
            continue

        ty1 = max(float(w[3]) for rw in body_word_rows for w in rw) + 2.0
        table_bbox: BBox = (tx0, ty0, tx1, ty1)

        # Build header rows using exact shaded rectangle geometry
        grid: list[list[str]] = []
        cell_bboxes: list[list[BBox]] = []
        span_map: dict[tuple[int, int], tuple[int, int]] = {}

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
                row_cells[c_start] = cell_txt
                row_boxes[c_start] = rect
                if c_end > c_start:
                    span_map[(b_idx, c_start)] = (1, c_end - c_start + 1)
            grid.append(row_cells)
            cell_bboxes.append(row_boxes)

        # Snap body rows into leaf column intervals
        for br_s in body_word_rows:
            ry0 = min(float(w[1]) for w in br_s)
            ry1 = max(float(w[3]) for w in br_s)
            row_cells = [""] * n_cols
            row_boxes = [(col_intervals[c][0], ry0, col_intervals[c][1], ry1) for c in range(n_cols)]
            cell_bounds: list[tuple[float, float] | None] = [None] * n_cols
            for px0, px1, ptxt in _cohesive_phrases_from_word_row(br_s, gap_thr):
                pcx = 0.5 * (px0 + px1)
                cidx = min(
                    range(n_cols),
                    key=lambda k: (
                        0.0
                        if col_intervals[k][0] <= pcx <= col_intervals[k][1]
                        else min(abs(pcx - col_intervals[k][0]), abs(pcx - col_intervals[k][1]))
                    ),
                )
                row_cells[cidx] = f"{row_cells[cidx]} {ptxt}".strip() if row_cells[cidx] else ptxt
                pb = cell_bounds[cidx]
                cell_bounds[cidx] = (px0, px1) if pb is None else (min(pb[0], px0), max(pb[1], px1))
            for k, wb in enumerate(cell_bounds):
                if wb is not None:
                    row_boxes[k] = (wb[0], ry0, wb[1], ry1)
            if any(row_cells):
                grid.append(row_cells)
                cell_bboxes.append(row_boxes)

        if len(grid) < 2:
            continue

        hdr_count = len(header_bands)
        rule_ys = [hr[1] for hr in h_rules if ty0 <= hr[1] <= ty1 and (hr[2] - hr[0]) >= 0.4 * span_w]
        if n_cols >= 3 and len(grid) > hdr_count + 1:
            grid, cell_bboxes = consolidate_wrapped_table_rows(
                grid,
                cell_bboxes,
                header_rows=hdr_count,
                med_h=med_h,
                rule_ys=rule_ys,
            )

        hdr_rows, col_headers, clean_rows = infer_multicolumn_headers(
            grid, header_row_count=min(hdr_count, len(grid)), span_map=span_map
        )
        if not is_plausible_table(
            clean_rows,
            source_backend="vector_tessellation",
            page_num=page_num,
            bbox=table_bbox,
            page_height=p_height,
        ):
            continue

        cell_spans = extract_header_and_body_spans(
            clean_rows,
            header_row_count=hdr_rows,
            explicit_spans=span_map,
        )
        conf = max(0.05, table_quality_score(clean_rows))
        cells = _build_cells_from_grid(clean_rows, cell_bboxes, cell_spans, hdr_rows, conf, page_num)
        tnode = TableNode(
            node_id=f"p{page_num}_tbl_vtess_{t_idx}",
            page=page_num,
            rows=clean_rows,
            bbox=table_bbox,
            cells=cells,
            source_backend="vector_tessellation",
            confidence=conf,
            header_rows=hdr_rows,
            col_headers=col_headers,
        )
        audit = audit_table_geometric_defects(tnode, words)
        if not audit["reject"]:
            out.append(tnode)
    return out


def solve_cohesive_table_grid(
    page: Any,
    page_num: int,
    clip_bbox: BBox,
    words: Sequence[tuple[Any, ...]],
    h_rules: Sequence[tuple[float, float, float]],
    v_rules: Sequence[tuple[float, float, float]],
    p_width: float,
    p_height: float,
    *,
    idx_tag: int = 0,
) -> TableNode | None:
    """Reconstruct a cohesive table inside ``clip_bbox`` using parenthetical-safe phrases and X-projection."""
    cx0, cy0, cx1, cy1 = clip_bbox
    region_words = [
        w
        for w in words
        if len(w) >= 5
        and float(w[2]) >= cx0 - 2.0
        and float(w[0]) <= cx1 + 2.0
        and cy0 - 2.0 <= 0.5 * (float(w[1]) + float(w[3])) <= cy1 + 2.0
    ]
    if len(region_words) < 6:
        return None

    med_h = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in region_words)
    row_tol = max(3.6, 0.55 * med_h)
    gap_thr = max(3.4, 0.42 * med_h)
    word_rows = _cluster_words_into_rows(region_words, row_tol)
    if len(word_rows) < 2:
        return None

    phrase_rows = [_cohesive_phrases_from_word_row(rw, gap_thr) for rw in word_rows]
    # Trim trailing prose/footnote rows
    span_w = max(1.0, cx1 - cx0)
    trimmed_word_rows: list[list[Any]] = []
    trimmed_phrase_rows: list[list[tuple[float, float, str]]] = []
    for rw, pr in zip(word_rows, phrase_rows):
        line_txt = " ".join(str(w[4]) for w in sorted(rw, key=lambda w: float(w[0]))).strip()
        if trimmed_word_rows and (_FOOTNOTE_STOP_RE.match(line_txt) or _CAPTION_STOP_RE.match(line_txt)):
            break
        toks = line_txt.split()
        stops = sum(1 for tok in toks if tok.strip(".,;:()").lower() in _PROSE_STOP_WORDS)
        has_num = any(ch.isdigit() for ch in line_txt)
        if len(trimmed_word_rows) >= 2 and (
            (len(pr) == 1 and (pr[0][1] - pr[0][0]) >= 0.72 * span_w and stops >= 3)
            or (len(toks) >= 8 and stops >= 3 and not has_num)
        ):
            break
        trimmed_word_rows.append(rw)
        trimmed_phrase_rows.append(pr)

    if len(trimmed_phrase_rows) < 2:
        return None

    # Use cohesive phrases from body + leaf header to solve columns cleanly
    col_intervals = _solve_column_intervals(trimmed_phrase_rows, min_gap=2.0)
    n_cols = len(col_intervals)
    if n_cols < 2:
        return None

    grid: list[list[str]] = []
    cell_bboxes: list[list[BBox]] = []
    for rw, pr in zip(trimmed_word_rows, trimmed_phrase_rows):
        ry0 = min(float(w[1]) for w in rw)
        ry1 = max(float(w[3]) for w in rw)
        row_cells = [""] * n_cols
        row_boxes: list[BBox] = [(col_intervals[c][0], ry0, col_intervals[c][1], ry1) for c in range(n_cols)]
        bounds: list[tuple[float, float] | None] = [None] * n_cols
        for px0, px1, ptxt in pr:
            pcx = 0.5 * (px0 + px1)
            cidx = min(
                range(n_cols),
                key=lambda k: (
                    0.0
                    if col_intervals[k][0] <= pcx <= col_intervals[k][1]
                    else min(abs(pcx - col_intervals[k][0]), abs(pcx - col_intervals[k][1]))
                ),
            )
            row_cells[cidx] = f"{row_cells[cidx]} {ptxt}".strip() if row_cells[cidx] else ptxt
            pb = bounds[cidx]
            bounds[cidx] = (px0, px1) if pb is None else (min(pb[0], px0), max(pb[1], px1))
        for k, wb in enumerate(bounds):
            if wb is not None:
                row_boxes[k] = (wb[0], ry0, wb[1], ry1)
        if any(row_cells):
            grid.append(row_cells)
            cell_bboxes.append(row_boxes)

    if len(grid) < 2:
        return None

    local_h = [hr[1] for hr in h_rules if cy0 <= hr[1] <= cy1 and (hr[2] - hr[0]) >= 0.4 * span_w]
    if n_cols >= 3 and len(grid) > 2:
        grid, cell_bboxes = consolidate_wrapped_table_rows(
            grid, cell_bboxes, header_rows=1, med_h=med_h, rule_ys=local_h
        )
    if len(grid) < 2:
        return None

    hdr_rows, col_headers, clean_rows = infer_multicolumn_headers(grid)
    tbbox: BBox = (
        min(b[0] for r in cell_bboxes for b in r),
        min(b[1] for r in cell_bboxes for b in r),
        max(b[2] for r in cell_bboxes for b in r),
        max(b[3] for r in cell_bboxes for b in r),
    )
    if not is_plausible_table(
        clean_rows,
        source_backend="vector_grid_solver",
        page_num=page_num,
        bbox=tbbox,
        page_height=p_height,
    ):
        return None

    cell_spans = extract_header_and_body_spans(clean_rows, header_row_count=hdr_rows)
    conf = max(0.05, table_quality_score(clean_rows))
    cells = _build_cells_from_grid(clean_rows, cell_bboxes, cell_spans, hdr_rows, conf, page_num)
    tnode = TableNode(
        node_id=f"p{page_num}_tbl_vgrid_{idx_tag}",
        page=page_num,
        rows=clean_rows,
        bbox=tbbox,
        cells=cells,
        source_backend="vector_grid_solver",
        confidence=conf,
        header_rows=hdr_rows,
        col_headers=col_headers,
    )
    audit = audit_table_geometric_defects(tnode, words)
    return None if audit["reject"] else tnode


__all__ = [
    "audit_table_geometric_defects",
    "extract_shaded_tessellation_tables",
    "solve_cohesive_table_grid",
]
