"""True recursive XY-Cut reading-order engine and cross-gutter block splitting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .typography import LineData, TextBlock, build_line_data, make_text_block

if TYPE_CHECKING:
    from ..backends.base import BBox
else:
    BBox = tuple[float, float, float, float]

_EQ_NUM_ONLY_RE = re.compile(r"^\(\d+(?:\.\d+)*\)$")


@dataclass
class LayoutItem:
    """Positioned layout unit (text block or table) participating in reading-order XY-cut."""

    kind: str  # "text" | "table"
    bbox: BBox
    line_count: int
    payload: Any
    column: int | None = None
    is_float: bool = False


_FLOAT_LABEL_RE = re.compile(
    r"^\s*(?:(Table|Tab\.)|(Figure|Fig\.?))\s+(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)


def _item_text(item: LayoutItem) -> str:
    payload = item.payload
    if payload is None:
        return ""
    if item.kind == "table":
        tbl = getattr(payload, "table", None) or payload
        cap = getattr(tbl, "caption", None) or ""
        txt = getattr(payload, "text", None) or ""
        return f"{cap}\n{txt}".strip()
    return str(getattr(payload, "text", "") or "")


def _extract_float_label(item: LayoutItem) -> tuple[str, str] | None:
    txt = _item_text(item)
    if not txt:
        return None
    m = _FLOAT_LABEL_RE.match(txt)
    if not m:
        return None
    kind = "table" if m.group(1) else "fig"
    return (kind, m.group(3))


def _is_premask_candidate_float(
    item: LayoutItem,
    region_width: float,
    mid_x: float,
) -> bool:
    if not (item.is_float or item.kind == "table"):
        return False
    payload_kind = getattr(item.payload, "kind", None)
    if payload_kind == "heading":
        return False
    x0, _, x1, _ = item.bbox
    return (x1 - x0) > 0.55 * region_width or (x0 < mid_x - 4.0 and x1 > mid_x + 4.0)


def _item_sort_key(item: LayoutItem) -> tuple[float, float]:
    return (item.bbox[1], item.bbox[0])


def _merge_x_intervals(
    items: list[LayoutItem],
    min_gap: float,
) -> list[tuple[float, float, list[LayoutItem]]]:
    """Partition ``items`` into maximal disjoint horizontal strips separated by ``>= min_gap``."""
    sorted_items = sorted(items, key=lambda it: (it.bbox[0], it.bbox[2]))
    strips: list[list[Any]] = []
    for it in sorted_items:
        x0, _, x1, _ = it.bbox
        if not strips or x0 - strips[-1][1] >= min_gap:
            strips.append([x0, x1, [it]])
        else:
            strips[-1][1] = max(strips[-1][1], x1)
            strips[-1][2].append(it)
    return [(s[0], s[1], s[2]) for s in strips]


def _strips_have_vertical_overlap(strips: list[list[LayoutItem]]) -> bool:
    """Return True if every adjacent pair of strips overlaps vertically."""
    if len(strips) < 2:
        return False
    y_ranges = [
        (min(it.bbox[1] for it in strip), max(it.bbox[3] for it in strip))
        for strip in strips
    ]
    for idx in range(len(y_ranges) - 1):
        y0_a, y1_a = y_ranges[idx]
        y0_b, y1_b = y_ranges[idx + 1]
        if max(y0_a, y0_b) >= min(y1_a, y1_b):
            return False
    return True


def _strips_have_meaningful_content(strips: list[list[LayoutItem]]) -> bool:
    """Reject accidental 1-line side-by-side fragments while accepting real multi-column bands."""
    k = len(strips)
    if k < 2:
        return False
    counts = [len(s) for s in strips]
    line_totals = [sum(it.line_count for it in s) for s in strips]
    has_table = [any(it.kind == "table" for it in s) for s in strips]

    # Primary check: every strip has >= 2 items or >= 3 lines.
    if all(c >= 2 or ln >= 3 for c, ln in zip(counts, line_totals)):
        return True

    # Secondary check for clean aligned column bands (e.g., 3-column or asymmetric column ends):
    # every strip has at least 1 item and at least 2 lines (or a table), OR k >= 3 with substantial
    # multi-item/multi-line content across the band.
    if all(c >= 1 and (ln >= 2 or tbl) for c, ln, tbl in zip(counts, line_totals, has_table)):
        if any(c >= 2 or ln >= 3 for c, ln in zip(counts, line_totals)) or k >= 3:
            return True

    if k >= 3 and all(c >= 1 for c in counts):
        y_ranges = [
            (min(it.bbox[1] for it in s), max(it.bbox[3] for it in s))
            for s in strips
        ]
        # Allow 3+ clearly vertically aligned strips when at least two strips have >= 2 lines/items.
        rich_strips = sum(1 for c, ln in zip(counts, line_totals) if c >= 2 or ln >= 2)
        if rich_strips >= 2:
            heights = [max(1.0, y1 - y0) for y0, y1 in y_ranges]
            aligned = all(
                (min(y_ranges[i][1], y_ranges[i + 1][1]) - max(y_ranges[i][0], y_ranges[i + 1][0]))
                >= 0.4 * min(heights[i], heights[i + 1])
                for i in range(k - 1)
            )
            if aligned:
                return True
    return False


def _find_valid_x_strips(
    band: list[LayoutItem],
    region_width: float,
    *,
    min_gap_px: float = 10.0,
    min_gap_ratio: float = 0.015,
) -> list[list[LayoutItem]] | None:
    """Return ``k >= 2`` column strips if ``band`` splits cleanly along vertical whitespace gaps."""
    if len(band) < 2:
        return None
    min_gap = max(min_gap_px, min_gap_ratio * region_width)
    merged = _merge_x_intervals(band, min_gap)
    if len(merged) < 2:
        return None
    strips = [s[2] for s in merged]
    if not _strips_have_vertical_overlap(strips):
        return None
    if not _strips_have_meaningful_content(strips):
        return None
    return strips


def _is_spanning_item(
    item: LayoutItem,
    all_items: list[LayoutItem],
    region_width: float,
    min_gap: float,
) -> bool:
    """Return True if ``item`` is a full-width banner rather than a wide column beside a sidebar."""
    x0, y0, x1, y1 = item.bbox
    if (x1 - x0) <= 0.62 * region_width:
        return False

    # If another item overlaps vertically and sits in a horizontally disjoint strip,
    # this wide item is actually the main column of an asymmetric sidebar layout.
    for other in all_items:
        if other is item:
            continue
        ox0, oy0, ox1, oy1 = other.bbox
        if max(y0, oy0) < min(y1, oy1):
            if ox1 <= x0 - min_gap or ox0 >= x1 + min_gap:
                return False
    return True


def _merge_y_clusters(items: list[LayoutItem]) -> list[list[LayoutItem]]:
    """Group items into contiguous vertical bands separated by horizontal whitespace."""
    sorted_items = sorted(items, key=_item_sort_key)
    clusters: list[list[Any]] = []
    for it in sorted_items:
        _, y0, _, y1 = it.bbox
        if not clusters or y0 > clusters[-1][1]:
            clusters.append([y0, y1, [it]])
        else:
            clusters[-1][1] = max(clusters[-1][1], y1)
            clusters[-1][2].append(it)
    return [c[2] for c in clusters]


def _xycut_recursive(
    items: list[LayoutItem],
    page_width: float,
    depth: int,
    max_depth: int,
    assign_columns: bool,
    *,
    min_gap_px: float = 10.0,
    min_gap_ratio: float = 0.015,
) -> tuple[list[LayoutItem], int]:
    if not items:
        return [], 1
    if len(items) == 1 or depth >= max_depth:
        return sorted(items, key=_item_sort_key), 1

    min_x = min(it.bbox[0] for it in items)
    max_x = max(it.bbox[2] for it in items)
    mid_x = 0.5 * (min_x + max_x)
    min_region_w = page_width * 0.5 if depth == 0 else page_width * 0.2
    region_width = max(max_x - min_x, min_region_w, 1.0)
    min_gap = max(min_gap_px, min_gap_ratio * region_width)

    # Step 1: Split around full-width spanning elements (banners, titles, wide tables).
    def _is_banner(it: LayoutItem) -> bool:
        if _is_spanning_item(it, items, region_width, min_gap):
            return True
        if depth == 0 and it.bbox[0] < mid_x - 4.0 and it.bbox[2] > mid_x + 4.0:
            y1 = it.bbox[3]
            for other in items:
                if other is it:
                    continue
                ox0, oy0, ox1, oy1 = other.bbox
                if max(it.bbox[1], oy0) < min(y1, oy1):
                    if ox1 <= it.bbox[0] - min_gap or ox0 >= it.bbox[2] + min_gap:
                        return False
            below_left = any(
                other.bbox[1] >= y1 - 1.0 and 0.5 * (other.bbox[0] + other.bbox[2]) < mid_x - 10.0
                for other in items
                if other is not it
            )
            below_right = any(
                other.bbox[1] >= y1 - 1.0 and 0.5 * (other.bbox[0] + other.bbox[2]) > mid_x + 10.0
                for other in items
                if other is not it
            )
            if below_left and below_right:
                return True
        return False

    spanning = sorted(
        (it for it in items if _is_banner(it)),
        key=_item_sort_key,
    )
    if spanning and len(spanning) < len(items):
        spanning_ids = {id(it) for it in spanning}
        narrow = [it for it in items if id(it) not in spanning_ids]
        bands: list[list[LayoutItem]] = [[] for _ in range(len(spanning) + 1)]
        for it in narrow:
            it_mid_y = (it.bbox[1] + it.bbox[3]) / 2.0
            band_idx = len(spanning)
            for s_idx, sp in enumerate(spanning):
                sp_mid_y = (sp.bbox[1] + sp.bbox[3]) / 2.0
                if it_mid_y < sp_mid_y:
                    band_idx = s_idx
                    break
            bands[band_idx].append(it)

        ordered: list[LayoutItem] = []
        max_cols = 1
        for idx, band in enumerate(bands):
            if band:
                band_ordered, band_cols = _xycut_recursive(
                    band,
                    page_width,
                    depth + 1,
                    max_depth,
                    assign_columns=assign_columns,
                    min_gap_px=min_gap_px,
                    min_gap_ratio=min_gap_ratio,
                )
                ordered.extend(band_ordered)
                max_cols = max(max_cols, band_cols)
            if idx < len(spanning):
                ordered.append(spanning[idx])
        return ordered, max_cols

    # Step 2: Try X-projection vertical cuts on the current band.
    strips = _find_valid_x_strips(
        items,
        region_width,
        min_gap_px=min_gap_px,
        min_gap_ratio=min_gap_ratio,
    )
    if strips is not None:
        ordered = []
        max_cols = len(strips)
        for strip_idx, strip in enumerate(strips):
            col_num = strip_idx + 1
            sub_ordered, sub_cols = _xycut_recursive(
                strip,
                page_width,
                depth + 1,
                max_depth,
                assign_columns=False,
                min_gap_px=min_gap_px,
                min_gap_ratio=min_gap_ratio,
            )
            if assign_columns:
                for it in sub_ordered:
                    if it.column is None:
                        it.column = col_num
            ordered.extend(sub_ordered)
            max_cols = max(max_cols, sub_cols)
        return ordered, max_cols

    # Step 3: No direct X-cut — try horizontal Y-projection cuts to isolate short bridging
    # headers/captions from multi-column sub-bands below or above them.
    y_clusters = _merge_y_clusters(items)
    if len(y_clusters) >= 2:
        ordered = []
        max_cols = 1
        idx = 0
        n_clusters = len(y_clusters)
        while idx < n_clusters:
            best_end: int | None = None
            combined: list[LayoutItem] = []
            for end in range(idx, n_clusters):
                combined.extend(y_clusters[end])
                if (
                    _find_valid_x_strips(
                        combined,
                        region_width,
                        min_gap_px=min_gap_px,
                        min_gap_ratio=min_gap_ratio,
                    )
                    is not None
                ):
                    best_end = end
            if best_end is not None:
                group_items = [it for c in y_clusters[idx : best_end + 1] for it in c]
                sub_ordered, sub_cols = _xycut_recursive(
                    group_items,
                    page_width,
                    depth + 1,
                    max_depth,
                    assign_columns=assign_columns,
                    min_gap_px=min_gap_px,
                    min_gap_ratio=min_gap_ratio,
                )
                ordered.extend(sub_ordered)
                max_cols = max(max_cols, sub_cols)
                idx = best_end + 1
            else:
                ordered.extend(sorted(y_clusters[idx], key=_item_sort_key))
                idx += 1
        return ordered, max_cols

    return sorted(items, key=_item_sort_key), 1


def _reinsert_premasked_floats(
    body_ordered: list[LayoutItem],
    floats: list[LayoutItem],
) -> list[LayoutItem]:
    """Re-insert pre-masked spanning floats at citation-anchored or column-preserving positions."""
    if not floats:
        return body_ordered
    if not body_ordered:
        return sorted(floats, key=_item_sort_key)

    ordered = list(body_ordered)
    sorted_floats = sorted(floats, key=_item_sort_key)

    # Group adjacent float captions with their table/image so they move together.
    groups: list[list[LayoutItem]] = []
    for fl in sorted_floats:
        if groups:
            prev = groups[-1][-1]
            same_or_adj = (fl.bbox[1] - prev.bbox[3]) <= 28.0 and (
                prev.kind == "table" or fl.kind == "table"
            )
            if same_or_adj:
                groups[-1].append(fl)
                continue
        groups.append([fl])

    body_texts = [_item_text(it) for it in ordered]
    body_min_y = min(it.bbox[1] for it in ordered)
    body_max_y = max(it.bbox[3] for it in ordered)
    col1_end = max(
        (idx for idx, it in enumerate(ordered) if it.column == 1),
        default=-1,
    )
    first_col_start = next(
        (idx for idx, it in enumerate(ordered) if it.column is not None),
        0,
    )

    # Track insertions via offset so earlier insertions don't shift later target indices.
    insert_buckets: dict[int, list[LayoutItem]] = {}

    for grp in groups:
        grp_min_y = min(it.bbox[1] for it in grp)
        grp_max_y = max(it.bbox[3] for it in grp)
        grp_mid_y = 0.5 * (grp_min_y + grp_max_y)

        label = next((_extract_float_label(it) for it in grp if _extract_float_label(it)), None)
        cite_idx: int | None = None
        if label is not None:
            kind, num = label
            pat = (
                re.compile(rf"\b(?:Table|Tab\.)\s+{re.escape(num)}\b", re.IGNORECASE)
                if kind == "table"
                else re.compile(rf"\b(?:Figure|Fig\.?)\s+{re.escape(num)}\b", re.IGNORECASE)
            )
            for idx, txt in enumerate(body_texts):
                if pat.search(txt):
                    cite_idx = idx
                    break

        if cite_idx is not None:
            slot = cite_idx + 1
        elif grp_max_y <= body_min_y + 4.0:
            slot = first_col_start
        elif grp_min_y >= body_max_y - 4.0:
            slot = len(ordered)
        elif col1_end >= 0 and grp_mid_y <= 0.5 * (body_min_y + body_max_y):
            slot = col1_end + 1
        else:
            slot = len(ordered)

        insert_buckets.setdefault(slot, []).extend(grp)

    out: list[LayoutItem] = []
    for idx in range(len(ordered) + 1):
        if idx in insert_buckets:
            out.extend(insert_buckets[idx])
        if idx < len(ordered):
            out.append(ordered[idx])
    return out


def _try_xycut_with_float_premask(
    positioned: list[LayoutItem],
    page_width: float,
    max_depth: int,
    *,
    min_gap_px: float,
    min_gap_ratio: float,
) -> tuple[list[LayoutItem], int] | None:
    """XY-Cut++: pre-mask mid-page spanning floats that would sever multi-column flow."""
    if len(positioned) < 4:
        return None
    min_x = min(it.bbox[0] for it in positioned)
    max_x = max(it.bbox[2] for it in positioned)
    mid_x = 0.5 * (min_x + max_x)
    region_width = max(max_x - min_x, page_width * 0.5, 1.0)

    cand_floats = [
        it for it in positioned if _is_premask_candidate_float(it, region_width, mid_x)
    ]
    if not cand_floats or len(cand_floats) >= len(positioned) - 1:
        return None

    float_ids = {id(it) for it in cand_floats}
    body = [it for it in positioned if id(it) not in float_ids]
    if len(body) < 2:
        return None

    # Only keep floats that actually sit between body items vertically (mid-page floats),
    # because top/bottom banners are already handled cleanly by standard XY-cut.
    active_floats: list[LayoutItem] = []
    for fl in cand_floats:
        fl_mid_y = 0.5 * (fl.bbox[1] + fl.bbox[3])
        has_above = any(0.5 * (b.bbox[1] + b.bbox[3]) < fl_mid_y - 4.0 for b in body)
        has_below = any(0.5 * (b.bbox[1] + b.bbox[3]) > fl_mid_y + 4.0 for b in body)
        if has_above and has_below:
            active_floats.append(fl)

    if not active_floats:
        return None

    active_ids = {id(it) for it in active_floats}
    clean_body = [it for it in positioned if id(it) not in active_ids]
    body_ordered, body_cols = _xycut_recursive(
        clean_body,
        page_width=page_width,
        depth=0,
        max_depth=max_depth,
        assign_columns=True,
        min_gap_px=min_gap_px,
        min_gap_ratio=min_gap_ratio,
    )
    if body_cols < 2:
        return None

    return _reinsert_premasked_floats(body_ordered, active_floats), body_cols


def order_layout_items_xycut(
    items: list[LayoutItem],
    page_width: float,
    page_height: float,
    *,
    max_depth: int = 4,
    min_gap_px: float = 10.0,
    min_gap_ratio: float = 0.015,
    premask_floats: bool = True,
) -> tuple[list[LayoutItem], int]:
    """Order ``items`` into natural reading order using recursive XY-Cut++ segmentation.

    Supports 1-column, 2-column, 3-column, asymmetric sidebar layouts, and mid-page
    spanning-float pre-masking without hardcoding the page center.
    Returns ``(ordered_items, max_columns_detected)``.
    """
    del page_height  # Reserved for future vertical margin weighting.
    if not items:
        return [], 1

    positioned: list[LayoutItem] = []
    unpositioned: list[LayoutItem] = []
    for it in items:
        x0, y0, x1, y1 = it.bbox
        if x0 == 0.0 and y0 == 0.0 and x1 == 0.0 and y1 == 0.0 and it.kind == "table":
            unpositioned.append(it)
        else:
            positioned.append(it)

    pw = max(float(page_width), 1.0)
    md = max(1, int(max_depth))

    premasked = (
        _try_xycut_with_float_premask(
            positioned,
            pw,
            md,
            min_gap_px=min_gap_px,
            min_gap_ratio=min_gap_ratio,
        )
        if premask_floats
        else None
    )
    if premasked is not None:
        ordered, max_cols = premasked
    else:
        ordered, max_cols = _xycut_recursive(
            positioned,
            page_width=pw,
            depth=0,
            max_depth=md,
            assign_columns=True,
            min_gap_px=min_gap_px,
            min_gap_ratio=min_gap_ratio,
        )
    ordered.extend(unpositioned)
    return ordered, max(1, max_cols)


def split_line_across_gap(
    line: dict[str, Any],
    page_width: float,
    *,
    preserve_inline_styles: bool = False,
) -> list[LineData]:
    """Split a raw PyMuPDF line if spans jump across a large horizontal column gutter."""
    spans = [sp for sp in line.get("spans", []) if sp.get("text", "").strip()]
    if not spans:
        return []
    spans.sort(key=lambda sp: float(sp.get("bbox", (0.0, 0.0, 0.0, 0.0))[0]))
    gap_thresh = max(18.0, page_width * 0.03)
    line_bbox = tuple(float(v) for v in line.get("bbox", (0.0, 0.0, 0.0, 0.0)))

    groups: list[list[dict[str, Any]]] = [[spans[0]]]
    for sp in spans[1:]:
        prev_sp = groups[-1][-1]
        prev_x1 = float(prev_sp.get("bbox", (0.0, 0.0, 0.0, 0.0))[2])
        curr_x0 = float(sp.get("bbox", (0.0, 0.0, 0.0, 0.0))[0])
        prev_size = max(float(prev_sp.get("size", 10.0) or 10.0), 1.0)
        curr_size = max(float(sp.get("size", 10.0) or 10.0), 1.0)
        curr_txt = str(sp.get("text", "")).strip()

        # Keep right-aligned equation numbers like "(1)" attached to their equation line.
        is_eq_num = bool(_EQ_NUM_ONLY_RE.match(curr_txt))
        font_gap_thresh = max(gap_thresh, 2.2 * max(prev_size, curr_size))
        if (curr_x0 - prev_x1) > font_gap_thresh and not is_eq_num:
            groups.append([sp])
        else:
            groups[-1].append(sp)

    out: list[LineData] = []
    for grp in groups:
        ld = build_line_data(grp, line_bbox, preserve_inline_styles=preserve_inline_styles)
        if ld is not None:
            out.append(ld)
    return out


def extract_text_blocks(
    page_dict: dict[str, Any],
    page_width: float,
    *,
    preserve_inline_styles: bool = False,
) -> list[TextBlock]:
    """Extract text blocks and split blocks merged across 2-, 3-, or sidebar column gutters."""
    min_gap = max(10.0, page_width * 0.015)
    out: list[TextBlock] = []

    for blk in page_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        raw_bbox = tuple(float(v) for v in blk.get("bbox", (0.0, 0.0, 0.0, 0.0)))
        v_lines: list[LineData] = []
        for raw_line in blk.get("lines", []):
            v_lines.extend(
                split_line_across_gap(
                    raw_line,
                    page_width,
                    preserve_inline_styles=preserve_inline_styles,
                )
            )
        if not v_lines:
            continue

        # Partition visual lines into horizontally disjoint X-groups to break apart
        # multi-column blocks accidentally merged by PyMuPDF.
        sorted_by_x = sorted(v_lines, key=lambda ln: (ln.bbox[0], ln.bbox[2]))
        x_groups: list[list[Any]] = []
        for ln in sorted_by_x:
            lx0, _, lx1, _ = ln.bbox
            if not x_groups or lx0 - x_groups[-1][1] >= min_gap:
                x_groups.append([lx0, lx1, [ln]])
            else:
                x_groups[-1][1] = max(x_groups[-1][1], lx1)
                x_groups[-1][2].append(ln)

        should_split = False
        if len(x_groups) >= 2:
            y_ranges = [
                (min(l.bbox[1] for l in g[2]), max(l.bbox[3] for l in g[2]))
                for g in x_groups
            ]
            # Split only if at least one adjacent pair of X-groups overlaps vertically.
            should_split = any(
                max(y_ranges[k][0], y_ranges[k + 1][0]) < min(y_ranges[k][1], y_ranges[k + 1][1])
                for k in range(len(y_ranges) - 1)
            )

        if should_split:
            for g in x_groups:
                grp_lines = sorted(g[2], key=lambda l: (l.bbox[1], l.bbox[0]))
                out.append(make_text_block(grp_lines))
        else:
            out.append(make_text_block(v_lines, fallback_bbox=raw_bbox))

    return out
