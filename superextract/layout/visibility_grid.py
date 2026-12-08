"""Four-way orthogonal visibility graph and borderless table reconstruction."""

from __future__ import annotations

import re
import statistics
from typing import Any, Iterable, Sequence

from ..graph.model import BBox, TableNode, bbox_iou, union_bboxes
from ..utils.geometry import bbox_cx as _cx, bbox_cy as _cy, h_overlap as _ho, v_overlap as _vo
from .table_cleanup import caption_near, prose_artifact, reference_like
from .table_footnotes import attach_footnotes, cell_markers
from .table_grid import (
    Rule,
    Span,
    VisibilityEdge,
    VisibilityGraph,
    _cluster_values,
    _recover_run,
    _rule_columns,
)

_CAPTION_RE = re.compile(
    r"^(?:TABLE|TAB\.|FIGURE|FIG\.?)\s*\.?\s*(?:[A-Z]?\d+|[IVXLC]+)\b",
    re.IGNORECASE,
)


def collect_spans(
    page: Any, page_number: int, *, exclude_bboxes: Sequence[BBox] = ()
) -> list[Span]:
    """Merge page words into phrase spans, dropping anything inside excluded boxes."""
    words: list[tuple[float, float, float, float, str]] = []
    for item in page.get_text("words") or []:
        try:
            x0, y0, x1, y1 = (float(item[i]) for i in range(4))
            text = str(item[4])
        except (TypeError, ValueError, IndexError):
            continue
        if not text.strip() or x1 <= x0 or y1 <= y0:
            continue
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if any(
            b[0] - 1.0 <= cx <= b[2] + 1.0 and b[1] - 1.0 <= cy <= b[3] + 1.0
            for b in exclude_bboxes
        ):
            continue
        words.append((x0, y0, x1, y1, text))
    if not words:
        return []
    med_h = statistics.median(y1 - y0 for _, y0, _, y1, _ in words) or 10.0
    lines: list[dict[str, Any]] = []
    for idx in sorted(range(len(words)), key=lambda i: (words[i][1], words[i][0])):
        x0, y0, x1, y1, text = words[idx]
        box = (x0, y0, x1, y1)
        for line in reversed(lines[-8:]):
            if abs(y0 - line["y0"]) <= max(2.0, 0.32 * med_h):
                line["words"].append((x0, y0, x1, y1, text))
                line["bbox"] = union_bboxes([line["bbox"], box]) or line["bbox"]
                break
        else:
            lines.append({"y0": y0, "bbox": box, "words": [(x0, y0, x1, y1, text)]})
    spans: list[Span] = []
    gap_limit = max(2.8, 0.32 * med_h)
    for line_idx, line in enumerate(sorted(lines, key=lambda ln: ln["bbox"][1])):
        groups: list[list[tuple[float, float, float, float, str]]] = []
        for word in sorted(line["words"], key=lambda w: w[0]):
            if groups and word[0] - groups[-1][-1][2] <= gap_limit:
                groups[-1].append(word)
            else:
                groups.append([word])
        for group in groups:
            text = " ".join(w[4] for w in group).strip()
            if text:
                spans.append(
                    Span(
                        text=text,
                        bbox=(
                            min(w[0] for w in group),
                            min(w[1] for w in group),
                            max(w[2] for w in group),
                            max(w[3] for w in group),
                        ),
                        page=page_number,
                        size=round(statistics.median(w[3] - w[1] for w in group), 2),
                        line=line_idx,
                    )
                )
    return spans


def collect_rules(page: Any, *, limit: int = 900) -> list[Rule]:
    """Extract long axis-aligned vector rules from page drawings."""
    rules: list[Rule] = []
    try:
        drawings = page.get_drawings() or []
    except Exception:
        return rules
    for drawing in drawings:
        for item in drawing.get("items", []):
            if item[0] == "l":
                p0, p1 = item[1], item[2]
                dx, dy = abs(p0.x - p1.x), abs(p0.y - p1.y)
                box = (min(p0.x, p1.x), min(p0.y, p1.y), max(p0.x, p1.x), max(p0.y, p1.y))
                if dx >= 24.0 and dy <= 2.0:
                    rules.append(Rule((box[0], box[1] - 1.0, box[2], box[3] + 1.0), "h"))
                elif dy >= 24.0 and dx <= 2.0:
                    rules.append(Rule((box[0] - 1.0, box[1], box[2] + 1.0, box[3]), "v"))
            elif item[0] == "re":
                r = item[1]
                if r.height <= 3.0 and r.width >= 24.0:
                    rules.append(Rule((r.x0, r.y0 - 1.0, r.x1, r.y1 + 1.0), "h"))
                elif r.width <= 3.0 and r.height >= 24.0:
                    rules.append(Rule((r.x0 - 1.0, r.y0, r.x1 + 1.0, r.y1), "v"))
        if len(rules) >= limit:
            break
    return rules[:limit]


def _rule_blocks(
    rules: Sequence[Rule], direction: str, source: BBox, target: BBox
) -> bool:
    """Return True if a rule crosses the corridor between source and target."""
    if direction in {"E", "W"}:
        lo, hi = min(source[1], target[1]), max(source[3], target[3])
        x_lo, x_hi = (source[2], target[0]) if direction == "E" else (target[2], source[0])
        return any(
            r.orientation == "v"
            and x_lo - 0.5 <= 0.5 * (r.bbox[0] + r.bbox[2]) <= x_hi + 0.5
            and _vo(r.bbox, (0.0, lo, 1.0, hi)) > 0.0
            for r in rules
        )
    lo, hi = min(source[0], target[0]), max(source[2], target[2])
    y_lo, y_hi = (source[3], target[1]) if direction == "S" else (target[3], source[1])
    return any(
        r.orientation == "h"
        and y_lo - 0.5 <= 0.5 * (r.bbox[1] + r.bbox[3]) <= y_hi + 0.5
        and _ho(r.bbox, (lo, 0.0, hi, 1.0)) > 0.0
        for r in rules
    )


def build_visibility_graph(
    spans: Sequence[Span], rules: Sequence[Rule] = (), *, scan_limit: int = 48
) -> VisibilityGraph:
    """Build nearest-neighbour N/S/E/W rays with span and rule occlusion."""
    spans = list(spans)
    graph = VisibilityGraph(spans=spans, rules=list(rules))
    if not spans:
        return graph

    def ray(order, direction, ov, size, visible, gap):
        for rank, i in enumerate(order):
            src = spans[i].bbox
            for j in order[rank + 1 : rank + 1 + scan_limit]:
                dst = spans[j].bbox
                if ov(src, dst) < 0.35 * min(size(src), size(dst)):
                    continue
                if visible(src, dst):
                    blocked = _rule_blocks(rules, direction, src, dst)
                    graph.edges.append(
                        VisibilityEdge(i, j, direction, max(0.0, gap(src, dst)), blocked)
                    )
                    break

    by_x = sorted(range(len(spans)), key=lambda i: (spans[i].bbox[0], spans[i].bbox[1]))
    by_y = sorted(range(len(spans)), key=lambda i: (spans[i].bbox[1], spans[i].bbox[0]))
    height = lambda b: b[3] - b[1]  # noqa: E731
    width = lambda b: b[2] - b[0]  # noqa: E731
    ray(by_x, "E", _vo, height, lambda s, d: d[0] >= s[2] - 0.5, lambda s, d: d[0] - s[2])
    ray(list(reversed(by_x)), "W", _vo, height, lambda s, d: d[2] <= s[0] + 0.5, lambda s, d: s[0] - d[2])
    ray(by_y, "S", _ho, width, lambda s, d: d[1] >= s[3] - 0.5, lambda s, d: d[1] - s[3])
    ray(list(reversed(by_y)), "N", _ho, width, lambda s, d: d[3] <= s[1] + 0.5, lambda s, d: s[1] - d[3])
    return graph


def _group_rows(spans: Sequence[Span], med_h: float) -> list[list[Span]]:
    rows: list[list[Span]] = []
    row_boxes: list[BBox] = []
    for span in sorted(spans, key=lambda s: (s.bbox[1], s.bbox[0])):
        for idx in range(len(rows) - 1, max(-1, len(rows) - 6), -1):
            box = row_boxes[idx]
            min_h = max(1.0, min(span.bbox[3] - span.bbox[1], box[3] - box[1]))
            if _vo(span.bbox, box) >= 0.45 * min_h or abs(_cy(span.bbox) - _cy(box)) <= 0.35 * med_h:
                rows[idx].append(span)
                row_boxes[idx] = union_bboxes([box, span.bbox]) or box
                break
        else:
            rows.append([span])
            row_boxes.append(span.bbox)
    for row in rows:
        row.sort(key=lambda s: s.bbox[0])
    return rows


def _row_kind(row: Sequence[Span], med_h: float) -> str | None:
    from .table_grid import _is_numericish

    lengths = [len(s.text) for s in row]
    if not row or max(lengths) > 70:
        return None
    if _CAPTION_RE.match(" ".join(s.text.strip() for s in row)):
        return None
    numeric = sum(1 for s in row if _is_numericish(s.text))
    if len(row) >= 2 and numeric >= 1:
        return "body"
    if len(row) >= 2 and max(lengths) <= 48:
        return "header"
    if len(row) == 1 and lengths[0] <= 48:
        return "cont"
    return None


def _page_zone_bands(
    page: Any, page_width: float, page_height: float
) -> list[tuple[float, float, float, float]]:
    """Partition page into ``(x0, y0, x1, y1)`` zones, preserving two-column gutters beneath full-width floats."""
    try:
        raw_blocks = [
            (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            for b in page.get_text("blocks") or []
            if len(b) >= 7
            and b[6] == 0
            and float(b[2]) - float(b[0]) >= 80.0
            and float(b[3]) - float(b[1]) >= 24.0
        ]
    except Exception:
        return [(0.0, 0.0, page_width, page_height)]

    narrow = [b for b in raw_blocks if (b[2] - b[0]) < 0.58 * page_width]
    if len(narrow) < 2:
        return [(0.0, 0.0, page_width, page_height)]

    merged_x: list[tuple[float, float]] = []
    for x0, _, x1, _ in sorted(narrow, key=lambda b: (b[0], b[2])):
        if merged_x and x0 <= merged_x[-1][1] + 6.0:
            merged_x[-1] = (merged_x[-1][0], max(merged_x[-1][1], x1))
        else:
            merged_x.append((x0, x1))

    cuts = [
        0.5 * (left + right)
        for (_, left), (right, _) in zip(merged_x, merged_x[1:])
        if right - left >= 10.0
    ]
    x_bounds = [0.0, *cuts, page_width]
    x_bands = [(x_bounds[k], x_bounds[k + 1]) for k in range(len(x_bounds) - 1) if x_bounds[k + 1] - x_bounds[k] >= 80.0]
    if len(x_bands) < 2:
        return [(0.0, 0.0, page_width, page_height)]

    y_col_min = min(b[1] for b in narrow) - 6.0
    y_col_max = max(b[3] for b in narrow) + 6.0
    zones: list[tuple[float, float, float, float]] = []
    if y_col_min >= 40.0:
        zones.append((0.0, 0.0, page_width, y_col_min))
    for bx0, bx1 in x_bands:
        zones.append((bx0, max(0.0, y_col_min), bx1, min(page_height, y_col_max)))
    if page_height - y_col_max >= 40.0:
        zones.append((0.0, y_col_max, page_width, page_height))
    return zones or [(0.0, 0.0, page_width, page_height)]


def _table_runs(
    rows: Sequence[Sequence[Span]], med_h: float, min_rows: int
) -> list[list[Sequence[Span]]]:
    kinds = [_row_kind(row, med_h) for row in rows]
    runs: list[list[Sequence[Span]]] = []
    idx = 0
    while idx < len(rows):
        if kinds[idx] not in {"body", "header"}:
            idx += 1
            continue
        start = idx
        idx += 1
        while idx < len(rows):
            gap = rows[idx][0].bbox[1] - max(s.bbox[3] for s in rows[idx - 1])
            if gap > 2.2 * med_h or kinds[idx] is None:
                break
            if sum(1 for k in kinds[start:idx] if k in {"body", "header"}) >= 80:
                break
            idx += 1
        if kinds[start] == "body" and start > 0 and kinds[start - 1] in {"header", "cont"}:
            gap = rows[start][0].bbox[1] - max(s.bbox[3] for s in rows[start - 1])
            if gap <= 1.7 * med_h:
                start -= 1
        if idx - start >= min_rows:
            runs.append(rows[start:idx])
    return runs


def _vertical_dividers(
    graph: VisibilityGraph, rows: Sequence[Sequence[Span]], med_h: float
) -> list[float]:
    ids = {id(s) for row in rows for s in row}
    xs: list[float] = []
    for edge in graph.edges:
        if not edge.blocked_by_rule or edge.direction not in {"E", "W"}:
            continue
        src, dst = graph.spans[edge.source], graph.spans[edge.target]
        if id(src) not in ids or id(dst) not in ids:
            continue
        if edge.direction == "E":
            xs.append(0.5 * (src.bbox[2] + dst.bbox[0]))
        else:
            xs.append(0.5 * (dst.bbox[2] + src.bbox[0]))
    return _cluster_values(xs, max(2.0, 0.30 * med_h)) if xs else []


def _split_blocked_rows(
    rows: Sequence[Sequence[Span]],
    graph: VisibilityGraph,
    med_h: float,
) -> list[list[Sequence[Span]]]:
    """Split adjacent body rows wherever a horizontal rule blocks visibility."""
    index = {id(s): i for i, row in enumerate(rows) for s in row}
    kinds = [_row_kind(row, med_h) for row in rows]
    cuts: set[int] = set()
    for edge in graph.edges:
        if not edge.blocked_by_rule or edge.direction not in {"N", "S"}:
            continue
        i = index.get(id(graph.spans[edge.source]))
        j = index.get(id(graph.spans[edge.target]))
        if i is None or j is None:
            continue
        lo, hi = sorted((i, j))
        if hi == lo + 1 and kinds[lo] == "body" and kinds[hi] == "body":
            cuts.add(hi)
    groups: list[list[Sequence[Span]]] = []
    start = 0
    for cut in sorted(cuts):
        if cut > start:
            groups.append(rows[start:cut])
        start = cut
    if start < len(rows):
        groups.append(rows[start:])
    return groups or [rows]


def recover_tables(
    page: Any,
    page_number: int,
    *,
    exclude_bboxes: Sequence[BBox] = (),
    min_rows: int = 3,
    min_cols: int = 2,
) -> list[TableNode]:
    """Recover borderless tables from the page's visibility grid."""
    spans = collect_spans(page, page_number, exclude_bboxes=exclude_bboxes)
    if len(spans) < min_rows * min_cols:
        return []
    rules = collect_rules(page)
    graph = build_visibility_graph(spans, rules)
    med_h = statistics.median(s.bbox[3] - s.bbox[1] for s in spans) or 10.0
    out: list[TableNode] = []
    pw = float(page.rect.width or 612.0)
    ph = float(page.rect.height or 792.0)
    for zx0, zy0, zx1, zy1 in _page_zone_bands(page, pw, ph):
        band = [
            s
            for s in spans
            if zx0 - 1.0 <= _cx(s.bbox) <= zx1 + 1.0 and zy0 - 1.0 <= _cy(s.bbox) <= zy1 + 1.0
        ]
        if len(band) < min_rows * min_cols:
            continue
        rows = _group_rows(band, med_h)
        row_groups = _split_blocked_rows(rows, graph, med_h)
        flat_rows = [row for group in row_groups for row in group]
        rule_columns = _rule_columns(flat_rows, rules, med_h)
        dividers = _vertical_dividers(graph, flat_rows, med_h)
        for group in row_groups:
            for run in _table_runs(group, med_h, min_rows):
                node = _recover_run(
                    run,
                    med_h,
                    page_number,
                    graph=graph,
                    rule_columns=rule_columns,
                    dividers=dividers,
                )
                if node is None or node.bbox is None:
                    continue
                if any(bbox_iou(node.bbox, b) >= 0.35 for b in exclude_bboxes):
                    continue
                node.node_id = f"p{page_number}_tbl_visibility_{len(out)}"
                out.append(node)
    return out


def _has_gutter_prose_bleed(node: TableNode) -> bool:
    """Reject multi-column candidates where col 0 is running prose sentences next to a numeric grid."""
    if not node.rows or len(node.rows) < 4:
        return False
    max_cols = max((len(r) for r in node.rows), default=0)
    if max_cols < 3:
        return False
    body = node.rows[1:]
    prose_col0 = sum(
        1
        for r in body
        if r and len(str(r[0] or "").split()) >= 6 and len(str(r[0] or "").strip()) >= 40
    )
    if prose_col0 / len(body) < 0.50:
        return False
    right_lens = [
        len(str(c or "").strip())
        for r in body
        for c in r[1:]
        if str(c or "").strip()
    ]
    return bool(right_lens and statistics.median(right_lens) <= 12.0)


def merge_visibility_tables(
    page: Any,
    page_number: int,
    existing: Sequence[TableNode],
    *,
    figure_regions: Sequence[Any] = (),
) -> list[TableNode]:
    """Add visibility tables without displacing higher-fidelity ruled grids."""
    exclude = [tuple(r.bbox) for r in figure_regions if getattr(r, "bbox", None) is not None]
    kept = list(existing)
    spans = collect_spans(page, page_number)
    for old in kept:
        if "footnote_edges" not in old.metadata:
            attach_footnotes(old, spans, page_number)
    for cand in recover_tables(page, page_number, exclude_bboxes=exclude):
        if cand.bbox is None:
            continue
        attach_footnotes(cand, spans, page_number)
        overlaps = [
            (bbox_iou(cand.bbox, old.bbox), idx)
            for idx, old in enumerate(kept)
            if old.bbox is not None
        ]
        best_overlap, best_idx = max(overlaps, default=(0.0, None), key=lambda p: p[0])
        if reference_like(cand) or _has_gutter_prose_bleed(cand):
            continue
        if best_idx is None or best_overlap < 0.35:
            if caption_near(cand, spans):
                kept.append(cand)
            continue
        old = kept[best_idx]
        if "pymupdf" in old.source_backend and "text" not in old.source_backend:
            continue
        try:
            from .tables import table_quality_score as score
            old_q, new_q = float(score(old.flattened_rows())), float(score(cand.flattened_rows()))
        except Exception:
            old_q, new_q = 1.0, 0.0
        old_cols = max((len(r) for r in old.rows), default=0)
        new_cols = max((len(r) for r in cand.rows), default=0)
        old_hdr_n = max(1, min(int(old.header_rows or 1), len(old.rows)))
        old_empty_hdr_col = old_cols >= 2 and any(
            all(not (c < len(r) and str(r[c] or "").strip()) for r in old.rows[:old_hdr_n])
            for c in range(old_cols)
        )
        new_hdr_n = max(1, min(int(cand.header_rows or 1), len(cand.rows)))
        new_empty_hdr_col = new_cols >= 2 and any(
            all(not (c < len(r) and str(r[c] or "").strip()) for r in cand.rows[:new_hdr_n])
            for c in range(new_cols)
        )
        better_hdr_coverage = old_empty_hdr_col and not new_empty_hdr_col
        q_thresh = (old_q - 0.02) if better_hdr_coverage else (old_q + 0.04)
        if new_q > q_thresh and new_cols >= old_cols and len(cand.rows) <= len(old.rows) + 2:
            kept[best_idx] = cand
    return [table for table in kept if not prose_artifact(table, spans)]


__all__ = [
    "Rule",
    "Span",
    "VisibilityEdge",
    "VisibilityGraph",
    "attach_footnotes",
    "build_visibility_graph",
    "cell_markers",
    "collect_rules",
    "collect_spans",
    "merge_visibility_tables",
    "recover_tables",
]
