"""Column assignment, header spans, and grid materialisation for visibility tables."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..graph.model import BBox, TableCellNode, TableNode, union_bboxes
from ..utils.geometry import bbox_cx as _cx, bbox_cy as _cy, h_overlap as _ho, v_overlap as _vo

_NUMERICISH_RE = re.compile(r"^(?=.*\d)[^A-Za-z]{1,32}$")


@dataclass(frozen=True)
class Span:
    text: str
    bbox: BBox
    page: int = 1
    size: float = 10.0
    line: int = 0


@dataclass(frozen=True)
class Rule:
    bbox: BBox
    orientation: str  # "h" | "v"


@dataclass(frozen=True)
class VisibilityEdge:
    source: int
    target: int
    direction: str  # "N" | "S" | "E" | "W"
    gap: float
    blocked_by_rule: bool = False


@dataclass
class VisibilityGraph:
    spans: list[Span]
    rules: list[Rule] = field(default_factory=list)
    edges: list[VisibilityEdge] = field(default_factory=list)


def _cluster_values(values: Iterable[float], tol: float) -> list[float]:
    clusters: list[list[float]] = []
    for value in sorted(values):
        if clusters and value - clusters[-1][-1] <= tol:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return [statistics.median(group) for group in clusters]


def _is_numericish(text: str) -> bool:
    return bool(_NUMERICISH_RE.match(text.strip()))


def _gutter_columns(rows: Sequence[Sequence[Span]], med_h: float) -> list[float]:
    tol = max(2.2, 0.35 * med_h)
    min_gap = max(4.5, 0.42 * med_h)
    per_row = [
        [
            0.5 * (a.bbox[2] + b.bbox[0])
            for a, b in zip(row, row[1:])
            if b.bbox[0] - a.bbox[2] >= min_gap
        ]
        for row in rows
    ]
    mids = [mid for mids_row in per_row for mid in mids_row]
    if not mids:
        return []
    clusters = _cluster_values(mids, tol)
    support = [
        sum(1 for mids_row in per_row if any(abs(mid - c) <= tol for mid in mids_row))
        for c in clusters
    ]
    threshold = max(3, int(0.55 * len(rows)))
    merged: list[float] = []
    for center in (c for c, s in zip(clusters, support) if s >= threshold):
        if merged and center - merged[-1] < 1.5 * tol:
            merged[-1] = 0.5 * (merged[-1] + center)
        else:
            merged.append(center)
    return merged


def _rule_columns(
    rows: Sequence[Sequence[Span]], rules: Sequence[Rule], med_h: float
) -> list[tuple[float, float]] | None:
    """Derive column boundaries from segmented horizontal rules."""
    if not rows:
        return None
    left = min(s.bbox[0] for row in rows for s in row)
    right = max(s.bbox[2] for row in rows for s in row)
    top = min(s.bbox[1] for row in rows for s in row)
    bottom = max(s.bbox[3] for row in rows for s in row)
    cands: list[float] = []
    for rule in rules:
        if rule.orientation != "h":
            continue
        if rule.bbox[3] < top - 4.0 or rule.bbox[1] > bottom + 4.0:
            continue
        for x in (rule.bbox[0], rule.bbox[2]):
            if left + 2.0 < x < right - 2.0:
                cands.append(x)
    if not cands:
        return None
    tol = max(2.0, 0.30 * med_h)
    bounds = [left]
    for center in _cluster_values(cands, tol):
        support = sum(1 for x in cands if abs(x - center) <= tol)
        if support >= 2:
            bounds.append(center)
    bounds.append(right)
    columns = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    while len(columns) > 2:
        empty = [
            i for i, (lo, hi) in enumerate(columns)
            if not any(lo - 1.0 <= _cx(s.bbox) <= hi + 1.0 for row in rows for s in row)
        ]
        if not empty:
            break
        idx = min(empty, key=lambda i: min(i, len(columns) - 1 - i))
        columns.pop(idx)
    return columns if len(columns) >= 2 else None


def _assign_columns(
    rows: Sequence[Sequence[Span]],
    med_h: float,
    *,
    rule_columns: Sequence[tuple[float, float]] | None = None,
    dividers: Sequence[float] = (),
) -> tuple[list[tuple[float, float]], list[dict[int, list[Span]]]]:
    body_rows = [
        row
        for row in rows
        if sum(1 for s in row if _is_numericish(s.text)) >= max(1, len(row) // 2)
    ]
    columns: list[tuple[float, float]] = []
    if rule_columns:
        columns = list(rule_columns)
    else:
        gutters = _gutter_columns(body_rows or rows, med_h)
        tol = max(2.2, 0.35 * med_h)
        extra = [
            d for d in dividers
            if min(s.bbox[0] for row in rows for s in row) + 2.0
            < d
            < max(s.bbox[2] for row in rows for s in row) - 2.0
        ]
        mids = _cluster_values([*gutters, *extra], tol) if (gutters or extra) else []
        if mids:
            left = min(s.bbox[0] for row in rows for s in row)
            right = max(s.bbox[2] for row in rows for s in row)
            bounds = [left] + mids + [right]
            columns = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
        else:
            starts = _cluster_values(
                (s.bbox[0] for row in rows if len(row) >= 2 for s in row),
                max(4.0, 0.55 * med_h),
            )
            if len(starts) < 2:
                return [], []
            columns = [(starts[i], starts[i + 1]) for i in range(len(starts) - 1)]
            columns.append((starts[-1], max(s.bbox[2] for row in rows for s in row)))
    grid_rows: list[dict[int, list[Span]]] = []
    for row in rows:
        cells: dict[int, list[Span]] = {}
        for span in row:
            col = next(
                (
                    i
                    for i, (lo, hi) in enumerate(columns)
                    if lo - 1.0 <= _cx(span.bbox) < hi + 1.0
                ),
                None,
            )
            if col is not None:
                cells.setdefault(col, []).append(span)
        grid_rows.append(cells)
    return columns, grid_rows


def _merge_wrapped(
    grid_rows: list[dict[int, list[Span]]], med_h: float
) -> list[dict[int, list[Span]]]:
    """Join wrapped lines into logical rows (cell ``rowspan`` is always 1 here)."""
    merged: list[dict[int, list[Span]]] = []
    for cells in grid_rows:
        if len(cells) == 1 and merged and len(merged[-1]) >= 2:
            col, spans = next(iter(cells.items()))
            if col in merged[-1] and spans[0].bbox[1] - max(s.bbox[3] for s in merged[-1][col]) <= 1.35 * med_h:
                merged[-1][col] += spans
                continue
        merged.append({c: list(s) for c, s in cells.items()})
    return merged


def _join_cell(spans: Sequence[Span]) -> str:
    parts = [
        s.text.strip()
        for s in sorted(spans, key=lambda s: (s.bbox[1], s.bbox[0]))
        if s.text.strip()
    ]
    return "".join(
        part if i == 0 or (parts[i - 1].endswith(("/", "-")) and part[:1].isalnum()) else " " + part
        for i, part in enumerate(parts)
    ).strip()


def _column_adjacency(
    graph: VisibilityGraph, columns: Sequence[tuple[float, float]]
) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    if not columns:
        return pairs

    def col_of(box: BBox) -> int | None:
        return next(
            (i for i, (lo, hi) in enumerate(columns) if lo - 1.0 <= _cx(box) < hi + 1.0),
            None,
        )

    for edge in graph.edges:
        if edge.blocked_by_rule or edge.direction not in {"E", "W"}:
            continue
        a = col_of(graph.spans[edge.source].bbox)
        b = col_of(graph.spans[edge.target].bbox)
        if a is not None and b is not None and a != b:
            pairs.add((min(a, b), max(a, b)))
    return pairs


def _body_run_rowspan(
    grid: list[list[str]],
    rows: Sequence[dict[int, list[Span]]],
    r_idx: int,
    col: int,
    n_cols: int = 0,
) -> int:
    """Label a body cell covering a run of lower rows (must respect ownership later)."""
    if grid[r_idx][col] and not _is_numericish(grid[r_idx][col]):
        run = 1
        while r_idx + run < len(rows):
            rr = r_idx + run
            if grid[rr][col] or sum(1 for v in grid[rr] if v) < 2:
                break
            run += 1
        if run >= 2:
            return run
    return 1


def _fit_cell(
    occupied: set[tuple[int, int]],
    n_rows: int,
    n_cols: int,
    r: int,
    c: int,
    colspan: int,
    rowspan: int,
    header_rows: int,
) -> tuple[int, int] | None:
    """Shrink a proposed span so every covered coordinate is unowned and in bounds.

    Header cells are capped to the header band; body cells to the body band.
    """
    if not (0 <= r < n_rows) or not (0 <= c < n_cols):
        return None
    if r < header_rows:
        rowspan = min(rowspan, max(1, header_rows - r))
    else:
        rowspan = min(rowspan, max(1, n_rows - r))
    fitted_cols = 0
    fitted_rows = 1
    for rr in range(r, min(n_rows, r + rowspan)):
        free = 0
        for cc in range(c, n_cols):
            if (rr, cc) in occupied:
                break
            free += 1
        if free == 0:
            break
        if rr == r:
            fitted_cols = max(1, min(colspan, free))
        else:
            fitted_cols = min(fitted_cols, free)
        fitted_rows = rr - r + 1
    if fitted_cols < 1:
        return None
    return fitted_cols, fitted_rows


def _align_grouped_headers(
    rows: Sequence[dict[int, list[Span]]],
    header_rows: int,
    n_cols: int,
    adjacency: set[tuple[int, int]],
) -> tuple[Sequence[dict[int, list[Span]]], dict[tuple[int, int], int]]:
    """Expand a compact top tier when one indexed family identifies its children."""
    if header_rows != 2:
        return rows, {}
    parents, children = rows[:2]
    tracks = sorted(children)
    if len(tracks) < 2 or tracks != list(range(tracks[0], tracks[-1] + 1)):
        return rows, {}
    start = tracks[0]
    shift = len(tracks) - 1
    if (
        sorted(parents) != list(range(n_cols - shift))
        or start + 1 not in parents
        or not all((c, c + 1) in adjacency for c in tracks[:-1])
    ):
        return rows, {}
    families: set[str] = set()
    indices: set[str] = set()
    for col in tracks:
        match = re.fullmatch(r"([^\W\d_]+)\s*(\d+)", _join_cell(children[col]))
        if match is None:
            return rows, {}
        families.add(match[1])
        indices.add(match[2].lstrip("0") or "0")
    if len(families) != 1 or len(indices) != len(tracks):
        return rows, {}

    # Each top-tier title occupies one logical track, except the parent of
    # these adjacent children. Their expansion accounts for all missing tracks.
    aligned = {c if c <= start else c + shift: spans for c, spans in parents.items()}
    return [aligned, *rows[1:]], {(0, start): len(tracks)}


def _build_grid(
    rows: Sequence[dict[int, list[Span]]],
    columns: Sequence[tuple[float, float]],
    page_number: int,
    *,
    graph: VisibilityGraph | None = None,
) -> tuple[list[list[str]], list[TableCellNode], int, list[str]]:
    n_cols = len(columns)
    header_rows = 0
    for cells in rows:
        values = [_join_cell(spans) for spans in cells.values()]
        numeric = sum(1 for v in values if _is_numericish(v))
        if values and numeric / max(1, len(values)) >= 0.40:
            break
        header_rows += 1
    if header_rows >= len(rows):
        header_rows = max(1, len(rows) - 1)
    adjacency = _column_adjacency(graph, columns) if graph is not None else set()
    rows, span_map = _align_grouped_headers(rows, header_rows, n_cols, adjacency)
    grid: list[list[str]] = [[""] * n_cols for _ in rows]
    for r_idx, cells in enumerate(rows):
        for col, spans in cells.items():
            if col < n_cols:
                grid[r_idx][col] = _join_cell(spans)
    for r_idx, cells in enumerate(rows):
        for col, spans in sorted(cells.items()):
            if col >= n_cols:
                continue
            hbox = union_bboxes([s.bbox for s in spans])
            if hbox is None:
                continue
            end = col
            while end + 1 < n_cols and end + 1 not in cells and (end, end + 1) in adjacency:
                lo, hi = columns[end + 1]
                overlap = min(hbox[2], hi) - max(hbox[0], lo)
                covered = overlap >= 0.20 * max(1.0, hi - lo)
                if not covered:
                    break
                end += 1
            if end > col:
                span_map[(r_idx, col)] = max(span_map.get((r_idx, col), 1), end - col + 1)
    occupied: set[tuple[int, int]] = set()
    cell_nodes: list[TableCellNode] = []
    for r_idx, cells in enumerate(rows):
        for col, spans in sorted(cells.items()):
            if col >= n_cols:
                continue
            bbox = union_bboxes([s.bbox for s in spans])
            colspan = max(1, span_map.get((r_idx, col), 1))
            rowspan = max(1, _body_run_rowspan(grid, rows, r_idx, col, n_cols))
            fitted = _fit_cell(
                occupied, len(rows), n_cols, r_idx, col, colspan, rowspan, header_rows
            )
            if fitted is None:
                continue
            colspan, rowspan = fitted
            if r_idx < header_rows:
                for cc in range(col, col + colspan):
                    grid[r_idx][cc] = grid[r_idx][col]
            for rr in range(r_idx, r_idx + rowspan):
                for cc in range(col, col + colspan):
                    occupied.add((rr, cc))
            cell_nodes.append(
                TableCellNode(
                    row=r_idx,
                    col=col,
                    text=grid[r_idx][col],
                    bbox=bbox,
                    is_header=r_idx < header_rows,
                    colspan=colspan,
                    rowspan=rowspan,
                    page=page_number,
                )
            )
    headers: list[str] = []
    for col in range(n_cols):
        parts: list[str] = []
        for r in range(min(header_rows, len(grid))):
            value = grid[r][col].strip()
            if value and value not in parts:
                parts.append(value)
        headers.append(": ".join(parts).strip())
    return grid, cell_nodes, header_rows, headers


def _recover_run(
    run: Sequence[Sequence[Span]],
    med_h: float,
    page_number: int,
    *,
    graph: VisibilityGraph | None = None,
    rule_columns: Sequence[tuple[float, float]] | None = None,
    dividers: Sequence[float] = (),
) -> TableNode | None:
    columns, grid_rows = _assign_columns(
        run, med_h, rule_columns=rule_columns, dividers=dividers
    )
    if len(columns) < 2:
        return None
    grid_rows = _merge_wrapped(grid_rows, med_h)
    if len(grid_rows) < 3:
        return None
    grid, cell_nodes, header_rows, headers = _build_grid(
        grid_rows, columns, page_number, graph=graph
    )
    body = grid[header_rows:]
    occupancy = [sum(1 for c in row if c) for row in body]
    mode_count = max(set(occupancy), key=occupancy.count) if occupancy else 0
    prose_rows = sum(
        1
        for row in body
        if any(len(c.split()) >= 10 and c.rstrip().endswith((".", ";")) for c in row)
    )
    non_empty = [c for row in grid for c in row if c]
    if (
        len(body) < 2
        or header_rows > max(2, int(0.60 * len(grid)))
        or any(re.match(r"^(?:table of\s+)?contents$", c.strip(), re.I) for c in grid[0] if c)
        or statistics.median(occupancy) < max(2, 0.50 * len(columns))
        or occupancy.count(mode_count) < 0.60 * len(body)
        or prose_rows > 0.20 * len(body)
        or len(non_empty) < 4
        or any(len(c) > 180 for c in non_empty)
    ):
        return None
    try:
        from .tables import is_plausible_table, table_quality_score
        if not is_plausible_table(grid, source_backend="visibility-grid"):
            return None
        quality = float(table_quality_score(grid))
    except Exception:
        quality = 0.5
    if quality < 0.45:
        return None
    bbox = union_bboxes([c.bbox for c in cell_nodes if c.bbox is not None])
    if bbox is None or bbox[2] - bbox[0] < 50.0 or bbox[3] - bbox[1] < 18.0:
        return None
    return TableNode(
        node_id=f"p{page_number}_tbl_visibility_0",
        page=page_number,
        rows=grid,
        bbox=bbox,
        cells=cell_nodes,
        source_backend="visibility-grid",
        confidence=max(0.05, quality),
        header_rows=max(1, header_rows),
        col_headers=headers,
    )




__all__ = [
    "Rule",
    "Span",
    "VisibilityEdge",
    "VisibilityGraph",
    "_assign_columns",
    "_build_grid",
    "_cluster_values",
    "_is_numericish",
    "_recover_run",
]
