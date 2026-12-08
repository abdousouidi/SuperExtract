"""Spatial bounding-box graph fusion, multi-page table stitching, caption linking, and reading order."""

from __future__ import annotations

from collections import defaultdict
import re
from typing import Any, Sequence

from ..layout.columns import LayoutItem, order_layout_items_xycut
from ..layout.tables import is_plausible_table, table_cell_jaccard, table_quality_score
from ..normalize import normalize_markdown, normalize_table, normalize_table_cell
from .model import (
    BBox,
    DocumentGraph,
    GraphEdge,
    GraphNode,
    TableCellNode,
    TableNode,
    bbox_containment,
    bbox_iou,
    union_bboxes,
)

_CAPTION_RE = re.compile(
    r"^\s*(?:(?:Table|Tab\.)\s*(?:[SA]?\d+|[IVXLC]+)|(?:Figure|Fig\.?)\s*(?:[SA]?\d+|[IVXLC]+))"
    r"(?:\s*[:.\-\u2013\u2014(|]|\s*$)",
    re.IGNORECASE,
)
_TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:Table|Tab\.)\s*(?:[SA]?\d+|[IVXLC]+)(?:\s*[:.\-\u2013\u2014(|]|\s*$)",
    re.IGNORECASE,
)
_FIG_CAPTION_RE = re.compile(
    r"^\s*(?:Figure|Fig\.?)\s*(?:[SA]?\d+|[IVXLC]+)(?:\s*[:.\-\u2013\u2014(|]|\s*$)",
    re.IGNORECASE,
)
_CONTINUED_RE = re.compile(r"\b(?:continued|cont\.?)\b", re.IGNORECASE)


def _subdivide_table_cell_bbox(
    table_bbox: BBox,
    r_idx: int,
    c_idx: int,
    n_rows: int,
    n_cols: int,
) -> BBox:
    tx0, ty0, tx1, ty1 = table_bbox
    tw = max(1.0, tx1 - tx0)
    th = max(1.0, ty1 - ty0)
    nr = max(1, n_rows)
    nc = max(1, n_cols)
    cx0 = tx0 + tw * (c_idx / nc)
    cx1 = tx0 + tw * ((c_idx + 1) / nc)
    cy0 = ty0 + th * (r_idx / nr)
    cy1 = ty0 + th * ((r_idx + 1) / nr)
    return (float(cx0), float(cy0), float(cx1), float(cy1))


def _ensure_table_cells(
    table: TableNode,
    page_width: float = 612.0,
    page_height: float = 792.0,
) -> None:
    """Guarantee every ``(r_idx, c_idx)`` in ``table.rows`` has a ``TableCellNode`` with a bbox."""
    n_rows = len(table.rows)
    n_cols = max((len(r) for r in table.rows), default=0)
    if n_rows == 0 or n_cols == 0:
        table.cells = []
        return

    tbbox: BBox = table.bbox or (0.0, 0.0, page_width, page_height)
    if table.bbox is None:
        table.bbox = tbbox

    hdr_rows = max(1, int(table.header_rows or 1))
    existing_by_coord: dict[tuple[int, int], TableCellNode] = {
        (c.row, c.col): c for c in table.cells
    }
    has_any_span = any(c.colspan > 1 or c.rowspan > 1 for c in table.cells)
    auto_spans: dict[tuple[int, int], tuple[int, int]] = {}
    if not has_any_span:
        from ..layout.tables import extract_header_and_body_spans

        auto_spans = extract_header_and_body_spans(table.rows, header_row_count=hdr_rows)
        for (sr, sc), (rs, cs) in auto_spans.items():
            c_obj = existing_by_coord.get((sr, sc))
            if c_obj is not None:
                c_obj.rowspan = max(1, min(rs, n_rows - sr))
                c_obj.colspan = max(1, min(cs, n_cols - sc))
    owned: set[tuple[int, int]] = set()
    covered_non_origin: set[tuple[int, int]] = set()
    for c in table.cells:
        for rr in range(c.row, c.row + c.rowspan):
            for cc in range(c.col, c.col + c.colspan):
                owned.add((rr, cc))
                if (rr, cc) != (c.row, c.col):
                    covered_non_origin.add((rr, cc))
    for (sr, sc), (rs, cs) in auto_spans.items():
        if (sr, sc) not in existing_by_coord:
            eff_rs = max(1, min(rs, n_rows - sr))
            eff_cs = max(1, min(cs, n_cols - sc))
            for rr in range(sr, sr + eff_rs):
                for cc in range(sc, sc + eff_cs):
                    if (rr, cc) != (sr, sc):
                        covered_non_origin.add((rr, cc))
    complete_cells: list[TableCellNode] = []
    for r_idx, row in enumerate(table.rows):
        for c_idx in range(n_cols):
            if (r_idx, c_idx) in covered_non_origin:
                continue
            val = row[c_idx] if c_idx < len(row) else ""
            cell = existing_by_coord.get((r_idx, c_idx))
            if cell is not None and (cell.row, cell.col) in owned and (
                cell.row, cell.col
            ) != (r_idx, c_idx):
                cell = None
            if cell is None:
                target = (r_idx, c_idx)
                while target in owned and target[1] < n_cols:
                    target = (target[0], target[1] + 1)
                if target[1] >= n_cols:
                    continue
                r_idx2, c_idx2 = target
                ars, acs = auto_spans.get((r_idx2, c_idx2), (1, 1))
                cell = TableCellNode(
                    row=r_idx2,
                    col=c_idx2,
                    text=val,
                    bbox=_subdivide_table_cell_bbox(tbbox, r_idx2, c_idx2, n_rows, n_cols),
                    is_header=(r_idx2 < hdr_rows),
                    colspan=max(1, min(acs, n_cols - c_idx2)),
                    rowspan=max(1, min(ars, n_rows - r_idx2)),
                    confidence=table.confidence,
                )
                complete_cells.append(cell)
            else:
                cell.text = val
                cell.is_header = r_idx < hdr_rows
                if cell.bbox is None:
                    cell.bbox = _subdivide_table_cell_bbox(tbbox, r_idx, c_idx, n_rows, n_cols)
                complete_cells.append(cell)
            if (cell.row, cell.col) in owned:
                continue
            for rr in range(cell.row, cell.row + cell.rowspan):
                for cc in range(cell.col, cell.col + cell.colspan):
                    owned.add((rr, cc))
                    if (rr, cc) != (cell.row, cell.col):
                        covered_non_origin.add((rr, cc))
    table.cells = complete_cells


def _compact_empty_rows_and_cols(table: TableNode) -> None:
    """Strip 100%-empty spacer columns and leading/trailing empty rows while preserving spans."""
    rows = table.rows or []
    if not rows:
        return
    n_cols = max((len(r) for r in rows), default=0)
    if n_cols == 0:
        return
    norm = [list(r) + [""] * (n_cols - len(r)) for r in rows]

    # 1. Strip leading/trailing 100%-empty rows
    lead_drop = 0
    while lead_drop < len(norm) and not any(str(c or "").strip() for c in norm[lead_drop]):
        lead_drop += 1
    trail_drop = len(norm)
    while trail_drop > lead_drop and not any(str(c or "").strip() for c in norm[trail_drop - 1]):
        trail_drop -= 1
    if lead_drop > 0 or trail_drop < len(norm):
        norm = norm[lead_drop:trail_drop]
        if lead_drop > 0:
            table.header_rows = max(1, int(table.header_rows or 1) - lead_drop)
            new_cells = []
            for c in table.cells or []:
                if lead_drop <= c.row < trail_drop:
                    c.row -= lead_drop
                    new_cells.append(c)
            table.cells = new_cells

    if not norm:
        table.rows = []
        table.cells = []
        return

    # 2. Strip 100%-empty columns (pure gutter/spacer columns have zero content in all rows)
    keep_cols = [
        c_idx
        for c_idx in range(n_cols)
        if any(str(r[c_idx] or "").strip() for r in norm)
    ]
    if 0 < len(keep_cols) < n_cols:
        col_remap = {old_c: new_c for new_c, old_c in enumerate(keep_cols)}
        norm = [[r[c_idx] for c_idx in keep_cols] for r in norm]
        if table.col_headers and len(table.col_headers) == n_cols:
            table.col_headers = [table.col_headers[c_idx] for c_idx in keep_cols]
        remapped_cells: list[TableCellNode] = []
        for c in table.cells or []:
            if c.col in col_remap:
                old_end = c.col + c.colspan
                new_span = sum(1 for k in range(c.col, old_end) if k in col_remap)
                c.col = col_remap[c.col]
                c.colspan = max(1, new_span)
                remapped_cells.append(c)
        table.cells = remapped_cells

    table.rows = norm
    if lead_drop > 0 or (
        norm
        and any(str(c or "").strip() for c in norm[0])
        and not any(str(h or "").strip() for h in (table.col_headers or []))
    ):
        from ..layout.tables import detect_table_header_rows, infer_multicolumn_headers

        new_hdr_rows, new_col_headers, _ = infer_multicolumn_headers(
            norm, header_row_count=detect_table_header_rows(norm)
        )
        table.header_rows = new_hdr_rows
        table.col_headers = new_col_headers
        for c in table.cells or []:
            c.is_header = c.row < new_hdr_rows


def _table_rank_key(t: TableNode) -> tuple[float, int, int, int]:
    q = table_quality_score(t.rows)
    max_cols = max((len(r) for r in t.rows), default=0)
    eff_cols = sum(
        1
        for c_idx in range(max_cols)
        if any(c_idx < len(r) and str(r[c_idx] or "").strip() for r in t.rows)
    )
    col_bonus = min(0.04, 0.005 * eff_cols)
    sb_lower = (t.source_backend or "").lower()
    is_exact_planar = "apex_planar" in sb_lower
    r0_non_e = sum(1 for c in (t.rows[0] if t.rows else []) if str(c or "").strip())
    sparse_r0 = eff_cols >= 2 and (r0_non_e / eff_cols) < 0.50
    empty_hdr_cells_pen = (
        -0.025 * min(4, eff_cols - r0_non_e)
        if (not is_exact_planar and eff_cols >= 6 and int(t.header_rows or 1) == 1 and r0_non_e < eff_cols)
        else 0.0
    )
    r0_penalty = (
        -0.20
        if (not is_exact_planar and sparse_r0 and eff_cols >= 6 and int(t.header_rows or 1) == 1)
        else (-0.08 if sparse_r0 else empty_hdr_cells_pen)
    )
    multi_hdr_bonus = 0.05 if (not sparse_r0 and t.header_rows > 1 and t.col_headers) else 0.0
    text_penalty = -0.08 if "text" in t.source_backend.lower() else 0.0
    # Penalize tables whose col-0 stub absorbed an adjacent numeric+parenthetical column
    body_rows = t.rows[max(1, int(t.header_rows or 1)) :]
    stub_merged_cnt = sum(
        1
        for r in body_rows
        if r and re.search(r"\s+\d+(?:\.\d+)?\s*\(\d+(?:\.\d+)?\)$", str(r[0] or "").strip())
    )
    stub_penalty = -0.08 if (len(body_rows) >= 3 and stub_merged_cnt / len(body_rows) >= 0.40) else 0.0
    is_rotated = 1 if ("_rotated" in t.source_backend and len(t.rows) >= 3) else 0
    rot_bonus = 0.06 if is_rotated else 0.0
    is_booktabs = 1 if "booktabs" in t.source_backend else 0
    is_pdfplumber = 1 if ("pdfplumber" in t.source_backend and "text" not in t.source_backend) else 0
    # Penalize tables with collapsed multi-unit headers (e.g. 2+ "(unit)" clauses in one header cell)
    collapsed_hdr_cnt = sum(
        1
        for h in (t.col_headers or (t.rows[0] if t.rows else []))
        if len(re.findall(r"[\(\[][A-Za-z0-9°Ωµ/%·.\-\s]{1,18}[\)\]]", str(h or ""))) >= 2
    )
    collapsed_penalty = -0.12 if collapsed_hdr_cnt >= 1 else 0.0
    shattered_cnt = sum(
        1
        for r in t.rows
        for c in range(len(r) - 1)
        if (
            (str(r[c] or "").count("(") > str(r[c] or "").count(")") and ")" in str(r[c + 1] or ""))
            or (str(r[c] or "").count("[") > str(r[c] or "").count("]") and "]" in str(r[c + 1] or ""))
        )
    )
    shattered_penalty = -0.20 * min(3, shattered_cnt)
    wrapped_penalty = 0.0
    if eff_cols >= 4 and len(body_rows) >= 3:
        sparse_body = sum(
            1
            for r in body_rows
            if sum(1 for c in r if str(c or "").strip()) <= max(1, eff_cols // 3)
        )
        if sparse_body / len(body_rows) >= 0.40:
            wrapped_penalty = -0.12
    if eff_cols >= 3 and len(body_rows) >= 8:
        cont_rows = 0
        for r in body_rows:
            c0 = str(r[0] if r else "").strip()
            ne = [str(c or "").strip() for c in r if str(c or "").strip()]
            lc_frac = (sum(1 for c in ne if c and c[0].islower()) / len(ne)) if ne else 0.0
            if not c0 or lc_frac >= 0.50:
                cont_rows += 1
        if cont_rows / len(body_rows) >= 0.45:
            wrapped_penalty = min(wrapped_penalty, -0.14)
    hdr_cnt = int(t.header_rows or 1)
    inflated_hdr_penalty = (
        -0.08
        if (hdr_cnt >= 4 and len(body_rows) <= 2) or (len(t.rows) >= 4 and hdr_cnt > max(2, len(t.rows) // 2))
        else 0.0
    )
    empty_hdr_row_penalty = (
        -0.10
        if any(not any(str(c or "").strip() for c in r) for r in t.rows[: min(hdr_cnt, len(t.rows))])
        else 0.0
    )
    empty_stub_penalty = 0.0
    if eff_cols >= 3 and len(body_rows) >= 3:
        empty_c0 = sum(1 for r in body_rows if not r or not str(r[0] or "").strip())
        if empty_c0 / len(body_rows) >= 0.65:
            empty_stub_penalty = -0.10
    sparse_cols_penalty = 0.0
    if max_cols >= 6 and len(t.rows) >= 3:
        mostly_empty_cols = sum(
            1
            for c_i in range(max_cols)
            if sum(1 for r in t.rows if c_i < len(r) and str(r[c_i] or "").strip()) / len(t.rows) <= 0.25
        )
        if mostly_empty_cols >= 2:
            sparse_cols_penalty = -0.10
    packed_cell_penalty = 0.0
    if not is_exact_planar and len(body_rows) >= 3 and eff_cols >= 2:
        packed_rows = sum(
            1
            for r in body_rows
            if any(
                len(re.findall(r"(?<![A-Za-z0-9./−-])[-−+]?\d+(?:\.\d+)?(?=\s|$)", str(c or "").strip())) >= 2
                and not re.search(r"[±–—/()]", str(c or ""))
                for c in r[1:]
            )
        )
        if packed_rows / len(body_rows) >= 0.40:
            packed_cell_penalty = -0.10
    is_structurally_clean = (
        shattered_cnt == 0
        and collapsed_hdr_cnt == 0
        and wrapped_penalty == 0.0
        and inflated_hdr_penalty == 0.0
        and empty_hdr_row_penalty == 0.0
        and packed_cell_penalty == 0.0
        and empty_stub_penalty == 0.0
        and sparse_cols_penalty == 0.0
    )
    if is_exact_planar and shattered_cnt == 0 and collapsed_hdr_cnt == 0 and empty_hdr_row_penalty == 0.0:
        grounding_bonus = 0.10
    elif is_structurally_clean and any(k in sb_lower for k in ("apex_tessellation", "apex_shaded", "tess", "vgrid")):
        grounding_bonus = 0.06
    else:
        grounding_bonus = 0.0
    cell_count = len(t.rows) * eff_cols
    return (
        q
        + multi_hdr_bonus
        + col_bonus
        + text_penalty
        + stub_penalty
        + rot_bonus
        + collapsed_penalty
        + r0_penalty
        + shattered_penalty
        + wrapped_penalty
        + inflated_hdr_penalty
        + empty_hdr_row_penalty
        + empty_stub_penalty
        + sparse_cols_penalty
        + packed_cell_penalty
        + grounding_bonus,
        is_booktabs,
        is_pdfplumber,
        cell_count,
    )


def _deduplicate_page_tables(
    tables: list[TableNode],
    page_width: float,
    page_height: float,
) -> list[TableNode]:
    """Deduplicate and fuse candidate TableNodes on a single page by IoU/Jaccard/containment."""
    max_page_dim = max(page_width, page_height)
    valid = [
        t
        for t in tables
        if t.rows
        and any(c for r in t.rows for c in r)
        and (
            t.bbox is None
            or (
                (t.bbox[2] - t.bbox[0]) >= 45.0
                and (t.bbox[3] - t.bbox[1]) >= 16.0
                and t.bbox[1] >= -20.0
                and t.bbox[3] <= (max_page_dim if "_rotated" in (t.source_backend or "") else page_height) + 24.0
            )
        )
        and is_plausible_table(
            t.rows,
            source_backend=t.source_backend,
            page_num=t.page,
            bbox=t.bbox,
            page_height=page_height,
        )
    ]
    if not valid:
        return []

    compacted_valid: list[TableNode] = []
    for t in valid:
        _compact_empty_rows_and_cols(t)
        if not t.rows or len(t.rows) < 2 or max((len(r) for r in t.rows), default=0) < 2:
            continue
        t.confidence = max(0.05, table_quality_score(t.rows))
        _ensure_table_cells(t, page_width, page_height)
        compacted_valid.append(t)
    valid = compacted_valid
    if not valid:
        return []

    ranked = sorted(valid, key=_table_rank_key, reverse=True)

    kept: list[TableNode] = []
    for cand in ranked:
        duplicate_of: TableNode | None = None
        for existing in kept:
            iou = bbox_iou(cand.bbox, existing.bbox)
            jac = table_cell_jaccard(cand.rows, existing.rows)
            cont_cand = bbox_containment(cand.bbox, existing.bbox)
            cont_exist = bbox_containment(existing.bbox, cand.bbox)
            has_spatial_overlap = (
                cand.bbox is None
                or existing.bbox is None
                or iou >= 0.05
                or cont_cand >= 0.15
                or cont_exist >= 0.15
            )
            if iou >= 0.45 or cont_cand >= 0.70 or cont_exist >= 0.70 or (jac >= 0.55 and has_spatial_overlap):
                duplicate_of = existing
                break
        if duplicate_of is None:
            kept.append(cand)
        else:
            # Never let a small high-fill inner slice shadow a much larger enclosing table,
            # but never let a severely lower-ranked or over-split candidate overwrite an exact planar grid.
            cand_rows = len(cand.rows)
            dup_rows = len(duplicate_of.rows)
            cand_cols = max((len(r) for r in cand.rows), default=0)
            dup_cols = max((len(r) for r in duplicate_of.rows), default=0)
            dup_is_planar = "apex_planar" in (duplicate_of.source_backend or "").lower()
            dup_is_header_only_planar = dup_is_planar and dup_rows <= 2
            rank_gap = _table_rank_key(duplicate_of)[0] - _table_rank_key(cand)[0]
            can_replace = (
                (dup_is_header_only_planar and cand_rows >= dup_rows + 2 and cand.confidence >= 0.65)
                or (
                    rank_gap <= 0.28
                    and (
                        (
                            bbox_containment(duplicate_of.bbox, cand.bbox) >= 0.85
                            and (
                                (cand_rows >= max(dup_rows + 4, 2 * dup_rows) and cand.confidence >= 0.70 and not dup_is_planar)
                                or (
                                    cand_cols > dup_cols
                                    and cand_rows >= int(0.8 * dup_rows)
                                    and cand.confidence >= 0.55
                                    and not dup_is_planar
                                )
                            )
                        )
                        or (
                            not dup_is_planar
                            and cand_cols >= dup_cols + 2
                            and cand_rows >= int(0.75 * dup_rows)
                            and cand.confidence >= 0.55
                        )
                    )
                )
            )
            if can_replace:
                idx_dup = kept.index(duplicate_of)
                kept[idx_dup] = cand
                # Prune any other smaller slices in `kept` now strictly contained inside the expanded `cand`
                if cand.bbox is not None:
                    kept = [
                        k_t
                        for k_t in kept
                        if k_t is cand
                        or k_t.bbox is None
                        or bbox_containment(k_t.bbox, cand.bbox) < 0.70
                    ]
                continue
            if duplicate_of.bbox is None and cand.bbox is not None:
                duplicate_of.bbox = cand.bbox
                _ensure_table_cells(duplicate_of, page_width, page_height)
            if duplicate_of.header_rows <= 1 and cand.header_rows > 1 and cand.col_headers:
                if len(cand.rows) == len(duplicate_of.rows):
                    duplicate_of.header_rows = cand.header_rows
                    duplicate_of.col_headers = list(cand.col_headers)
                    _ensure_table_cells(duplicate_of, page_width, page_height)

    kept.sort(
        key=lambda t: (
            t.bbox[1] if t.bbox is not None else float("inf"),
            t.bbox[0] if t.bbox is not None else 0.0,
        )
    )
    return kept


def _node_overlaps_any_table(node: GraphNode, tables: list[TableNode]) -> bool:
    """Return True if a non-caption prose node lies inside any table's spatial bounding box."""
    if node.bbox is None or not tables:
        return False
    if node.kind in {"caption", "header", "footer"} or _CAPTION_RE.match(node.text.strip()):
        return False

    nx0, ny0, nx1, ny1 = node.bbox
    cx = 0.5 * (nx0 + nx1)
    cy = 0.5 * (ny0 + ny1)

    for tbl in tables:
        if tbl.bbox is None:
            continue
        tx0, ty0, tx1, ty1 = tbl.bbox
        if bbox_containment(node.bbox, tbl.bbox) >= 0.45:
            return True
        if tx0 <= cx <= tx1 and ty0 <= cy <= ty1:
            return True
    return False


def _norm_row(row: Sequence[str]) -> list[str]:
    return [" ".join(str(cell).strip().lower().split()) for cell in row]


def _vertical_distance(b1: BBox | None, b2: BBox | None) -> float:
    if b1 is None or b2 is None:
        return float("inf")
    if b1[3] <= b2[1]:
        return b2[1] - b1[3]
    if b2[3] <= b1[1]:
        return b1[1] - b2[3]
    return min(abs(b1[3] - b2[1]), abs(b2[3] - b1[1]))


def _order_layout_with_narrow_gutter_support(
    items: list[LayoutItem],
    page_width: float,
    page_height: float,
) -> tuple[list[LayoutItem], int]:
    """Run XY-Cut++, upgrading to narrow-gutter XY-Cut++ if a ``7.5-10pt`` column gutter exists."""
    base_items = [
        LayoutItem(it.kind, it.bbox, it.line_count, it.payload, it.column, it.is_float)
        for it in items
    ]
    ordered, cols = order_layout_items_xycut(base_items, page_width, page_height)

    narrow_items = [
        LayoutItem(it.kind, it.bbox, it.line_count, it.payload, it.column, it.is_float)
        for it in items
    ]
    n_ordered, n_cols = order_layout_items_xycut(
        narrow_items,
        page_width,
        page_height,
        min_gap_px=7.5,
        min_gap_ratio=0.012,
    )
    if n_cols >= 2:
        def _col_transitions(seq: list[LayoutItem]) -> int:
            prev_c: int | None = None
            transitions = 0
            for it in seq:
                if it.column is not None and prev_c is not None and it.column != prev_c:
                    transitions += 1
                if it.column is not None:
                    prev_c = it.column
            return transitions

        if cols < 2 or _col_transitions(n_ordered) <= _col_transitions(ordered):
            return n_ordered, n_cols
    return ordered, cols


def _resync_spans_after_normalization(
    node: GraphNode,
    *,
    decimal_comma: str,
) -> None:
    """Resynchronize ``SpanNode.char_start`` / ``char_end`` with normalized ``node.text``."""
    if not node.spans or not node.text:
        return

    full_text = node.text
    n_len = len(full_text)
    cursor = 0

    for sp in node.spans:
        raw_sp = sp.text.strip()
        if not raw_sp:
            sp.char_start = min(cursor, n_len)
            sp.char_end = sp.char_start
            continue

        norm_sp = normalize_markdown(raw_sp, decimal_comma=decimal_comma).strip()
        candidates = []
        if norm_sp:
            candidates.append(norm_sp)
        if raw_sp not in candidates:
            candidates.append(raw_sp)
        sub_tokens = norm_sp.split() if norm_sp else raw_sp.split()

        matched_start: int | None = None
        matched_end: int | None = None

        for cand in candidates:
            idx = full_text.find(cand, cursor)
            if idx == -1 and cursor > 0:
                idx = full_text.find(cand, max(0, cursor - 8))
            if idx != -1:
                matched_start = idx
                matched_end = idx + len(cand)
                break

        if matched_start is None and len(sub_tokens) >= 2:
            first_tok = sub_tokens[0]
            last_tok = sub_tokens[-1]
            idx_first = full_text.find(first_tok, cursor)
            if idx_first != -1:
                idx_last = full_text.find(last_tok, idx_first + len(first_tok))
                if idx_last != -1 and (idx_last - idx_first) <= len(norm_sp) + 8:
                    matched_start = idx_first
                    matched_end = idx_last + len(last_tok)

        if matched_start is not None and matched_end is not None:
            sp.char_start = matched_start
            sp.char_end = matched_end
            sp.text = full_text[matched_start:matched_end]
            cursor = matched_end
        else:
            est_len = max(1, len(norm_sp or raw_sp))
            s_idx = min(cursor, max(0, n_len - 1))
            e_idx = min(n_len, s_idx + est_len)
            sp.char_start = s_idx
            sp.char_end = e_idx
            cursor = e_idx


def _slice_non_overlapping_table_tail(
    node: GraphNode,
    tables: Sequence[TableNode],
) -> GraphNode | None:
    """When a PDF text block straddles a table's bottom edge (e.g. table cells + footnote merged
    into one PyMuPDF TextBlock), preserve the non-overlapping footnote spans cleanly below the table."""
    if node.bbox is None or not node.spans or node.kind in {"header", "footer", "heading"}:
        return None
    overlapping_y1s = [
        t.bbox[3]
        for t in tables
        if t.bbox is not None
        and min(node.bbox[2], t.bbox[2]) > max(node.bbox[0], t.bbox[0]) + 10.0
        and min(node.bbox[3], t.bbox[3]) > max(node.bbox[1], t.bbox[1]) + 4.0
    ]
    if not overlapping_y1s:
        return None
    cutoff_y = max(overlapping_y1s)
    if node.bbox[3] <= cutoff_y + 8.0:
        return None
    tail_spans = [
        sp
        for sp in node.spans
        if sp.bbox is not None and sp.bbox[1] >= cutoff_y - 2.0 and sp.text.strip()
    ]
    if not tail_spans:
        return None
    from dataclasses import replace as _dc_replace

    rebuilt_parts: list[str] = []
    new_spans = []
    cursor = 0
    for idx_s, sp in enumerate(tail_spans):
        txt_s = sp.text
        if idx_s > 0:
            prev_sp = tail_spans[idx_s - 1]
            same_line = (
                prev_sp.bbox is not None
                and sp.bbox is not None
                and abs(prev_sp.bbox[1] - sp.bbox[1]) <= 4.0
            )
            sep = " " if same_line else "\n"
            if rebuilt_parts and not rebuilt_parts[-1].endswith((" ", "\n")) and not txt_s.startswith((" ", "\n")):
                rebuilt_parts.append(sep)
                cursor += len(sep)
        start_c = cursor
        rebuilt_parts.append(txt_s)
        cursor += len(txt_s)
        new_spans.append(_dc_replace(sp, char_start=start_c, char_end=cursor))
    tail_text = "".join(rebuilt_parts).strip()
    if len(tail_text) < 8:
        return None
    tail_bbox = union_bboxes([sp.bbox for sp in new_spans if sp.bbox is not None])
    return GraphNode(
        node_id=f"{node.node_id}_tail",
        kind="paragraph",
        page=node.page,
        text=tail_text,
        bbox=tail_bbox,
        reading_order=node.reading_order,
        column=node.column,
        confidence=node.confidence,
        source_backend=node.source_backend,
        spans=new_spans,
        metadata=dict(node.metadata),
    )


def _stitch_same_page_split_tables(
    tables: list[TableNode],
    prose_nodes: Sequence[GraphNode],
    page_width: float,
    page_height: float,
) -> list[TableNode]:
    """Stitch vertically adjacent split halves of a single table separated by an internal rule."""
    if len(tables) < 2:
        return tables
    from ..layout.tables import _is_numeric_phrase

    ordered = sorted(tables, key=lambda t: (t.bbox[1] if t.bbox else 0.0, t.bbox[0] if t.bbox else 0.0))
    merged: list[TableNode] = [ordered[0]]
    for cur in ordered[1:]:
        prev = merged[-1]
        if prev.bbox is None or cur.bbox is None or not prev.rows or not cur.rows:
            merged.append(cur)
            continue
        v_gap = cur.bbox[1] - prev.bbox[3]
        right_aligned = abs(cur.bbox[2] - prev.bbox[2]) <= 20.0
        within_x = cur.bbox[0] >= prev.bbox[0] - 20.0 and cur.bbox[2] <= prev.bbox[2] + 20.0
        n_prev = max((len(r) for r in prev.rows), default=0)
        n_cur = max((len(r) for r in cur.rows), default=0)
        cols_compat = n_prev >= 3 and (n_cur == n_prev or n_cur == n_prev - 1)
        # Require row 0 of lower table to be numeric data (no column header of its own)
        r0_num_cnt = sum(1 for c in cur.rows[0] if _is_numeric_phrase(str(c or "")))
        has_cap_between = any(
            n.bbox is not None
            and prev.bbox[3] - 2.0 <= n.bbox[1] <= cur.bbox[1] + 2.0
            and _TABLE_CAPTION_RE.match(n.text.strip())
            for n in prose_nodes
        )
        is_adjacent = 0.0 <= v_gap <= 24.0
        is_overlapping_cont = (
            v_gap < 0.0
            and cur.bbox[1] > prev.bbox[1] + 8.0
            and cur.bbox[3] > prev.bbox[3] + 12.0
        )
        if (is_adjacent or is_overlapping_cont) and right_aligned and within_x and cols_compat and r0_num_cnt >= 2 and not has_cap_between:
            pad_left = n_prev - n_cur
            _ensure_table_cells(prev, page_width, page_height)
            _ensure_table_cells(cur, page_width, page_height)
            # Determine which rows of `cur` are strictly below `prev.bbox[3]` (skip duplicated overlap rows)
            row_y0: dict[int, float] = {}
            for cell in cur.cells:
                if cell.bbox is not None:
                    row_y0[cell.row] = min(row_y0.get(cell.row, cell.bbox[1]), cell.bbox[1])
            prev_row_sigs = {tuple(str(c or "").strip().lower() for c in r[-n_cur:]) for r in prev.rows}
            keep_cur_rows: list[int] = []
            for r_idx_c, r_val in enumerate(cur.rows):
                if is_overlapping_cont:
                    ry = row_y0.get(r_idx_c)
                    sig = tuple(str(c or "").strip().lower() for c in r_val[:n_cur])
                    if (ry is not None and ry < prev.bbox[3] - 2.0) or sig in prev_row_sigs:
                        continue
                keep_cur_rows.append(r_idx_c)
            if not keep_cur_rows:
                continue
            row_map = {old_r: len(prev.rows) + idx_new for idx_new, old_r in enumerate(keep_cur_rows)}
            for old_r in keep_cur_rows:
                prev.rows.append(([""] * pad_left) + list(cur.rows[old_r]))
            for cell in cur.cells:
                if cell.row not in row_map:
                    continue
                prev.cells.append(
                    TableCellNode(
                        row=row_map[cell.row],
                        col=cell.col + pad_left,
                        text=cell.text,
                        bbox=cell.bbox,
                        is_header=False,
                        colspan=cell.colspan,
                        rowspan=cell.rowspan,
                        confidence=cell.confidence,
                    )
                )
            prev.bbox = union_bboxes([prev.bbox, cur.bbox])
            prev.confidence = max(0.05, table_quality_score(prev.rows))
        else:
            merged.append(cur)
    return merged


def fuse_and_order_graph(
    graph: DocumentGraph,
    *,
    si_normalize: bool = True,
    decimal_comma: str = "auto",
    stitch_tables: bool = True,
) -> DocumentGraph:
    """Run spatial BBox table fusion, multi-page stitching, caption linking, XY-cut, and SI normalization."""
    page_summaries_by_num = {ps.page: ps for ps in graph.page_summaries}
    page_heights: dict[int, float] = dict(graph.metadata.get("page_heights", {}))
    page_widths: dict[int, float] = dict(graph.metadata.get("page_widths", {}))
    for ps in graph.page_summaries:
        page_heights.setdefault(ps.page, ps.height or 792.0)
        page_widths.setdefault(ps.page, ps.width or 612.0)

    all_pages = sorted(
        set(page_summaries_by_num.keys())
        | {n.page for n in graph.nodes}
        | {t.page for t in graph.tables}
    )

    tables_by_page: dict[int, list[TableNode]] = defaultdict(list)
    seen_table_ids: set[int] = set()
    for t in graph.tables:
        tables_by_page[t.page].append(t)
        seen_table_ids.add(id(t))
    for n in graph.nodes:
        if n.kind == "table" and n.table is not None and id(n.table) not in seen_table_ids:
            tables_by_page[n.page].append(n.table)
            seen_table_ids.add(id(n.table))

    non_table_nodes_by_page: dict[int, list[GraphNode]] = defaultdict(list)
    for n in graph.nodes:
        if n.kind != "table":
            non_table_nodes_by_page[n.page].append(n)

    # Step 1: Spatial BBox table deduplication & prose pruning per page.
    fused_tables_by_page: dict[int, list[TableNode]] = {}
    pruned_prose_by_page: dict[int, list[GraphNode]] = {}

    from ..layout.tables import apply_row_role_structure

    for p in all_pages:
        pw = page_widths.get(p, 612.0)
        ph = page_heights.get(p, 792.0)
        dedup_tables = _deduplicate_page_tables(tables_by_page.get(p, []), pw, ph)
        dedup_tables = _stitch_same_page_split_tables(
            dedup_tables, non_table_nodes_by_page.get(p, []), pw, ph
        )
        for tbl in dedup_tables:
            apply_row_role_structure(tbl)
        fused_tables_by_page[p] = dedup_tables

        surviving_prose: list[GraphNode] = []
        for n in non_table_nodes_by_page.get(p, []):
            if _node_overlaps_any_table(n, dedup_tables):
                tail_node = _slice_non_overlapping_table_tail(n, dedup_tables)
                if tail_node is not None:
                    surviving_prose.append(tail_node)
                continue
            surviving_prose.append(n)
        pruned_prose_by_page[p] = surviving_prose

    # Step 2: Multi-page table stitching in the graph.
    new_edges: list[GraphEdge] = [
        e for e in graph.edges if e.relation not in ("reading_next", "caption_of", "continued_table")
    ]
    stitched_count = 0

    if stitch_tables and len(all_pages) >= 2:
        carried: tuple[TableNode, BBox, int] | None = None

        for idx in range(len(all_pages) - 1):
            p_curr = all_pages[idx]
            p_next = all_pages[idx + 1]
            if p_next != p_curr + 1:
                carried = None
                continue

            h_curr = page_heights.get(p_curr, 792.0)
            h_next = page_heights.get(p_next, 792.0)
            if h_curr <= 0.0 or h_next <= 0.0:
                carried = None
                continue

            curr_tables = fused_tables_by_page.get(p_curr, [])
            next_tables = fused_tables_by_page.get(p_next, [])

            anchor_tb: TableNode | None = None
            anchor_tail_bbox: BBox | None = None
            if curr_tables:
                anchor_tb = curr_tables[-1]
                anchor_tail_bbox = anchor_tb.bbox
            elif carried is not None and carried[2] == p_curr:
                anchor_tb, anchor_tail_bbox, _ = carried

            if (
                anchor_tb is None
                or anchor_tail_bbox is None
                or not anchor_tb.rows
                or not next_tables
            ):
                carried = None
                continue

            cont_tb = next_tables[0]
            if cont_tb.bbox is None or not cont_tb.rows:
                carried = None
                continue

            above_texts = [
                n.text
                for n in pruned_prose_by_page.get(p_next, [])
                if n.kind not in {"header", "footer"}
                and (n.bbox is None or n.bbox[1] <= cont_tb.bbox[1] + 25.0)
            ]
            if cont_tb.caption:
                above_texts.append(cont_tb.caption)
            has_continued = any(_CONTINUED_RE.search(txt) for txt in above_texts)

            if (not has_continued and anchor_tail_bbox[3] < 0.68 * h_curr) or cont_tb.bbox[1] > 0.35 * h_next:
                carried = None
                continue

            prev_cols = max((len(r) for r in anchor_tb.rows), default=0)
            next_cols = max((len(r) for r in cont_tb.rows), default=0)
            if prev_cols < 2 or prev_cols != next_cols:
                carried = None
                continue

            anchor_hdr_n = max(1, min(anchor_tb.header_rows, len(anchor_tb.rows)))
            multi_hdr_repeat = (
                anchor_hdr_n > 1
                and len(cont_tb.rows) >= anchor_hdr_n
                and [_norm_row(r) for r in cont_tb.rows[:anchor_hdr_n]]
                == [_norm_row(r) for r in anchor_tb.rows[:anchor_hdr_n]]
            )
            norm_a0 = _norm_row(anchor_tb.rows[0])
            norm_c0 = _norm_row(cont_tb.rows[0])
            single_hdr_repeat = norm_c0 == norm_a0
            if not single_hdr_repeat and prev_cols >= 3 and len(norm_a0) == len(norm_c0):
                non_e_pairs = [(a, b) for a, b in zip(norm_a0, norm_c0) if a or b]
                if len(non_e_pairs) >= 2:
                    matches = sum(1 for a, b in non_e_pairs if a == b)
                    if matches / len(non_e_pairs) >= 0.75:
                        single_hdr_repeat = True

            if not (multi_hdr_repeat or single_hdr_repeat or has_continued):
                carried = None
                continue

            row_offset = len(anchor_tb.rows)
            start_row_in_cont = anchor_hdr_n if multi_hdr_repeat else (1 if single_hdr_repeat else 0)
            cont_rows_to_add = cont_tb.rows[start_row_in_cont:]

            _ensure_table_cells(cont_tb, page_widths.get(p_next, 612.0), h_next)
            for cell in cont_tb.cells:
                if cell.row < start_row_in_cont:
                    continue
                new_r = row_offset + (cell.row - start_row_in_cont)
                anchor_tb.cells.append(
                    TableCellNode(
                        row=new_r,
                        col=cell.col,
                        text=cell.text,
                        bbox=cell.bbox,
                        is_header=False,
                        colspan=cell.colspan,
                        rowspan=cell.rowspan,
                        confidence=cell.confidence,
                        page=cell.page if cell.page is not None else p_next,
                    )
                )

            anchor_tb.rows = list(anchor_tb.rows) + list(cont_rows_to_add)
            anchor_tb.confidence = max(0.05, table_quality_score(anchor_tb.rows))
            if not anchor_tb.stitched_pages:
                anchor_tb.stitched_pages = [anchor_tb.page, p_next]
            elif p_next not in anchor_tb.stitched_pages:
                anchor_tb.stitched_pages.append(p_next)
            stitched_count += 1

            new_edges.append(
                GraphEdge(
                    source_id=anchor_tb.node_id,
                    target_id=cont_tb.node_id,
                    relation="continued_table",
                    confidence=min(anchor_tb.confidence, cont_tb.confidence),
                )
            )

            cont_tail_bbox = cont_tb.bbox
            next_tables.pop(0)

            pruned_prose_by_page[p_next] = [
                n
                for n in pruned_prose_by_page.get(p_next, [])
                if not (
                    _CONTINUED_RE.search(n.text)
                    and _TABLE_CAPTION_RE.match(n.text.strip())
                    and n.bbox is not None
                    and n.bbox[1] <= cont_tail_bbox[1] + 25.0
                )
            ]

            if not next_tables and cont_tail_bbox[3] >= 0.68 * h_next:
                carried = (anchor_tb, cont_tail_bbox, p_next)
            else:
                carried = None

    # Step 3: Caption-to-table / image linking (GraphEdge(relation="caption_of")).
    for p in all_pages:
        page_prose = pruned_prose_by_page.get(p, [])
        page_tables = fused_tables_by_page.get(p, [])
        page_images = [n for n in page_prose if n.kind == "image"]

        for n in page_prose:
            if n.kind in {"header", "footer"}:
                continue
            txt_stripped = n.text.strip()
            if n.kind == "caption" or _CAPTION_RE.match(txt_stripped):
                n.kind = "caption"
                if _TABLE_CAPTION_RE.match(txt_stripped) and page_tables:
                    nearest_tbl = min(
                        page_tables,
                        key=lambda t: _vertical_distance(n.bbox, t.bbox),
                    )
                    nearest_tbl.caption = txt_stripped
                    nearest_tbl.caption_node_id = n.node_id
                    new_edges.append(
                        GraphEdge(
                            source_id=n.node_id,
                            target_id=nearest_tbl.node_id,
                            relation="caption_of",
                            confidence=min(n.confidence, nearest_tbl.confidence),
                        )
                    )
                elif _FIG_CAPTION_RE.match(txt_stripped) and page_images:
                    nearest_img = min(
                        page_images,
                        key=lambda im: _vertical_distance(n.bbox, im.bbox),
                    )
                    new_edges.append(
                        GraphEdge(
                            source_id=n.node_id,
                            target_id=nearest_img.node_id,
                            relation="caption_of",
                            confidence=min(n.confidence, nearest_img.confidence),
                        )
                    )

    # Step 3.5: Footnote-to-cell hyperedges & universal table footnote attachment.
    from ..layout.table_footnotes import attach_footnotes_from_graph_nodes

    def _cell_id(table_id: str, row: Any, col: Any) -> str | None:
        if row is None or col is None:
            return None
        return f"{table_id}:r{row}c{col}"

    seen_footnote_edges: set[tuple[str, str]] = set()
    for p in all_pages:
        page_prose = pruned_prose_by_page.get(p, [])
        for table in fused_tables_by_page.get(p, []):
            attach_footnotes_from_graph_nodes(table, page_prose)
            note_edges = table.metadata.get("footnote_edges") or []
            if not note_edges:
                continue
            for note_edge in note_edges:
                note_text = " ".join(str(note_edge.get("text") or "").split())
                if not note_text:
                    continue
                source_id = _cell_id(table.node_id, note_edge.get("row"), note_edge.get("col"))
                target = next(
                    (
                        n
                        for n in page_prose
                        if n.kind not in {"header", "footer"}
                        and note_text in " ".join(n.text.split())
                    ),
                    None,
                )
                if source_id is None and target is None:
                    continue
                if (source_id or table.node_id, target.node_id if target else "") in seen_footnote_edges:
                    continue
                if target is None:
                    continue
                seen_footnote_edges.add((source_id or table.node_id, target.node_id))
                new_edges.append(
                    GraphEdge(
                        source_id=source_id or table.node_id,
                        target_id=target.node_id,
                        relation="annotated_by",
                        confidence=min(table.confidence, target.confidence),
                    )
                )
                if source_id is not None:
                    for cell in table.cells:
                        if (
                            cell.row == note_edge.get("row")
                            and cell.col == note_edge.get("col")
                        ):
                            if source_id not in cell.metadata.setdefault("cell_id", []):
                                cell.metadata["cell_id"].append(source_id)
                            if target.node_id not in cell.metadata.setdefault("annotated_by", []):
                                cell.metadata["annotated_by"].append(target.node_id)

    # Step 4 & Step 5: SI normalization (preserving header_rows & normalizing col_headers) + XY-Cut.
    final_nodes: list[GraphNode] = []
    final_tables: list[TableNode] = []

    for p in all_pages:
        pw = page_widths.get(p, 612.0)
        ph = page_heights.get(p, 792.0)
        page_prose = pruned_prose_by_page.get(p, [])
        page_tables = fused_tables_by_page.get(p, [])

        if si_normalize:
            for n in page_prose:
                if n.kind in {"header", "footer"}:
                    continue
                n.text = normalize_markdown(n.text, decimal_comma=decimal_comma)
                _resync_spans_after_normalization(n, decimal_comma=decimal_comma)

            for t in page_tables:
                preserved_hdr_rows = max(1, int(t.header_rows or 1))
                t.rows = normalize_table(t.rows, decimal_comma=decimal_comma)
                t.header_rows = preserved_hdr_rows
                if t.col_headers:
                    t.col_headers = [
                        normalize_table_cell(c, decimal_comma=decimal_comma)
                        for c in t.col_headers
                    ]
                elif t.rows:
                    t.col_headers = list(t.rows[0])
                if t.caption:
                    t.caption = normalize_markdown(t.caption, decimal_comma=decimal_comma)
                _ensure_table_cells(t, pw, ph)
                for cell in t.cells:
                    cell.text = normalize_table_cell(cell.text, decimal_comma=decimal_comma)
        else:
            for t in page_tables:
                if not t.col_headers and t.rows:
                    t.col_headers = list(t.rows[0])
                _ensure_table_cells(t, pw, ph)

        page_headers = sorted(
            (n for n in page_prose if n.kind == "header"),
            key=lambda n: (n.bbox[1] if n.bbox else 0.0, n.bbox[0] if n.bbox else 0.0),
        )
        page_footers = sorted(
            (n for n in page_prose if n.kind == "footer"),
            key=lambda n: (n.bbox[1] if n.bbox else ph, n.bbox[0] if n.bbox else 0.0),
        )
        body_nodes = [n for n in page_prose if n.kind not in {"header", "footer"}]

        for t in page_tables:
            final_tables.append(t)
            t_node = GraphNode(
                node_id=t.node_id,
                kind="table",
                page=p,
                text=t.to_markdown(),
                bbox=t.bbox,
                reading_order=0,
                confidence=t.confidence,
                source_backend=t.source_backend,
                table=t,
            )
            body_nodes.append(t_node)

        layout_items: list[LayoutItem] = []
        for n in body_nodes:
            item_kind = "table" if n.kind == "table" else "text"
            item_bbox: BBox = n.bbox if n.bbox is not None else (0.0, 0.0, 0.0, 0.0)
            line_cnt = (
                max(len(n.table.rows), 1)
                if (n.kind == "table" and n.table is not None)
                else max(n.text.count("\n") + 1, 1)
            )
            layout_items.append(
                LayoutItem(
                    kind=item_kind,
                    bbox=item_bbox,
                    line_count=line_cnt,
                    payload=n,
                    column=n.column,
                    is_float=(n.kind in {"table", "caption", "image"}),
                )
            )

        ordered_items, cols_detected = _order_layout_with_narrow_gutter_support(
            layout_items, pw, ph
        )

        ordered_body_nodes: list[GraphNode] = []
        for item in ordered_items:
            gnode: GraphNode = item.payload
            if item.column is not None:
                gnode.column = item.column
            ordered_body_nodes.append(gnode)

        ordered_page_nodes = page_headers + ordered_body_nodes + page_footers
        for order_idx, gnode in enumerate(ordered_page_nodes):
            gnode.reading_order = order_idx

        for k in range(len(ordered_body_nodes) - 1):
            new_edges.append(
                GraphEdge(
                    source_id=ordered_body_nodes[k].node_id,
                    target_id=ordered_body_nodes[k + 1].node_id,
                    relation="reading_next",
                    confidence=1.0,
                )
            )

        final_nodes.extend(ordered_page_nodes)

        ps = page_summaries_by_num.get(p)
        if ps is not None:
            ps.columns_detected = max(ps.columns_detected, cols_detected)
            ps.table_count = len(page_tables)
            page_text = "\n\n".join(n.text for n in ordered_body_nodes if n.text)
            ps.char_count = len(page_text)
            if ordered_body_nodes:
                ps.mean_confidence = sum(n.confidence for n in ordered_body_nodes) / len(
                    ordered_body_nodes
                )

    # Demote Table-of-Contents ("Contents" / "Table of Contents") duplicate heading runs on pages 1-4.
    _TOC_HDR_RE = re.compile(r"^(?:table\s+of\s+)?contents$", re.IGNORECASE)
    _TOC_TRAIL_PG_RE = re.compile(r"\s+\d{1,3}\s*$")
    toc_idx = next(
        (
            idx
            for idx, n in enumerate(final_nodes)
            if n.page <= 4 and n.kind == "heading" and _TOC_HDR_RE.match(n.text.strip())
        ),
        None,
    )
    if toc_idx is not None:
        toc_page = final_nodes[toc_idx].page
        later_headings_norm = {
            re.sub(r"\s+", " ", n.text.strip()).casefold()
            for n in final_nodes
            if n.page > toc_page and n.kind == "heading"
        }
        final_nodes[toc_idx].kind = "paragraph"
        for cand in final_nodes[toc_idx + 1 :]:
            if cand.page > toc_page + 1:
                break
            if cand.kind != "heading":
                continue
            norm_c = re.sub(r"\s+", " ", cand.text.strip()).casefold()
            has_pg_num = bool(_TOC_TRAIL_PG_RE.search(cand.text.strip()))
            if has_pg_num or norm_c in later_headings_norm:
                cand.kind = "paragraph"

    graph.nodes = final_nodes
    graph.tables = final_tables
    graph.edges = new_edges
    graph.metadata["stitched_tables"] = stitched_count
    return graph
