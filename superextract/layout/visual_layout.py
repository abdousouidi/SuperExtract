"""Dual-modality visual + vector layout fusion via lazy-loaded ``pymupdf.layout``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..graph.model import BBox, TableNode, bbox_containment, bbox_iou

_LAYOUT_ACTIVATED = False


@dataclass(frozen=True)
class VisualLayoutBox:
    """A single visual layout region predicted by ``pymupdf.layout``."""

    bbox: BBox
    label: str


@dataclass
class PageVisualLayout:
    """Visual layout regions for a single PDF page."""

    page: int
    boxes: list[VisualLayoutBox] = field(default_factory=list)

    def boxes_with_label(self, *labels: str) -> list[BBox]:
        wanted = frozenset(labels)
        return [b.bbox for b in self.boxes if b.label in wanted]


def analyze_page_visual_layout(page: Any, page_num: int) -> PageVisualLayout | None:
    """Run ``pymupdf.layout`` on ``page`` lazily; return ``None`` if unavailable."""
    global _LAYOUT_ACTIVATED
    try:
        import pymupdf.layout  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        if not _LAYOUT_ACTIVATED:
            pymupdf.layout.activate()
            _LAYOUT_ACTIVATED = True
        page.get_layout()
        raw_info = getattr(page, "layout_information", None) or []
    except Exception:
        return None

    boxes: list[VisualLayoutBox] = []
    for item in raw_info:
        if not isinstance(item, (list, tuple)) or len(item) < 5:
            continue
        try:
            bx0, by0, bx1, by1 = float(item[0]), float(item[1]), float(item[2]), float(item[3])
            lbl = str(item[4] or "").strip().lower()
        except (TypeError, ValueError):
            continue
        if lbl and bx1 > bx0 and by1 > by0:
            boxes.append(VisualLayoutBox(bbox=(bx0, by0, bx1, by1), label=lbl))
    try:
        if hasattr(page, "layout_information"):
            page.layout_information = None
    except Exception:
        pass
    return PageVisualLayout(page=page_num, boxes=boxes)


def apply_visual_layout_to_text_blocks(
    text_blocks: Sequence[Any],
    layout: PageVisualLayout | None,
) -> None:
    """Annotate ``TextBlock.metadata['visual_label']`` from overlapping visual boxes."""
    if layout is None or not layout.boxes or not text_blocks:
        return

    for blk in text_blocks:
        bb = getattr(blk, "bbox", None)
        if bb is None:
            continue
        best_lbl = ""
        best_score = 0.0
        for vbox in layout.boxes:
            cont = bbox_containment(bb, vbox.bbox)
            iou = bbox_iou(bb, vbox.bbox)
            score = max(cont, iou)
            if score > best_score:
                best_score = score
                best_lbl = vbox.label
        if best_lbl and best_score >= 0.45:
            blk.metadata["visual_label"] = best_lbl


def fuse_visual_table_boxes(
    page: Any,
    page_num: int,
    tables: list[TableNode],
    layout: PageVisualLayout | None,
    *,
    extract_clip_fn: Any | None = None,
    borderless_clip_fn: Any | None = None,
    tbl_cap_bboxes: Sequence[BBox] = (),
) -> tuple[list[TableNode], list[BBox]]:
    """Prune figure-picture false positives and recover/expand visual ``table`` regions.

    Returns ``(updated_tables, visual_table_targets)`` where ``visual_table_targets``
    lists visual ``table`` bboxes that still have incomplete native coverage (for
    ``SLANet_plus`` Table Jury escalation).
    """
    if layout is None or not layout.boxes:
        return tables, []

    visual_tables = layout.boxes_with_label("table")
    visual_pictures = layout.boxes_with_label("picture")
    visual_non_tables = layout.boxes_with_label(
        "page-header", "page-footer", "text", "list-item", "footnote", "picture", "section-header"
    )

    # 1. Prune uncaptioned candidate tables sitting inside a visual "picture" or non-table region
    kept: list[TableNode] = []
    for tbl in tables:
        tb = tbl.bbox
        if tb is None or "visual" in (tbl.source_backend or ""):
            kept.append(tbl)
            continue
        near_cap = any(
            min(abs(cb[1] - tb[3]), abs(tb[1] - cb[3])) <= 100.0
            and min(cb[2], tb[2]) > max(cb[0], tb[0]) - 50.0
            for cb in tbl_cap_bboxes
        )
        in_vis_tbl = any(
            bbox_iou(tb, vb) >= 0.20 or bbox_containment(tb, vb) >= 0.50
            for vb in visual_tables
        )
        if near_cap or in_vis_tbl:
            kept.append(tbl)
            continue

        sb_low = (tbl.source_backend or "").lower()
        max_c = max((len(r) for r in (tbl.rows or [])), default=0)
        tot_cells = sum(len(r) for r in (tbl.rows or []))
        non_e_cells = [str(c or "").strip() for r in (tbl.rows or []) for c in r if str(c or "").strip()]
        tot_words = sum(len(c.split()) for c in non_e_cells)
        is_rich_ruled = (
            ("pymupdf" in sb_low or "pdfplumber" in sb_low)
            and "booktabs" not in sb_low
            and "text" not in sb_low
            and len(tbl.rows or []) >= 3
            and max_c >= 3
            and (len(non_e_cells) / max(1, tot_cells)) >= 0.60
            and tot_words >= 10
        )
        in_picture = any(bbox_containment(tb, pb) >= 0.70 for pb in visual_pictures)
        if in_picture and not is_rich_ruled:
            continue

        if any(tag in sb_low for tag in ("booktabs", "visibility")):
            no_vis_tbl_overlap = all(
                bbox_iou(tb, vb) < 0.05 and bbox_containment(tb, vb) < 0.25
                for vb in visual_tables
            )
            in_non_tbl = any(bbox_containment(tb, nb) >= 0.70 for nb in visual_non_tables)
            if no_vis_tbl_overlap and in_non_tbl:
                continue

        kept.append(tbl)

    if not visual_tables:
        return kept, []

    # 2. Check coverage of every visual "table" region
    import re
    import pymupdf
    from .tables import is_plausible_table

    page_height = float(page.rect.height or 792.0)
    targets_for_jury: list[BBox] = []
    extra_tables: list[TableNode] = []

    def _is_valid_visual_candidate(cand: TableNode) -> bool:
        if not is_plausible_table(
            cand.rows,
            source_backend=cand.source_backend or "visual_layout",
            page_num=page_num,
            bbox=cand.bbox,
            page_height=page_height,
        ):
            return False
        if page_num == 1 and cand.rows and max((len(r) for r in cand.rows), default=0) == 2:
            near_cap = cand.bbox is not None and any(
                min(abs(cb[1] - cand.bbox[3]), abs(cand.bbox[1] - cb[3])) <= 100.0
                and min(cb[2], cand.bbox[2]) > max(cb[0], cand.bbox[0]) - 50.0
                for cb in tbl_cap_bboxes
            )
            if not near_cap and len(cand.rows) >= 2:
                c1_vals = [str(r[1] or "").strip() for r in cand.rows[1:] if len(r) > 1 and str(r[1] or "").strip()]
                if c1_vals:
                    c1_lens = sorted(len(v) for v in c1_vals)
                    med_len = c1_lens[len(c1_lens) // 2]
                    has_num_only = any(re.fullmatch(r"[-+−]?\d+(?:[.,]\d+)?%?", v) for v in c1_vals)
                    if med_len >= 45 and not has_num_only:
                        return False
        return True

    for vb in visual_tables:
        vx0, vy0, vx1, vy1 = vb
        vw = max(1.0, vx1 - vx0)
        vh = max(1.0, vy1 - vy0)

        if page_num == 1:
            near_cap_vb = any(
                min(abs(cb[1] - vy1), abs(vy0 - cb[3])) <= 100.0
                and min(cb[2], vx1) > max(cb[0], vx0) - 50.0
                for cb in tbl_cap_bboxes
            )
            if not near_cap_vb:
                try:
                    vb_txt = page.get_text("text", clip=pymupdf.Rect(vx0, vy0, vx1, vy1)) or ""
                except Exception:
                    vb_txt = ""
                if re.search(r"\bA\s*R\s*T\s*I\s*C\s*L\s*E\s+I\s*N\s*F\s*O\b", vb_txt, re.IGNORECASE) or (
                    re.search(r"\bA\s*B\s*S\s*T\s*R\s*A\s*C\s*T\b", vb_txt, re.IGNORECASE)
                    and re.search(r"\bKeywords?\s*:", vb_txt, re.IGNORECASE)
                ):
                    continue

        overlapping = [
            t
            for t in kept
            if t.bbox is not None
            and (bbox_iou(t.bbox, vb) >= 0.15 or bbox_containment(t.bbox, vb) >= 0.45)
        ]
        well_covered = False
        for t in overlapping:
            assert t.bbox is not None
            tw = max(0.0, t.bbox[2] - t.bbox[0])
            th = max(0.0, t.bbox[3] - t.bbox[1])
            if (
                tw >= 0.90 * vw
                and th >= 0.78 * vh
                and abs(t.bbox[0] - vx0) <= 20.0
                and abs(t.bbox[2] - vx1) <= 20.0
                and len(t.rows) >= 3
            ):
                well_covered = True
                break

        if well_covered:
            continue

        targets_for_jury.append(vb)
        clip_rect = pymupdf.Rect(max(0.0, vx0 - 4.0), max(0.0, vy0 - 4.0), vx1 + 4.0, vy1 + 4.0)
        if extract_clip_fn is not None:
            try:
                cands = extract_clip_fn(clip_rect)
                for c in cands:
                    c.source_backend = f"{c.source_backend}_visual" if c.source_backend else "visual_layout_native"
                    if _is_valid_visual_candidate(c):
                        extra_tables.append(c)
            except Exception:
                pass
        if borderless_clip_fn is not None:
            try:
                bcands = borderless_clip_fn(clip_rect, len(kept) + len(extra_tables))
                for c in bcands:
                    c.source_backend = f"{c.source_backend}_visual" if c.source_backend else "visual_borderless"
                    if _is_valid_visual_candidate(c):
                        extra_tables.append(c)
            except Exception:
                pass

    return kept + extra_tables, targets_for_jury


__all__ = [
    "PageVisualLayout",
    "VisualLayoutBox",
    "analyze_page_visual_layout",
    "apply_visual_layout_to_text_blocks",
    "fuse_visual_table_boxes",
]
