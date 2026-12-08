"""Vector/raster figure detection and text quarantine.

Plots are recognised from ink geometry (curves, diagonals, dense tick marks,
raster images) plus a nearby figure caption.  Ruled and booktabs tables are
protected by geometry (long axis-aligned rules, no curves/ticks) and by the
caller's table bboxes, so their text is never quarantined.  The module is
purely geometric: no paper names, axis labels, or domain vocabulary.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from ..graph.contracts_v2 import FigureRegion
from ..graph.model import BBox, SpanNode, union_bboxes
from ..utils.geometry import bbox_containment as _overlap_ratio, h_overlap as _ho

_CAPTION_RE = re.compile(
    r"^\s*(?:FIG(?:URE)?S?|Fig\.?)\s*\.?\s*[A-Z]?\d+\b", re.IGNORECASE
)
_NARRATIVE_RE = re.compile(
    r"^\s*(?:FIG(?:URE)?S?|Fig\.?)\s*\.?\s*[A-Z]?\d+[a-z]?\s+"
    r"(?:shows?|illustrates?|presents?|depicts?|displays?|compares?|summari[sz]es?|"
    r"reports?|reveals?|indicates?|demonstrates?|provides?|gives?)\b",
    re.IGNORECASE,
)
_NUMERIC_RE = re.compile(r"^[+\-−±]?\d+(?:[.,]\d+)?(?:[eE][+\-]?\d+)?%?$")
_SENTENCE_RE = re.compile(r"[.!?;:]\s*$")
_MAX_BOXES = 6000


@dataclass(frozen=True)
class InkBox:
    """A single vector/raster mark used for figure clustering."""

    bbox: BBox
    kind: str  # "c" curve, "d" diagonal, "t" tick, "f" fill, "i" image
    weight: int = 1


@dataclass
class _Cluster:
    """A connected group of ink marks with geometry-derived statistics."""

    boxes: list[InkBox]

    @property
    def bbox(self) -> BBox:
        return union_bboxes([b.bbox for b in self.boxes]) or (0.0, 0.0, 0.0, 0.0)

    def count(self, kind: str) -> int:
        return sum(b.weight for b in self.boxes if b.kind == kind)


def _is_white(color: Any) -> bool:
    if not isinstance(color, (tuple, list)) or len(color) < 3:
        return False
    try:
        return all(float(c) >= 0.97 for c in color[:3])
    except (TypeError, ValueError):
        return False


def _rect_bbox(rect: Any) -> BBox:
    return (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))


def _collect_ink(page: Any) -> tuple[list[InkBox], list[tuple[BBox, str]], list[BBox]]:
    """Return ink boxes, long rules, and raster image bboxes for one page.

    Raster images are collected first and kept unconditionally.  Vector marks
    are capped to the remaining budget so a dense plot can never evict the
    raster evidence for the same page.
    """
    rules: list[tuple[BBox, str]] = []
    images: list[BBox] = []
    try:
        for info in page.get_image_info() or []:
            raw = info.get("bbox")
            if raw is not None and len(raw) >= 4:
                box = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
                if box[2] > box[0] and box[3] > box[1]:
                    images.append(box)
    except Exception:
        pass
    vector: list[InkBox] = []
    cap = max(0, _MAX_BOXES - len(images))
    try:
        drawings = page.get_drawings() or []
    except Exception:
        drawings = []
    for drawing in drawings:
        fill = drawing.get("fill")
        white_fill = _is_white(fill)
        curve_count = 0
        curve_box: BBox | None = None
        for item in drawing.get("items", []):
            kind = item[0]
            if kind == "c":
                curve_count += 1
                if curve_box is None:
                    rect = drawing.get("rect")
                    if rect is not None:
                        curve_box = _rect_bbox(rect)
                continue
            if kind == "l":
                p0, p1 = item[1], item[2]
                dx, dy = abs(p0.x - p1.x), abs(p0.y - p1.y)
                box = (
                    min(p0.x, p1.x),
                    min(p0.y, p1.y),
                    max(p0.x, p1.x),
                    max(p0.y, p1.y),
                )
                if dx > 2.0 and dy > 2.0:
                    vector.append(InkBox(box, "d"))
                elif max(dx, dy) <= 8.0:
                    if max(dx, dy) >= 1.0:
                        vector.append(InkBox(box, "t"))
                elif dx >= 24.0 and dy <= 2.0:
                    rules.append((box, "h"))
                elif dy >= 24.0 and dx <= 2.0:
                    rules.append((box, "v"))
            elif kind == "re":
                rect = item[1]
                box = _rect_bbox(rect)
                width, height = rect.width, rect.height
                if height <= 3.0 and width >= 24.0:
                    rules.append((box, "h"))
                elif width <= 3.0 and height >= 24.0:
                    rules.append((box, "v"))
                elif fill is not None and not white_fill and width * height >= 6.0:
                    vector.append(InkBox(box, "f"))
            if len(vector) >= cap:
                break
        if curve_box is not None:
            vector.append(InkBox(curve_box, "c", weight=max(1, curve_count)))
        if len(vector) >= cap:
            break
    return vector[:cap] + [InkBox(box, "i") for box in images], rules, images


def _cluster_ink(boxes: Sequence[InkBox], gap: float = 14.0) -> list[_Cluster]:
    """Union ink boxes whose expanded bboxes intersect, using a y-sweep."""
    ordered = sorted(boxes, key=lambda b: (b.bbox[1], b.bbox[0]))
    n = len(ordered)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        ax0, ay0, ax1, ay1 = ordered[i].bbox
        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = ordered[j].bbox
            if by0 > ay1 + gap:
                break
            if ax0 - gap <= bx1 and bx0 - gap <= ax1 and ay0 - gap <= by1:
                union(i, j)

    groups: dict[int, list[InkBox]] = {}
    for idx, box in enumerate(ordered):
        groups.setdefault(find(idx), []).append(box)
    return [_Cluster(items) for items in groups.values()]


def _near(a: BBox, b: BBox, gap: float) -> bool:
    return (
        a[0] - gap <= b[2]
        and b[0] - gap <= a[2]
        and a[1] - gap <= b[3]
        and b[1] - gap <= a[3]
    )


def _caption_blocks(page: Any) -> list[tuple[BBox, str]]:
    out: list[tuple[BBox, str]] = []
    try:
        blocks = page.get_text("blocks") or []
    except Exception:
        return out
    for block in blocks:
        if len(block) < 5 or block[6] != 0:
            continue
        text = " ".join(str(block[4]).split())
        if not _CAPTION_RE.match(text):
            continue
        box = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
        out.append((box, text))
    return out


def _find_caption(
    cluster_box: BBox,
    captions: Sequence[tuple[BBox, str]],
    used: set[int],
    page_height: float,
) -> tuple[int, BBox, bool] | None:
    """Return (caption index, bbox, is_below) for the nearest figure caption."""
    best: tuple[float, int, BBox, bool] | None = None
    for idx, (box, _) in enumerate(captions):
        if idx in used:
            continue
        overlap = min(cluster_box[2], box[2]) - max(cluster_box[0], box[0])
        if overlap < 0.30 * max(1.0, min(cluster_box[2] - cluster_box[0], box[2] - box[0])):
            continue
        below = box[1] - cluster_box[3]
        above = cluster_box[1] - box[3]
        if 0.0 <= below <= min(140.0, 0.18 * page_height):
            score = below
            is_below = True
        elif 0.0 <= above <= min(140.0, 0.18 * page_height):
            score = above
            is_below = False
        else:
            continue
        if best is None or score < best[0]:
            best = (score, idx, box, is_below)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _expand_with_rules(box: BBox, rules: Sequence[tuple[BBox, str]], page_width: float) -> BBox:
    origin = box
    width = max(1.0, box[2] - box[0])
    current = box
    for rule_box, _ in rules:
        rule_width = rule_box[2] - rule_box[0]
        if rule_width > min(0.80 * page_width, max(1.45 * width, 230.0)):
            continue
        if _ho(box, rule_box) < 0.45 * min(width, max(1.0, rule_width)):
            continue
        if _near(box, rule_box, 38.0):
            current = union_bboxes([current, rule_box]) or current
    return current


def _expand_with_labels(box: BBox, spans: Sequence[Any]) -> BBox:
    origin = box
    current = box
    for span in spans:
        text = str(getattr(span, "text", "")).strip()
        if not text:
            continue
        if len(text) > 32 and not _NUMERIC_RE.match(text):
            continue
        if _near(origin, span.bbox, 22.0):
            current = union_bboxes([current, span.bbox]) or current
    return current


def _page_spans(page: Any, page_number: int) -> list[Any]:
    try:
        from .visibility_grid import collect_spans

        return collect_spans(page, page_number)
    except Exception:
        return []


def _looks_tabular(spans: Sequence[Any], box: BBox) -> bool:
    """True when the region holds at least three rows aligned on shared column starts."""
    rows: list[list[Any]] = []
    centers: list[float] = []
    for span in sorted(spans, key=lambda s: (s.bbox[1], s.bbox[0])):
        sb = getattr(span, "bbox", None)
        if sb is None:
            continue
        cx, cy = 0.5 * (sb[0] + sb[2]), 0.5 * (sb[1] + sb[3])
        if not (box[0] <= cx <= box[2] and box[1] <= cy <= box[3]):
            continue
        for idx, row_cy in enumerate(centers):
            if abs(cy - row_cy) <= 3.0:
                rows[idx].append(span)
                break
        else:
            rows.append([span])
            centers.append(cy)
    multi = [row for row in rows if len(row) >= 2]
    if len(multi) < 3:
        return False
    starts: dict[int, int] = {}
    for row in multi:
        for start in {int(round(s.bbox[0] / 5.0)) for s in row}:
            starts[start] = starts.get(start, 0) + 1
    return sum(1 for count in starts.values() if count >= 2) >= 2


def _classify(
    cluster: _Cluster,
    caption: tuple[int, BBox, bool] | None,
    page_area: float,
    page_width: float,
    image_area: float,
) -> str | None:
    box = cluster.bbox
    area = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    curves, diagonals, ticks, fills = (
        cluster.count("c"),
        cluster.count("d"),
        cluster.count("t"),
        cluster.count("f"),
    )
    if area < 0.008 * page_area:
        return None
    aspect = (box[2] - box[0]) / max(1.0, box[3] - box[1])
    if aspect < 0.12 or aspect > 12.0:
        return None
    # A ruled grid with no curves or ticks is a table, not a figure.
    if (
        curves == 0
        and ticks < 24
        and diagonals <= 2
        and fills <= 8
        and image_area < 0.010 * page_area
    ):
        return None
    if caption is None:
        if image_area >= 0.020 * page_area:
            return "raster"
        if curves >= 20 and ticks >= 20 and area >= 0.060 * page_area:
            return "plot"
        return None
    if image_area >= 0.5 * max(area, 1.0):
        return "raster"
    if curves >= 3 or ticks >= 20:
        return "plot"
    if diagonals >= 2 or fills >= 3:
        return "diagram"
    return "mixed"


def _quarantine_spans(
    spans: Sequence[Any],
    box: BBox,
    page_number: int,
    protected: Sequence[BBox],
    *,
    kind: str = "plot",
) -> list[SpanNode]:
    out: list[SpanNode] = []
    for span in spans:
        text = str(getattr(span, "text", "")).strip()
        if not text:
            continue
        sb = getattr(span, "bbox", None)
        if sb is None:
            continue
        cx, cy = 0.5 * (sb[0] + sb[2]), 0.5 * (sb[1] + sb[3])
        if not (box[0] <= cx <= box[2] and box[1] <= cy <= box[3]):
            continue
        if any(p[0] <= cx <= p[2] and p[1] <= cy <= p[3] for p in protected):
            continue
        if _CAPTION_RE.match(text):
            continue
        if kind == "raster" and len(text) > 24:
            continue
        out.append(
            SpanNode(
                text=text,
                page=page_number,
                bbox=(float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])),
                size=float(getattr(span, "size", 10.0) or 10.0),
            )
        )
    return out


def detect_figure_regions(
    page: Any,
    page_number: int,
    *,
    protected_bboxes: Sequence[BBox] = (),
) -> list[FigureRegion]:
    """Detect vector/raster figure regions and quarantine their glyphs."""
    boxes, rules, images = _collect_ink(page)
    if not boxes:
        return []
    page_rect = page.rect
    page_width = float(page_rect.width or 612.0)
    page_height = float(page_rect.height or 792.0)
    page_area = max(1.0, page_width * page_height)
    captions = _caption_blocks(page)
    spans = _page_spans(page, page_number)
    used_captions: set[int] = set()
    regions: list[FigureRegion] = []

    for cluster in sorted(_cluster_ink(boxes), key=lambda c: -len(c.boxes)):
        image_area = sum(
            max(0.0, b.bbox[2] - b.bbox[0]) * max(0.0, b.bbox[3] - b.bbox[1])
            for b in cluster.boxes
            if b.kind == "i"
        )
        caption = _find_caption(cluster.bbox, captions, used_captions, page_height)
        kind = _classify(cluster, caption, page_area, page_width, image_area)
        if kind is None:
            continue
        box = _expand_with_rules(cluster.bbox, rules, page_width)
        if kind != "raster":
            box = _expand_with_labels(box, spans)
        if (
            kind in {"diagram", "mixed"}
            and cluster.count("c") == 0
            and cluster.count("t") < 24
            and _looks_tabular(spans, box)
        ):
            continue
        if caption is not None:
            cap_idx, cap_box, is_below = caption
            if is_below:
                box = (box[0], box[1], box[2], min(box[3] + 6.0, cap_box[1] - 1.0))
            else:
                box = (box[0], max(box[1] - 6.0, cap_box[3] + 1.0), box[2], box[3])
            used_captions.add(cap_idx)
        box = (
            max(0.0, box[0] - 4.0),
            max(0.0, box[1] - 4.0),
            min(page_width, box[2] + 4.0),
            min(page_height, box[3] + 4.0),
        )
        if box[2] - box[0] < 20.0 or box[3] - box[1] < 20.0:
            continue
        if any(_overlap_ratio(box, tb) >= 0.25 for tb in protected_bboxes):
            continue
        if any(_overlap_ratio(box, r.bbox) >= 0.60 for r in regions):
            continue
        regions.append(
            FigureRegion(
                region_id=f"p{page_number}_fig{len(regions)}",
                page=page_number,
                bbox=box,
                kind=kind,
                quarantined_spans=_quarantine_spans(
                    spans, box, page_number, protected_bboxes, kind=kind
                ),
            )
        )
    return regions


def filter_text_blocks(
    text_blocks: Sequence[Any],
    regions: Sequence[FigureRegion],
) -> list[Any]:
    """Drop text blocks centred inside a vector/diagram region; keep raster prose."""
    if not regions:
        return list(text_blocks)
    kept: list[Any] = []
    for block in text_blocks:
        text = str(getattr(block, "text", "")).strip()
        if _CAPTION_RE.match(text):
            kept.append(block)
            continue
        bbox = getattr(block, "bbox", None)
        if bbox is None:
            kept.append(block)
            continue
        cx, cy = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
        if any(
            r.kind != "raster"
            and r.bbox[0] <= cx <= r.bbox[2]
            and r.bbox[1] <= cy <= r.bbox[3]
            for r in regions
        ):
            continue
        kept.append(block)
    return kept


def _caption_horizontal_overlap(a: BBox, b: BBox) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def link_caption_nodes(regions: Sequence[FigureRegion], nodes: Sequence[Any]) -> None:
    """Attach each figure region to its caption ``GraphNode`` by proximity.

    Explicit ``kind == "caption"`` nodes win.  When a layout emits figure
    captions as ordinary paragraphs, a same-page paragraph is used only when
    it starts with a figure label, is not narrative prose such as
    ``"Figure 2a shows ..."``, overlaps the region horizontally, and sits
    within the caption gap.
    """
    if not regions:
        return
    by_page: dict[int, list[tuple[int, Any]]] = {}
    for node in nodes:
        kind = str(getattr(node, "kind", ""))
        text = str(getattr(node, "text", "")).strip()
        if not _CAPTION_RE.match(text):
            continue
        if kind == "caption":
            priority = 0
        elif kind == "paragraph" and not _NARRATIVE_RE.match(text):
            priority = 1
        else:
            continue
        by_page.setdefault(int(getattr(node, "page", 0)), []).append((priority, node))
    for region in regions:
        best: tuple[int, float, Any] | None = None
        for priority, node in by_page.get(region.page, []):
            nb = getattr(node, "bbox", None)
            if nb is None:
                continue
            gap = max(0.0, max(nb[1] - region.bbox[3], region.bbox[1] - nb[3]))
            if gap > 160.0:
                continue
            overlap = _caption_horizontal_overlap(nb, region.bbox)
            min_width = min(nb[2] - nb[0], region.bbox[2] - region.bbox[0])
            if priority > 0 and overlap < 0.25 * max(1.0, min_width):
                continue
            if priority > 0 and gap > 80.0 and overlap < 0.60 * max(1.0, min_width):
                continue
            key = (priority, gap)
            if best is None or key < (best[0], best[1]):
                best = (priority, gap, node)
        if best is not None:
            region.caption_node_id = str(getattr(best[2], "node_id", "") or "") or None


__all__ = [
    "detect_figure_regions",
    "filter_text_blocks",
    "link_caption_nodes",
]
