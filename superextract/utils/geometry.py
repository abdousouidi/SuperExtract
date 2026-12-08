"""Shared bounding-box geometry helpers used across graph, layout, and metrology."""

from __future__ import annotations

from typing import Any, Sequence

BBox = tuple[float, float, float, float]


def coerce_bbox(value: Any) -> Any:
    """Normalize list/sequence bboxes to 4-float tuples while preserving ``None``."""
    if value is None or isinstance(value, tuple):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 4:
        return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))
    return value


def union_bboxes(bboxes: Sequence[BBox | None]) -> BBox | None:
    """Return the enclosing bounding box of all non-``None`` boxes."""
    valid = [b for b in bboxes if b is not None]
    if not valid:
        return None
    return (
        min(b[0] for b in valid),
        min(b[1] for b in valid),
        max(b[2] for b in valid),
        max(b[3] for b in valid),
    )


def bbox_iou(b1: BBox | None, b2: BBox | None) -> float:
    """Intersection-over-union for two PDF bboxes."""
    if b1 is None or b2 is None:
        return 0.0
    ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(b2[3] - b2[1], 0.0)
    union = a1 + a2 - inter
    return inter / union if union > 0.0 else 0.0


def bbox_containment(inner: Sequence[float] | None, outer: Sequence[float] | None) -> float:
    """Fraction of ``inner`` area contained inside ``outer``."""
    if inner is None or outer is None:
        return 0.0
    ia = max(0.0, float(inner[2]) - float(inner[0])) * max(0.0, float(inner[3]) - float(inner[1]))
    if ia <= 0.0:
        cx = 0.5 * (float(inner[0]) + float(inner[2]))
        cy = 0.5 * (float(inner[1]) + float(inner[3]))
        return 1.0 if (outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]) else 0.0
    ix0, iy0 = max(float(inner[0]), float(outer[0])), max(float(inner[1]), float(outer[1]))
    ix1, iy1 = min(float(inner[2]), float(outer[2])), min(float(inner[3]), float(outer[3]))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return inter / ia


def h_overlap(a: BBox, b: BBox) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def v_overlap(a: BBox, b: BBox) -> float:
    return max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def bbox_cx(b: BBox) -> float:
    return 0.5 * (b[0] + b[2])


def bbox_cy(b: BBox) -> float:
    return 0.5 * (b[1] + b[3])


__all__ = [
    "BBox",
    "bbox_containment",
    "bbox_cx",
    "bbox_cy",
    "bbox_iou",
    "coerce_bbox",
    "h_overlap",
    "union_bboxes",
    "v_overlap",
]
