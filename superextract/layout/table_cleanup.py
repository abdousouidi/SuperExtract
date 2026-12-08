"""Post-fusion removal of prose fragments misdetected as tables."""

from __future__ import annotations

import re
from typing import Any, Sequence

from ..graph.model import TableNode

_TABLE_CAPTION_RE = re.compile(
    r"^(?:TABLE|TAB\.)\s*\.?\s*(?:[A-Z]?\d+|[IVXLC]+)\b", re.IGNORECASE
)
_REFERENCE_RE = re.compile(
    r"\[CrossRef\]|doi\.org/|\bet al\.|\bpp\.\s*\d|\[\d{1,3}\]", re.IGNORECASE
)
_NUMERICISH_RE = re.compile(r"^(?=.*\d)[^A-Za-z]{1,32}$")


def caption_near(table: TableNode, spans: Sequence[Any]) -> bool:
    """True when a table-number caption sits directly above or below the candidate."""
    bbox = table.bbox
    if bbox is None:
        return False
    for span in spans:
        text = str(getattr(span, "text", "")).strip()
        if not _TABLE_CAPTION_RE.match(text):
            continue
        sb = span.bbox
        above = sb[3] <= bbox[1] + 4.0 and bbox[1] - sb[3] <= 80.0
        below = sb[1] >= bbox[3] - 4.0 and sb[1] - bbox[3] <= 48.0
        overlap = min(sb[2], bbox[2]) - max(sb[0], bbox[0])
        if (above or below) and overlap >= -2.0:
            return True
    return False


def prose_artifact(table: TableNode, spans: Sequence[Any] | None = None) -> bool:
    """Drop tiny non-ruled fragments that were never tabular in the first place."""
    backend = table.source_backend or ""
    if "pymupdf" in backend or "grid" in backend:
        return False
    if spans is not None and caption_near(table, spans):
        return False
    if table.caption and _TABLE_CAPTION_RE.match(table.caption.strip()):
        return False
    cells = [c.strip() for row in table.rows for c in row if c and c.strip()]
    if not cells or len(table.rows) > 3:
        return False
    if any(_NUMERICISH_RE.match(c) for c in cells):
        return False
    if sum(len(c) for c in cells) < 90:
        return False
    return sum(1 for c in cells if len(c) >= 20) >= 2


def reference_like(table: TableNode) -> bool:
    """True for bibliography fragments that should never enter a table grid."""
    hits = sum(1 for row in table.rows for cell in row if _REFERENCE_RE.search(cell))
    return hits >= 2 or hits >= max(1, len(table.rows) // 3)


def prune_prose_tables(graph: Any) -> int:
    """Remove non-ruled prose fragments from a fused graph without touching real grids."""
    drop = [t for t in graph.tables if prose_artifact(t)]
    if not drop:
        return 0
    drop_ids = {id(t) for t in drop}
    drop_nodes = {
        n.node_id
        for n in graph.nodes
        if n.kind == "table" and n.table is not None and id(n.table) in drop_ids
    }
    graph.nodes = [n for n in graph.nodes if n.node_id not in drop_nodes]
    graph.tables = [t for t in graph.tables if id(t) not in drop_ids]
    if drop_nodes:
        graph.edges = [
            e
            for e in graph.edges
            if e.source_id not in drop_nodes and e.target_id not in drop_nodes
        ]
    return len(drop)


__all__ = ["caption_near", "prose_artifact", "prune_prose_tables", "reference_like"]
