"""Footnote marker binding and annotated-by hyperedges for extracted tables."""

from __future__ import annotations

import re
from typing import Any, Sequence

from ..graph.model import TableNode

_MARKER_RE = re.compile(
    r"^(?P<marker>\*|†|‡|§|¶|\d{1,2}|[a-h]|note)\s*[:.]?\s+(?P<text>\S.*)$",
    re.IGNORECASE,
)
_UNSPACED_SUP_MARKER_RE = re.compile(r"^(?P<marker>[a-h*†‡§¶])(?=[A-Z][a-z]{2,})(?P<text>.+)$")
_SYMBOL_MARKER_RE = re.compile(r"([*†‡§¶])")
_LETTER_MARKER_RE = re.compile(r"(?<=[0-9)\]%])([a-h])(?![A-Za-z0-9])")


def cell_markers(text: str) -> set[str]:
    """Return footnote markers attached to a cell value or header token.

    Symbols match anywhere (``THRI*``, ``Voc†``, ``300 K*``).  Single-letter
    markers only count directly after a digit, bracket, or percent sign so
    ordinary words such as ``data`` never look annotated.
    """
    if not text:
        return set()
    markers = {m.lower() for m in _SYMBOL_MARKER_RE.findall(text)}
    markers.update(m.lower() for m in _LETTER_MARKER_RE.findall(text))
    return markers


def _footnote_spans(
    spans: Sequence[Any], table_bbox: tuple[float, float, float, float], max_gap: float = 56.0
) -> list[Any]:
    return sorted(
        (
            s
            for s in spans
            if -2.0 <= s.bbox[1] - table_bbox[3] <= max_gap
            and s.bbox[0] <= table_bbox[2] + 10.0
            and _MARKER_RE.match(s.text.strip())
            and len(s.text.strip()) >= 4
        ),
        key=lambda s: (s.bbox[1], s.bbox[0]),
    )


def cell_id_for(table_id: str, row: int, col: int) -> str:
    """Deterministic per-cell identifier used as ``annotated_by`` edge source."""
    return f"{table_id}:r{row}c{col}"


def attach_footnotes(
    table: TableNode, spans: Sequence[Any], page_number: int
) -> list[dict[str, Any]]:
    """Bind every marker-led note to every matching cell and emit hyperedges."""
    if table.bbox is None:
        return []
    edges: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    for note in _footnote_spans(spans, table.bbox):
        match = _MARKER_RE.match(note.text.strip())
        if not match or len(match.group("text").strip()) < 2:
            continue
        marker = match.group("marker").lower()
        text = match.group("text").strip()
        matched = [cell for cell in table.cells if marker in cell_markers(cell.text or "")]
        for cell in matched:
            notes_list = cell.metadata.setdefault("footnotes", [])
            if marker not in notes_list:
                notes_list.append(marker)
            cell_id = cell_id_for(table.node_id, cell.row, cell.col)
            cell.metadata.setdefault("cell_id", [])
            if cell_id not in cell.metadata["cell_id"]:
                cell.metadata["cell_id"].append(cell_id)
            edges.append(
                {
                    "marker": marker,
                    "text": text,
                    "page": page_number,
                    "bbox": list(note.bbox),
                    "relation": "annotated_by",
                    "row": cell.row,
                    "col": cell.col,
                    "cell_id": cell_id,
                    "cells": [{"row": cell.row, "col": cell.col}],
                }
            )
        if not matched:
            edges.append(
                {
                    "marker": marker,
                    "text": text,
                    "page": page_number,
                    "bbox": list(note.bbox),
                    "relation": "annotated_by",
                    "row": None,
                    "col": None,
                    "cell_id": None,
                    "cells": [],
                }
            )
        notes.append(
            {
                "marker": marker,
                "text": text,
                "page": page_number,
                "bbox": list(note.bbox),
                "relation": "annotated_by",
            }
        )
    if notes:
        table.metadata["footnotes"] = notes
        table.metadata["footnote_edges"] = edges
    return edges


def attach_footnotes_from_graph_nodes(
    table: TableNode, page_nodes: Sequence[Any], *, max_gap: float = 95.0
) -> list[dict[str, Any]]:
    """Attach footnote blocks from ``DocumentGraph`` nodes positioned directly below ``table``."""
    if table.bbox is None or not page_nodes:
        return list(table.metadata.get("footnotes") or [])

    tx0, ty0, tx1, ty1 = table.bbox
    tw = max(1.0, tx1 - tx0)
    cand_nodes = sorted(
        (
            n
            for n in page_nodes
            if getattr(n, "kind", None) == "paragraph"
            and getattr(n, "bbox", None) is not None
            and (
                (-4.0 <= n.bbox[1] - ty1 <= max_gap)
                or (n.bbox[1] <= ty1 and n.bbox[3] > ty1 + 6.0)
            )
            and (min(n.bbox[2], tx1) - max(n.bbox[0], tx0)) >= 0.25 * min(tw, max(1.0, n.bbox[2] - n.bbox[0]))
        ),
        key=lambda n: (n.bbox[1], n.bbox[0]),
    )
    if not cand_nodes:
        return list(table.metadata.get("footnotes") or [])

    parsed_notes: list[dict[str, Any]] = list(table.metadata.get("footnotes") or [])
    seen_texts = {" ".join(str(n.get("text") or "").split()) for n in parsed_notes}

    for node in cand_nodes:
        lines = [ln.strip() for ln in str(node.text or "").splitlines() if ln.strip()]
        if not lines:
            continue
        node_had_fn = False
        cur_marker: str | None = None
        cur_parts: list[str] = []
        for ln in lines:
            m = _MARKER_RE.match(ln) or _UNSPACED_SUP_MARKER_RE.match(ln)
            if m is not None and len(m.group("text").strip()) >= 4:
                if cur_marker is not None and cur_parts:
                    ft = " ".join(cur_parts).strip()
                    if ft not in seen_texts:
                        seen_texts.add(ft)
                        parsed_notes.append(
                            {
                                "marker": cur_marker,
                                "text": ft,
                                "page": table.page,
                                "bbox": list(node.bbox),
                                "relation": "annotated_by",
                            }
                        )
                cur_marker = m.group("marker").lower()
                cur_parts = [m.group("text").strip()]
                node_had_fn = True
            elif cur_marker is not None:
                cur_parts.append(ln)
        if cur_marker is not None and cur_parts:
            ft = " ".join(cur_parts).strip()
            if ft not in seen_texts:
                seen_texts.add(ft)
                parsed_notes.append(
                    {
                        "marker": cur_marker,
                        "text": ft,
                        "page": table.page,
                        "bbox": list(node.bbox),
                        "relation": "annotated_by",
                    }
                )
        if not node_had_fn and parsed_notes:
            # Stop scanning once a non-footnote body paragraph intervenes below footnotes
            break

    if parsed_notes:
        table.metadata["footnotes"] = parsed_notes
        table.metadata["footnote_text"] = " ".join(str(n.get("text") or "") for n in parsed_notes)
    return parsed_notes


__all__ = ["attach_footnotes", "attach_footnotes_from_graph_nodes", "cell_id_for", "cell_markers"]
