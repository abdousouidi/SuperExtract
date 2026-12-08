"""Native ``.docx`` (OOXML WordprocessingML) ingestion into the SuperExtract DocumentGraph.

The adapter is deliberately dependency-free: it reads ``word/document.xml``,
``word/styles.xml``, and ``docProps/core.xml`` straight out of the ZIP container with
``zipfile`` + ``xml.etree.ElementTree``. Paragraph styles become headings, run
``w:vertAlign`` becomes exact superscript/subscript ``SpanNode`` scripts, table
``w:gridSpan``/``w:vMerge`` becomes exact ``TableCellNode`` topology, and OMML
(``m:oMath``) becomes LaTeX equation nodes.

DOCX has no fixed pagination, so geometry is a deterministic virtual single-column
page (612 x 792 pt). Page breaks in the source advance the virtual page; nothing
downstream treats these coordinates as PDF provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import zipfile
import xml.etree.ElementTree as ET

from .adapters import _finalize_adapter_graph
from .docx_ooxml import is_on, local, read_xml_part, w
from .docx_text import (
    PAGE_H,
    PAGE_W,
    VirtualLayout,
    estimate_height,
    has_page_break,
    heading_level,
    leading_page_break,
    load_core,
    load_styles,
    paragraph_payload,
    spans_for,
)
from .model import BBox, BibMetadata, DocumentGraph, GraphNode, TableCellNode, TableNode

BACKEND = "docx-ooxml"


@dataclass
class _RawCell:
    text: str
    colspan: int
    vmerge: str | None


def _iter_cell_paragraphs(element: ET.Element) -> Iterator[ET.Element]:
    for child in element:
        name = local(child.tag)
        if name == "p":
            yield child
        elif name in {"tbl", "tcPr"}:
            continue
        else:
            yield from _iter_cell_paragraphs(child)


def _cell_text(cell: ET.Element) -> str:
    chunks: list[str] = []
    for paragraph in _iter_cell_paragraphs(cell):
        text, _plain, _spans, _math = paragraph_payload(paragraph)
        if text.strip():
            chunks.append(text.strip())
    return "\n".join(chunks)


def _parse_cell(cell: ET.Element) -> _RawCell:
    colspan = 1
    vmerge: str | None = None
    tcpr = cell.find(w("tcPr"))
    if tcpr is not None:
        span_el = tcpr.find(w("gridSpan"))
        if span_el is not None:
            try:
                colspan = max(1, int(span_el.get(w("val"), "1")))
            except ValueError:
                colspan = 1
        merge_el = tcpr.find(w("vMerge"))
        if merge_el is not None:
            vmerge = "restart" if merge_el.get(w("val")) == "restart" else "continue"
    return _RawCell(text=_cell_text(cell), colspan=colspan, vmerge=vmerge)


def _subdivide_cell_bbox(
    table_bbox: BBox,
    row: int,
    col: int,
    rowspan: int,
    colspan: int,
    n_rows: int,
    n_cols: int,
) -> BBox:
    tx0, ty0, tx1, ty1 = table_bbox
    tw = max(1.0, tx1 - tx0)
    th = max(1.0, ty1 - ty0)
    nr = max(1, n_rows)
    nc = max(1, n_cols)
    return (
        tx0 + tw * (col / nc),
        ty0 + th * (row / nr),
        tx0 + tw * (min(nc, col + colspan) / nc),
        ty0 + th * (min(nr, row + rowspan) / nr),
    )


def _parse_table(
    table: ET.Element,
    *,
    page: int,
    bbox: BBox,
    node_id: str,
) -> TableNode:
    grid = table.find(w("tblGrid"))
    grid_cols = 0
    if grid is not None:
        grid_cols = sum(1 for child in grid if local(child.tag) == "gridCol")

    row_elements = [child for child in table if local(child.tag) == "tr"]
    raw_rows: list[list[_RawCell]] = []
    header_flags: list[bool] = []
    for row_el in row_elements:
        trpr = row_el.find(w("trPr"))
        header_el = trpr.find(w("tblHeader")) if trpr is not None else None
        header_flags.append(
            header_el is not None
            and (header_el.get(w("val")) is None or is_on(header_el.get(w("val"))))
        )
        raw_rows.append([_parse_cell(cell) for cell in row_el if local(cell.tag) == "tc"])

    width = max([grid_cols, 1] + [sum(cell.colspan for cell in row) for row in raw_rows])
    header_rows = 0
    for flag in header_flags:
        if not flag:
            break
        header_rows += 1
    header_rows = max(1, header_rows)

    grid_text: list[list[str]] = [["" for _ in range(width)] for _ in raw_rows]
    cells: list[TableCellNode] = []
    active_merges: dict[int, TableCellNode] = {}

    for r_idx, row in enumerate(raw_rows):
        col = 0
        for raw_cell in row:
            if col >= width:
                break
            colspan = max(1, min(raw_cell.colspan, width - col))
            if raw_cell.vmerge == "continue":
                anchor = active_merges.get(col)
                if anchor is not None:
                    anchor.rowspan += 1
                col += colspan
                continue
            cell = TableCellNode(
                row=r_idx,
                col=col,
                text=raw_cell.text,
                colspan=colspan,
                rowspan=1,
                is_header=r_idx < header_rows,
                confidence=1.0,
                page=page,
            )
            if raw_cell.vmerge == "restart":
                active_merges[col] = cell
            else:
                for covered in range(col, col + colspan):
                    active_merges.pop(covered, None)
            cells.append(cell)
            grid_text[r_idx][col] = raw_cell.text
            col += colspan

    n_rows = len(grid_text)
    n_cols = width
    for cell in cells:
        cell.bbox = _subdivide_cell_bbox(
            bbox, cell.row, cell.col, cell.rowspan, cell.colspan, n_rows, n_cols
        )

    return TableNode(
        node_id=node_id,
        page=page,
        rows=grid_text,
        bbox=bbox,
        cells=cells,
        source_backend=BACKEND,
        confidence=1.0,
        header_rows=header_rows,
    )


def _iter_body_blocks(element: ET.Element) -> Iterator[ET.Element]:
    for child in element:
        name = local(child.tag)
        if name in {"p", "tbl"}:
            yield child
        elif name == "sdt":
            content = child.find(w("sdtContent"))
            if content is not None:
                yield from _iter_body_blocks(content)
        elif name in {"customXml", "smartTag", "ins"}:
            yield from _iter_body_blocks(child)


def from_docx_ooxml(path: str | Path, *, source_path: str | None = None) -> DocumentGraph:
    """Parse a ``.docx`` OOXML package into a typed ``DocumentGraph``."""
    src = Path(path)
    try:
        with zipfile.ZipFile(src) as zf:
            root = read_xml_part(zf, "word/document.xml")
            styles = load_styles(zf)
            core_title, core_creator = load_core(zf)
    except (zipfile.BadZipFile, KeyError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid .docx OOXML package {src}: {exc}") from exc

    body = root.find(w("body"))
    if body is None:
        raise ValueError(f"Invalid .docx OOXML package {src}: missing w:body")

    layout = VirtualLayout()
    nodes: list[GraphNode] = []
    tables: list[TableNode] = []

    def add_text_node(
        kind: str,
        text: str,
        spans: list[tuple[str, str | None, int, int]],
        level: int | None,
    ) -> None:
        page, bbox = layout.place(estimate_height(kind, text, level))
        node = GraphNode(
            node_id=f"docx_n_{len(nodes)}",
            kind=kind,
            page=page,
            text=text,
            bbox=bbox,
            level=level,
            reading_order=len(nodes),
            confidence=1.0,
            source_backend=BACKEND,
            metadata={"source_format": "docx"},
        )
        node.spans = spans_for(text, spans, page, bbox)
        nodes.append(node)

    def add_equation_node(latex: str, display: bool) -> None:
        page, bbox = layout.place(30.0)
        nodes.append(
            GraphNode(
                node_id=f"docx_n_{len(nodes)}",
                kind="equation",
                page=page,
                text=latex,
                bbox=bbox,
                reading_order=len(nodes),
                confidence=1.0,
                source_backend=BACKEND,
                metadata={
                    "latex": latex,
                    "equation_provider": "docx-omml",
                    "display": display,
                    "source_format": "docx",
                },
            )
        )

    for block in _iter_body_blocks(body):
        if local(block.tag) == "p":
            pre_break = leading_page_break(block)
            if pre_break:
                layout.page_break()
            text, plain_text, spans, math_items = paragraph_payload(block)
            level = heading_level(block, styles)
            standalone_math = bool(math_items) and not plain_text.strip()
            if standalone_math:
                for latex, display in math_items:
                    add_equation_node(latex, display)
            elif text:
                add_text_node("heading" if level is not None else "paragraph", text, spans, level)
            if has_page_break(block) and not pre_break:
                layout.page_break()
            continue

        table_id = f"docx_tbl_{len(tables)}"
        n_rows = sum(1 for child in block if local(child.tag) == "tr")
        page, bbox = layout.place(max(24.0, 20.0 * max(1, n_rows)))
        table_node = _parse_table(block, page=page, bbox=bbox, node_id=table_id)
        nodes.append(
            GraphNode(
                node_id=table_id,
                kind="table",
                page=page,
                text=table_node.to_markdown(),
                bbox=bbox,
                reading_order=len(nodes),
                confidence=1.0,
                source_backend=BACKEND,
                table=table_node,
                metadata={"source_format": "docx"},
            )
        )
        tables.append(table_node)

    pages = sorted({node.page for node in nodes} | {table.page for table in tables} | {1})
    page_dims = {page: (PAGE_W, PAGE_H) for page in pages}
    graph = _finalize_adapter_graph(
        source_path or str(src),
        BACKEND,
        nodes,
        tables,
        [],
        page_dims,
        metadata={
            "source_format": "docx",
            "docx_pages": len(pages),
            "virtual_geometry": True,
        },
    )
    if core_title or core_creator:
        graph.bib_metadata = BibMetadata(
            title=core_title,
            authors=[core_creator] if core_creator else [],
        )
    return graph


__all__ = ["from_docx_ooxml"]
