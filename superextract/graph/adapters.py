"""Parser-agnostic adapters converting Docling, MinerU, Marker, Markdown, and ExtractionResult into DocumentGraph."""

from __future__ import annotations

from collections import defaultdict
from html import unescape as html_unescape
from html.parser import HTMLParser
import re
from typing import Any

from ..backends.base import BBox, ExtractionResult
from ..eval.metrics import _FENCE_OPEN_RE, _TABLE_SEP_LINE_RE
from ..layout.tables import _split_md_row, infer_multicolumn_headers, parse_markdown_tables, table_cell_jaccard, table_quality_score
from ..layout.typography import _CAPTION_PREFIX_RE
from .model import (
    DocumentGraph,
    GraphEdge,
    GraphNode,
    PageGraphSummary,
    TableCellNode,
    TableNode,
    bbox_iou,
)

_TABLE_CAP_RE = re.compile(r"^\s*(?:table|tab\.)\s+\d+\b", re.IGNORECASE)
_FIG_CAP_RE = re.compile(r"^\s*(?:figure|fig\.?)\s+\d+\b", re.IGNORECASE)
_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
_HTML_HEADING_TAG_RE = re.compile(r"<h([1-6])\b", re.IGNORECASE)
_MARKER_PAGE_ID_RE = re.compile(r"/page/(\d+)/")
_HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class _HTMLTableParser(HTMLParser):
    """Stdlib HTML table parser honoring ``<thead>``, ``<th>``, ``colspan``, and ``rowspan``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_thead = False
        self.in_row = False
        self.in_cell = False
        self.cell_tag = "td"
        self.cell_rowspan = 1
        self.cell_colspan = 1
        self.cell_chunks: list[str] = []
        self.rows: list[list[tuple[str, str, int, int]]] = []  # (text, tag, rowspan, colspan)
        self.thead_rows: list[bool] = []
        self.current_row: list[tuple[str, str, int, int]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "thead":
            self.in_thead = True
        elif t == "tbody":
            self.in_thead = False
        elif t == "tr":
            self.in_row = True
            self.current_row = []
        elif t in ("th", "td") and self.in_row:
            self.in_cell = True
            self.cell_tag = t
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            try:
                self.cell_rowspan = max(1, int(attr_map.get("rowspan", "1") or "1"))
            except ValueError:
                self.cell_rowspan = 1
            try:
                self.cell_colspan = max(1, int(attr_map.get("colspan", "1") or "1"))
            except ValueError:
                self.cell_colspan = 1
            self.cell_chunks = []
        elif t == "br" and self.in_cell:
            self.cell_chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "thead":
            self.in_thead = False
        elif t in ("th", "td") and self.in_cell:
            txt = " ".join("".join(self.cell_chunks).split())
            self.current_row.append((txt, self.cell_tag, self.cell_rowspan, self.cell_colspan))
            self.in_cell = False
            self.cell_chunks = []
        elif t == "tr" and self.in_row:
            if self.current_row:
                self.rows.append(self.current_row)
                self.thead_rows.append(self.in_thead)
            self.in_row = False
            self.current_row = []

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.cell_chunks.append(data)


def _parse_html_table(
    html_str: str,
) -> tuple[list[list[str]], int, list[str], list[TableCellNode]]:
    """Parse an HTML ``<table>`` into rows, header count, col_headers, and TableCellNodes."""
    if not html_str or "<tr" not in html_str.lower():
        return [], 1, [], []
    parser = _HTMLTableParser()
    parser.feed(html_str)
    parser.close()
    if not parser.rows:
        return [], 1, [], []

    occupied: dict[tuple[int, int], tuple[str, str, int, int, bool]] = {}
    max_col = 0
    span_map: dict[tuple[int, int], tuple[int, int]] = {}
    origin_tags: list[list[str]] = []

    for r_idx, raw_cells in enumerate(parser.rows):
        c_idx = 0
        row_tags: list[str] = []
        for txt, tag, rspan, cspan in raw_cells:
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            if rspan > 1 or cspan > 1:
                span_map[(r_idx, c_idx)] = (rspan, cspan)
            for rr in range(rspan):
                for cc in range(cspan):
                    is_origin = rr == 0 and cc == 0
                    occupied[(r_idx + rr, c_idx + cc)] = (
                        txt if is_origin else "",
                        tag,
                        rspan if is_origin else 1,
                        cspan if is_origin else 1,
                        is_origin,
                    )
            max_col = max(max_col, c_idx + cspan)
            row_tags.append(tag)
            c_idx += cspan
        origin_tags.append(row_tags)

    n_rows = max((r for r, _ in occupied), default=-1) + 1
    n_cols = max_col
    if n_rows == 0 or n_cols == 0:
        return [], 1, [], []

    grid: list[list[str]] = [[""] * n_cols for _ in range(n_rows)]
    for (r, c), (txt, _, _, _, is_origin) in occupied.items():
        if is_origin:
            grid[r][c] = txt

    thead_count = 0
    for flag in parser.thead_rows:
        if flag:
            thead_count += 1
        else:
            break
    if thead_count == 0:
        for tags in origin_tags:
            if tags and all(t == "th" for t in tags):
                thead_count += 1
            else:
                break
    hdr_count = max(1, thead_count)
    hdr_rows, col_headers, norm_rows = infer_multicolumn_headers(
        grid, header_row_count=min(hdr_count, n_rows), span_map=span_map
    )

    cells: list[TableCellNode] = []
    for r in range(n_rows):
        for c in range(n_cols):
            entry = occupied.get((r, c))
            rspan = entry[2] if entry and entry[4] else 1
            cspan = entry[3] if entry and entry[4] else 1
            cells.append(
                TableCellNode(
                    row=r,
                    col=c,
                    text=norm_rows[r][c],
                    bbox=None,
                    is_header=(r < hdr_rows),
                    colspan=cspan,
                    rowspan=rspan,
                    confidence=1.0,
                )
            )
    return norm_rows, hdr_rows, col_headers, cells


def _strip_html(html_str: str) -> str:
    if not html_str:
        return ""
    txt = _HTML_BR_RE.sub("\n", html_str)
    txt = _HTML_TAG_RE.sub("", txt)
    txt = html_unescape(txt)
    lines = [" ".join(ln.split()) for ln in txt.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def _finalize_adapter_graph(
    source_path: str,
    backend: str,
    nodes: list[GraphNode],
    tables: list[TableNode],
    edges: list[GraphEdge],
    page_dims: dict[int, tuple[float, float]],
    metadata: dict[str, Any] | None = None,
) -> DocumentGraph:
    """Assign sequential reading orders, ``reading_next`` edges, and ``PageGraphSummary`` entries."""
    pages_by_num: dict[int, list[GraphNode]] = defaultdict(list)
    for n in nodes:
        pages_by_num[n.page].append(n)

    all_pages = sorted(set(pages_by_num.keys()) | set(page_dims.keys()) | {t.page for t in tables})
    if not all_pages:
        all_pages = [1]

    final_nodes: list[GraphNode] = []
    page_summaries: list[PageGraphSummary] = []
    page_heights: dict[int, float] = {}
    page_widths: dict[int, float] = {}

    for p in all_pages:
        pw, ph = page_dims.get(p, (612.0, 792.0))
        page_widths[p] = pw
        page_heights[p] = ph
        p_nodes = pages_by_num.get(p, [])
        body_nodes = [n for n in p_nodes if n.kind not in {"header", "footer"}]
        for order_idx, node in enumerate(p_nodes):
            node.reading_order = order_idx
            final_nodes.append(node)
        for k in range(len(body_nodes) - 1):
            edges.append(
                GraphEdge(
                    source_id=body_nodes[k].node_id,
                    target_id=body_nodes[k + 1].node_id,
                    relation="reading_next",
                    confidence=1.0,
                )
            )
        p_tables = [t for t in tables if t.page == p]
        p_text = "\n\n".join(n.text for n in body_nodes if n.text)
        mean_conf = (
            sum(n.confidence for n in body_nodes) / len(body_nodes) if body_nodes else 1.0
        )
        page_summaries.append(
            PageGraphSummary(
                page=p,
                width=pw,
                height=ph,
                backend=backend,
                char_count=len(p_text),
                printable_ratio=1.0 if p_text else 0.0,
                garbage_ratio=0.0,
                ocr_triggered=False,
                columns_detected=1,
                table_count=len(p_tables),
                measurement_count=0,
                mean_confidence=mean_conf,
            )
        )

    meta = dict(metadata or {})
    meta.setdefault("pages", len(all_pages))
    meta.setdefault("page_numbers", all_pages)
    meta.setdefault("page_heights", page_heights)
    meta.setdefault("page_widths", page_widths)

    return DocumentGraph(
        source_path=source_path,
        backend=backend,
        nodes=final_nodes,
        edges=edges,
        tables=tables,
        page_summaries=page_summaries,
        metadata=meta,
    )


def _convert_docling_bbox(bbox_dict: dict[str, Any] | None, page_h: float) -> BBox | None:
    if not bbox_dict or not all(k in bbox_dict for k in ("l", "t", "r", "b")):
        return None
    l_val = float(bbox_dict["l"])
    t_val = float(bbox_dict["t"])
    r_val = float(bbox_dict["r"])
    b_val = float(bbox_dict["b"])
    origin = str(bbox_dict.get("coord_origin", "TOPLEFT") or "TOPLEFT").upper()
    x0, x1 = min(l_val, r_val), max(l_val, r_val)
    if origin == "BOTTOMLEFT":
        y0 = page_h - max(t_val, b_val)
        y1 = page_h - min(t_val, b_val)
    else:
        y0 = min(t_val, b_val)
        y1 = max(t_val, b_val)
    return (float(x0), float(y0), float(x1), float(y1))


def from_docling_json(payload: dict[str, Any], source_path: str = "") -> DocumentGraph:
    """Convert a Docling v2 JSON payload into a ``DocumentGraph``."""
    page_dims: dict[int, tuple[float, float]] = {}
    pages_raw = payload.get("pages", {})
    if isinstance(pages_raw, dict):
        for k, pinfo in pages_raw.items():
            pno = int(pinfo.get("page_no", k))
            sz = pinfo.get("size", {}) or {}
            page_dims[pno] = (float(sz.get("width", 612.0)), float(sz.get("height", 792.0)))
    elif isinstance(pages_raw, list):
        for idx, pinfo in enumerate(pages_raw, start=1):
            pno = int(pinfo.get("page_no", idx))
            sz = pinfo.get("size", {}) or {}
            page_dims[pno] = (float(sz.get("width", 612.0)), float(sz.get("height", 792.0)))

    def _prov_page_bbox(item: dict[str, Any]) -> tuple[int, BBox | None]:
        prov = item.get("prov") or []
        if isinstance(prov, dict):
            prov = [prov]
        if not prov:
            return 1, None
        p0 = prov[0]
        pno = int(p0.get("page_no", p0.get("page", 1)))
        _, ph = page_dims.get(pno, (612.0, 792.0))
        return pno, _convert_docling_bbox(p0.get("bbox"), ph)

    texts = payload.get("texts") or []
    tables_raw = payload.get("tables") or []
    pictures = payload.get("pictures") or []
    groups = payload.get("groups") or []

    nodes: list[GraphNode] = []
    tables: list[TableNode] = []
    edges: list[GraphEdge] = []
    ref_to_node_id: dict[str, str] = {}

    def _emit_text(idx: int, item: dict[str, Any]) -> None:
        ref_key = f"#/texts/{idx}"
        if ref_key in ref_to_node_id:
            return
        text_val = str(item.get("text") or item.get("orig") or "").strip()
        if not text_val:
            return
        pno, bbox = _prov_page_bbox(item)
        label = str(item.get("label", "text")).lower()
        level: int | None = None
        if label == "title":
            kind = "heading"
            level = 1
        elif label == "section_header":
            kind = "heading"
            level = max(1, min(6, int(item.get("level") or 2)))
        elif label == "page_header":
            kind = "header"
        elif label == "page_footer":
            kind = "footer"
        elif label == "caption":
            kind = "caption"
        elif label in {"formula", "equation"}:
            kind = "equation"
        else:
            kind = "paragraph"

        nid = f"docling_t_{idx}"
        ref_to_node_id[ref_key] = nid
        meta: dict[str, Any] = {"docling_label": label}
        if kind == "equation":
            meta["latex"] = text_val
        nodes.append(
            GraphNode(
                node_id=nid,
                kind=kind,
                page=pno,
                text=text_val,
                bbox=bbox,
                level=level,
                source_backend="docling",
                metadata=meta,
            )
        )

    def _emit_table(idx: int, item: dict[str, Any]) -> None:
        ref_key = f"#/tables/{idx}"
        if ref_key in ref_to_node_id:
            return
        pno, bbox = _prov_page_bbox(item)
        data = item.get("data") or {}
        rows: list[list[str]] = []
        cells: list[TableCellNode] = []
        span_map: dict[tuple[int, int], tuple[int, int]] = {}
        hdr_count = 1

        if data.get("grid"):
            raw_grid = data["grid"]
            hdr_rows_seen = 0
            for r_idx, raw_row in enumerate(raw_grid):
                str_row: list[str] = []
                row_is_hdr = False
                for c_idx, cell_obj in enumerate(raw_row):
                    if isinstance(cell_obj, dict):
                        txt = " ".join(str(cell_obj.get("text", "")).split())
                        rspan = max(1, int(cell_obj.get("row_span", cell_obj.get("rowspan", 1)) or 1))
                        cspan = max(1, int(cell_obj.get("col_span", cell_obj.get("colspan", 1)) or 1))
                        is_hdr = bool(cell_obj.get("column_header", False))
                    else:
                        txt = " ".join(str(cell_obj or "").split())
                        rspan, cspan, is_hdr = 1, 1, (r_idx == 0)
                    if is_hdr:
                        row_is_hdr = True
                    if rspan > 1 or cspan > 1:
                        span_map[(r_idx, c_idx)] = (rspan, cspan)
                    str_row.append(txt)
                if row_is_hdr and hdr_rows_seen == r_idx:
                    hdr_rows_seen += 1
                rows.append(str_row)
            hdr_count = max(1, hdr_rows_seen)
        elif data.get("table_cells"):
            tcells = data["table_cells"]
            n_rows = int(data.get("num_rows") or max((int(c.get("end_row_offset_idx", 1)) for c in tcells), default=0))
            n_cols = int(data.get("num_cols") or max((int(c.get("end_col_offset_idx", 1)) for c in tcells), default=0))
            if n_rows > 0 and n_cols > 0:
                rows = [[""] * n_cols for _ in range(n_rows)]
                hdr_row_flags = [False] * n_rows
                for cobj in tcells:
                    r0 = int(cobj.get("start_row_offset_idx", 0))
                    r1 = int(cobj.get("end_row_offset_idx", r0 + 1))
                    c0 = int(cobj.get("start_col_offset_idx", 0))
                    c1 = int(cobj.get("end_col_offset_idx", c0 + 1))
                    txt = " ".join(str(cobj.get("text", "")).split())
                    if 0 <= r0 < n_rows and 0 <= c0 < n_cols:
                        rows[r0][c0] = txt
                        rspan = max(1, r1 - r0)
                        cspan = max(1, c1 - c0)
                        if rspan > 1 or cspan > 1:
                            span_map[(r0, c0)] = (rspan, cspan)
                        if cobj.get("column_header"):
                            for rr in range(r0, min(n_rows, r1)):
                                hdr_row_flags[rr] = True
                hdr_rows_seen = 0
                for fl in hdr_row_flags:
                    if fl:
                        hdr_rows_seen += 1
                    else:
                        break
                hdr_count = max(1, hdr_rows_seen)

        if not rows:
            return

        hdr_rows, col_headers, norm_rows = infer_multicolumn_headers(
            rows, header_row_count=min(hdr_count, len(rows)), span_map=span_map
        )
        n_rows = len(norm_rows)
        n_cols = max((len(r) for r in norm_rows), default=0)
        for r_idx in range(n_rows):
            for c_idx in range(n_cols):
                rspan, cspan = span_map.get((r_idx, c_idx), (1, 1))
                cells.append(
                    TableCellNode(
                        row=r_idx,
                        col=c_idx,
                        text=norm_rows[r_idx][c_idx],
                        bbox=None,
                        is_header=(r_idx < hdr_rows),
                        colspan=cspan,
                        rowspan=rspan,
                        confidence=1.0,
                    )
                )

        nid = f"docling_tbl_{idx}"
        ref_to_node_id[ref_key] = nid
        conf = max(0.05, table_quality_score(norm_rows))
        tnode = TableNode(
            node_id=nid,
            page=pno,
            rows=norm_rows,
            bbox=bbox,
            cells=cells,
            source_backend="docling",
            confidence=conf,
            header_rows=hdr_rows,
            col_headers=col_headers,
        )
        for cap_ref in item.get("captions") or []:
            cref = cap_ref.get("$ref") if isinstance(cap_ref, dict) else None
            if cref and cref in ref_to_node_id:
                cap_nid = ref_to_node_id[cref]
                cap_node = next((n for n in nodes if n.node_id == cap_nid), None)
                if cap_node is not None:
                    cap_node.kind = "caption"
                    tnode.caption = cap_node.text
                    tnode.caption_node_id = cap_nid
                    edges.append(
                        GraphEdge(
                            source_id=cap_nid,
                            target_id=nid,
                            relation="caption_of",
                            confidence=1.0,
                        )
                    )

        tables.append(tnode)
        nodes.append(
            GraphNode(
                node_id=nid,
                kind="table",
                page=pno,
                text=tnode.to_markdown(),
                bbox=bbox,
                confidence=conf,
                source_backend="docling",
                table=tnode,
            )
        )

    def _emit_picture(idx: int, item: dict[str, Any]) -> None:
        ref_key = f"#/pictures/{idx}"
        if ref_key in ref_to_node_id:
            return
        pno, bbox = _prov_page_bbox(item)
        nid = f"docling_pic_{idx}"
        ref_to_node_id[ref_key] = nid
        nodes.append(
            GraphNode(
                node_id=nid,
                kind="image",
                page=pno,
                text=f"[Image p{pno}-{idx + 1}]",
                bbox=bbox,
                source_backend="docling",
            )
        )

    def _walk_ref(ref_str: str) -> None:
        parts = ref_str.lstrip("#/").split("/")
        if len(parts) != 2:
            return
        coll, idx_str = parts
        try:
            idx = int(idx_str)
        except ValueError:
            return
        if coll == "texts" and 0 <= idx < len(texts):
            _emit_text(idx, texts[idx])
        elif coll == "tables" and 0 <= idx < len(tables_raw):
            _emit_table(idx, tables_raw[idx])
        elif coll == "pictures" and 0 <= idx < len(pictures):
            _emit_picture(idx, pictures[idx])
        elif coll == "groups" and 0 <= idx < len(groups):
            for ch in groups[idx].get("children") or []:
                if isinstance(ch, dict) and "$ref" in ch:
                    _walk_ref(str(ch["$ref"]))

    body = payload.get("body") or {}
    for ch in body.get("children") or []:
        if isinstance(ch, dict) and "$ref" in ch:
            _walk_ref(str(ch["$ref"]))

    # Emit any remaining items not listed in body.children
    for idx, item in enumerate(texts):
        _emit_text(idx, item)
    for idx, item in enumerate(tables_raw):
        _emit_table(idx, item)
    for idx, item in enumerate(pictures):
        _emit_picture(idx, item)

    return _finalize_adapter_graph(source_path, "docling", nodes, tables, edges, page_dims)


def from_mineru_json(
    payload: list[dict[str, Any]] | dict[str, Any],
    source_path: str = "",
) -> DocumentGraph:
    """Convert a MinerU ``content_list.json`` payload into a ``DocumentGraph``."""
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = (
            payload.get("content_list")
            or payload.get("items")
            or payload.get("pdf_info")
            or []
        )
    else:
        items = []

    nodes: list[GraphNode] = []
    tables: list[TableNode] = []
    edges: list[GraphEdge] = []
    page_dims: dict[int, tuple[float, float]] = {}

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        if "page_idx" in item:
            pno = int(item["page_idx"]) + 1
        elif "page" in item:
            pno = max(1, int(item["page"]))
        else:
            pno = 1

        raw_bbox = item.get("bbox")
        bbox: BBox | None = (
            (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
            if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4
            else None
        )
        itype = str(item.get("type", "text")).lower()

        if itype in {"text", "title"}:
            txt = str(item.get("text") or "").strip()
            if not txt:
                continue
            txt_lvl = item.get("text_level")
            if txt_lvl is not None or itype == "title":
                lvl = int(txt_lvl or (1 if idx == 0 else 2))
                nodes.append(
                    GraphNode(
                        node_id=f"mineru_h_{idx}",
                        kind="heading",
                        page=pno,
                        text=txt.lstrip("#").strip(),
                        bbox=bbox,
                        level=max(1, min(6, lvl)),
                        source_backend="mineru",
                    )
                )
            else:
                kind = "caption" if _CAPTION_PREFIX_RE.match(txt) else "paragraph"
                nodes.append(
                    GraphNode(
                        node_id=f"mineru_p_{idx}",
                        kind=kind,
                        page=pno,
                        text=txt,
                        bbox=bbox,
                        source_backend="mineru",
                    )
                )

        elif itype in {"equation", "interline_equation"}:
            latex = str(item.get("latex") or item.get("text") or "").strip()
            if not latex:
                continue
            nodes.append(
                GraphNode(
                    node_id=f"mineru_eq_{idx}",
                    kind="equation",
                    page=pno,
                    text=latex,
                    bbox=bbox,
                    source_backend="mineru",
                    metadata={"latex": latex},
                )
            )

        elif itype == "table":
            cap_raw = item.get("table_caption") or item.get("caption")
            cap_text = (
                " ".join(str(c).strip() for c in cap_raw if str(c).strip())
                if isinstance(cap_raw, list)
                else str(cap_raw or "").strip()
            )
            cap_nid: str | None = None
            if cap_text:
                cap_nid = f"mineru_tcap_{idx}"
                nodes.append(
                    GraphNode(
                        node_id=cap_nid,
                        kind="caption",
                        page=pno,
                        text=cap_text,
                        bbox=None,
                        source_backend="mineru",
                    )
                )

            html_body = str(item.get("table_body") or item.get("html") or "")
            rows, hdr_rows, col_headers, cells = _parse_html_table(html_body)
            if rows:
                tbl_nid = f"mineru_tbl_{idx}"
                conf = max(0.05, table_quality_score(rows))
                tnode = TableNode(
                    node_id=tbl_nid,
                    page=pno,
                    rows=rows,
                    bbox=bbox,
                    cells=cells,
                    caption=cap_text or None,
                    caption_node_id=cap_nid,
                    source_backend="mineru",
                    confidence=conf,
                    header_rows=hdr_rows,
                    col_headers=col_headers,
                )
                tables.append(tnode)
                nodes.append(
                    GraphNode(
                        node_id=tbl_nid,
                        kind="table",
                        page=pno,
                        text=tnode.to_markdown(),
                        bbox=bbox,
                        confidence=conf,
                        source_backend="mineru",
                        table=tnode,
                    )
                )
                if cap_nid is not None:
                    edges.append(
                        GraphEdge(
                            source_id=cap_nid,
                            target_id=tbl_nid,
                            relation="caption_of",
                            confidence=conf,
                        )
                    )

        elif itype == "image":
            cap_raw = item.get("img_caption") or item.get("image_caption") or item.get("caption")
            cap_text = (
                " ".join(str(c).strip() for c in cap_raw if str(c).strip())
                if isinstance(cap_raw, list)
                else str(cap_raw or "").strip()
            )
            img_nid = f"mineru_img_{idx}"
            nodes.append(
                GraphNode(
                    node_id=img_nid,
                    kind="image",
                    page=pno,
                    text=cap_text or f"[Image p{pno}-{idx + 1}]",
                    bbox=bbox,
                    source_backend="mineru",
                    metadata={"img_path": item.get("img_path")} if item.get("img_path") else {},
                )
            )
            if cap_text:
                cap_nid = f"mineru_icap_{idx}"
                nodes.append(
                    GraphNode(
                        node_id=cap_nid,
                        kind="caption",
                        page=pno,
                        text=cap_text,
                        source_backend="mineru",
                    )
                )
                edges.append(
                    GraphEdge(
                        source_id=cap_nid,
                        target_id=img_nid,
                        relation="caption_of",
                        confidence=1.0,
                    )
                )

    return _finalize_adapter_graph(source_path, "mineru", nodes, tables, edges, page_dims)


def from_marker_json(payload: dict[str, Any], source_path: str = "") -> DocumentGraph:
    """Convert a Marker JSON tree payload into a ``DocumentGraph``."""
    nodes: list[GraphNode] = []
    tables: list[TableNode] = []
    edges: list[GraphEdge] = []
    page_dims: dict[int, tuple[float, float]] = {}
    counter = {"n": 0}

    def _resolve_page(node: dict[str, Any], cur_page: int) -> int:
        nid = str(node.get("id", ""))
        m = _MARKER_PAGE_ID_RE.search(nid)
        if m:
            return int(m.group(1)) + 1
        if "page" in node and node["page"] is not None:
            p = int(node["page"])
            return p + 1 if p == 0 else p
        return cur_page

    def _walk(node: dict[str, Any], cur_page: int, group_items: list[GraphNode] | None = None) -> None:
        btype = str(node.get("block_type") or node.get("type") or "").lower()
        pno = _resolve_page(node, cur_page)
        raw_bbox = node.get("bbox")
        bbox: BBox | None = (
            (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
            if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4
            else None
        )
        if btype == "page" and bbox is not None:
            page_dims[pno] = (max(1.0, bbox[2] - bbox[0]), max(1.0, bbox[3] - bbox[1]))

        children = node.get("children") or []
        if btype in {"document", "page", "listgroup", "group"} or (not btype and children):
            for ch in children:
                if isinstance(ch, dict):
                    _walk(ch, pno, group_items)
            return

        if btype in {"tablegroup", "figuregroup"}:
            grp: list[GraphNode] = []
            for ch in children:
                if isinstance(ch, dict):
                    _walk(ch, pno, grp)
            caps = [g for g in grp if g.kind == "caption"]
            targets = [g for g in grp if g.kind in {"table", "image"}]
            if caps and targets:
                for cap in caps:
                    tgt = targets[0]
                    if tgt.kind == "table" and tgt.table is not None:
                        tgt.table.caption = cap.text
                        tgt.table.caption_node_id = cap.node_id
                    edges.append(
                        GraphEdge(
                            source_id=cap.node_id,
                            target_id=tgt.node_id,
                            relation="caption_of",
                            confidence=1.0,
                        )
                    )
            return

        idx = counter["n"]
        counter["n"] += 1
        html_str = str(node.get("html") or "")
        plain = str(node.get("text") or "").strip() or _strip_html(html_str)

        if btype == "table":
            rows, hdr_rows, col_headers, cells = _parse_html_table(html_str)
            if rows:
                nid = f"marker_tbl_{idx}"
                conf = max(0.05, table_quality_score(rows))
                tnode = TableNode(
                    node_id=nid,
                    page=pno,
                    rows=rows,
                    bbox=bbox,
                    cells=cells,
                    source_backend="marker",
                    confidence=conf,
                    header_rows=hdr_rows,
                    col_headers=col_headers,
                )
                tables.append(tnode)
                gnode = GraphNode(
                    node_id=nid,
                    kind="table",
                    page=pno,
                    text=tnode.to_markdown(),
                    bbox=bbox,
                    confidence=conf,
                    source_backend="marker",
                    table=tnode,
                )
                nodes.append(gnode)
                if group_items is not None:
                    group_items.append(gnode)
            return

        if btype in {"sectionheader", "title", "heading"}:
            if not plain:
                return
            m_tag = _HTML_HEADING_TAG_RE.search(html_str)
            lvl = int(m_tag.group(1)) if m_tag else (1 if btype == "title" else 2)
            gnode = GraphNode(
                node_id=f"marker_h_{idx}",
                kind="heading",
                page=pno,
                text=plain.lstrip("#").strip(),
                bbox=bbox,
                level=max(1, min(6, lvl)),
                source_backend="marker",
            )
            nodes.append(gnode)
        elif btype in {"equation", "formula"}:
            if not plain:
                return
            gnode = GraphNode(
                node_id=f"marker_eq_{idx}",
                kind="equation",
                page=pno,
                text=plain,
                bbox=bbox,
                source_backend="marker",
                metadata={"latex": plain},
            )
            nodes.append(gnode)
        elif btype == "caption":
            if not plain:
                return
            gnode = GraphNode(
                node_id=f"marker_cap_{idx}",
                kind="caption",
                page=pno,
                text=plain,
                bbox=bbox,
                source_backend="marker",
            )
            nodes.append(gnode)
            if group_items is not None:
                group_items.append(gnode)
        elif btype in {"figure", "picture", "image"}:
            gnode = GraphNode(
                node_id=f"marker_img_{idx}",
                kind="image",
                page=pno,
                text=plain or f"[Image p{pno}-{idx}]",
                bbox=bbox,
                source_backend="marker",
            )
            nodes.append(gnode)
            if group_items is not None:
                group_items.append(gnode)
        elif btype == "pageheader":
            if plain:
                nodes.append(
                    GraphNode(
                        node_id=f"marker_hdr_{idx}",
                        kind="header",
                        page=pno,
                        text=plain,
                        bbox=bbox,
                        source_backend="marker",
                    )
                )
        elif btype == "pagefooter":
            if plain:
                nodes.append(
                    GraphNode(
                        node_id=f"marker_ftr_{idx}",
                        kind="footer",
                        page=pno,
                        text=plain,
                        bbox=bbox,
                        source_backend="marker",
                    )
                )
        else:
            if plain:
                kind = "caption" if _CAPTION_PREFIX_RE.match(plain) else "paragraph"
                nodes.append(
                    GraphNode(
                        node_id=f"marker_p_{idx}",
                        kind=kind,
                        page=pno,
                        text=plain,
                        bbox=bbox,
                        source_backend="marker",
                    )
                )

        for ch in children:
            if isinstance(ch, dict):
                _walk(ch, pno, group_items)

    _walk(payload, 1)
    return _finalize_adapter_graph(source_path, "marker", nodes, tables, edges, page_dims)


def from_markdown(
    markdown: str,
    source_path: str = "",
    backend: str = "markdown",
) -> DocumentGraph:
    """Parse structured Markdown (ATX headings, GFM tables, ``$$...$$`` equations, captions) into a ``DocumentGraph``."""
    if not markdown or not markdown.strip():
        return DocumentGraph(source_path=source_path, backend=backend)

    lines = markdown.splitlines()
    nodes: list[GraphNode] = []
    tables: list[TableNode] = []
    edges: list[GraphEdge] = []

    i = 0
    node_idx = 0
    para_buf: list[str] = []

    def _flush_para() -> None:
        nonlocal node_idx
        if not para_buf:
            return
        text = "\n".join(para_buf).strip()
        para_buf.clear()
        if not text:
            return
        kind = "caption" if _CAPTION_PREFIX_RE.match(text) else "paragraph"
        nodes.append(
            GraphNode(
                node_id=f"md_n_{node_idx}",
                kind=kind,
                page=1,
                text=text,
                source_backend=backend,
            )
        )
        node_idx += 1

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Fenced code block -> keep verbatim as paragraph block without structural parsing.
        fence_m = _FENCE_OPEN_RE.match(line)
        if fence_m:
            _flush_para()
            marker = fence_m.group(1)
            fchar, flen = marker[0], len(marker)
            fence_lines = [line]
            i += 1
            while i < len(lines):
                fence_lines.append(lines[i])
                if lines[i].strip().startswith(fchar * flen) and lines[i].strip() == fchar * len(lines[i].strip()):
                    i += 1
                    break
                i += 1
            nodes.append(
                GraphNode(
                    node_id=f"md_n_{node_idx}",
                    kind="paragraph",
                    page=1,
                    text="\n".join(fence_lines),
                    source_backend=backend,
                )
            )
            node_idx += 1
            continue

        if not stripped:
            _flush_para()
            i += 1
            continue

        # Block equation $$...$$ (single line or multi-line)
        if stripped.startswith("$$"):
            _flush_para()
            if stripped.endswith("$$") and len(stripped) > 4:
                eq_txt = stripped
                i += 1
            else:
                eq_lines = [line]
                i += 1
                while i < len(lines):
                    eq_lines.append(lines[i])
                    if lines[i].strip().endswith("$$"):
                        i += 1
                        break
                    i += 1
                eq_txt = "\n".join(eq_lines).strip()
            nodes.append(
                GraphNode(
                    node_id=f"md_eq_{node_idx}",
                    kind="equation",
                    page=1,
                    text=eq_txt,
                    source_backend=backend,
                    metadata={"latex": eq_txt},
                )
            )
            node_idx += 1
            continue

        # ATX Heading
        hm = _ATX_HEADING_RE.match(stripped)
        if hm:
            _flush_para()
            nodes.append(
                GraphNode(
                    node_id=f"md_h_{node_idx}",
                    kind="heading",
                    page=1,
                    text=hm.group(2).strip(),
                    level=len(hm.group(1)),
                    source_backend=backend,
                )
            )
            node_idx += 1
            i += 1
            continue

        # Standalone image
        im = _MD_IMAGE_RE.match(stripped)
        if im:
            _flush_para()
            nodes.append(
                GraphNode(
                    node_id=f"md_img_{node_idx}",
                    kind="image",
                    page=1,
                    text=im.group(1).strip() or stripped,
                    source_backend=backend,
                    metadata={"src": im.group(2).strip()},
                )
            )
            node_idx += 1
            i += 1
            continue

        # GFM / multi-header-row pipe table
        if "|" in stripped:
            sep_idx: int | None = None
            k = i + 1
            while k < min(len(lines), i + 5):
                if _TABLE_SEP_LINE_RE.match(lines[k]):
                    sep_idx = k
                    break
                if "|" not in lines[k]:
                    break
                k += 1
            if sep_idx is not None:
                _flush_para()
                header_rows_raw = [_split_md_row(lines[r]) for r in range(i, sep_idx)]
                body_rows_raw: list[list[str]] = []
                j = sep_idx + 1
                while j < len(lines):
                    r_str = lines[j].strip()
                    if not r_str or "|" not in r_str:
                        break
                    if _TABLE_SEP_LINE_RE.match(r_str):
                        j += 1
                        continue
                    body_rows_raw.append(_split_md_row(r_str))
                    j += 1
                raw_rows = header_rows_raw + body_rows_raw
                hdr_rows, col_headers, norm_rows = infer_multicolumn_headers(
                    raw_rows, header_row_count=len(header_rows_raw)
                )
                tbl_nid = f"md_tbl_{len(tables)}"
                conf = max(0.05, table_quality_score(norm_rows))
                tnode = TableNode(
                    node_id=tbl_nid,
                    page=1,
                    rows=norm_rows,
                    source_backend=backend,
                    confidence=conf,
                    header_rows=hdr_rows,
                    col_headers=col_headers,
                )
                # Link immediately preceding Table caption if present
                if nodes and nodes[-1].kind == "caption" and _TABLE_CAP_RE.match(nodes[-1].text):
                    tnode.caption = nodes[-1].text
                    tnode.caption_node_id = nodes[-1].node_id
                    edges.append(
                        GraphEdge(
                            source_id=nodes[-1].node_id,
                            target_id=tbl_nid,
                            relation="caption_of",
                            confidence=conf,
                        )
                    )
                tables.append(tnode)
                nodes.append(
                    GraphNode(
                        node_id=tbl_nid,
                        kind="table",
                        page=1,
                        text=tnode.to_markdown(),
                        confidence=conf,
                        source_backend=backend,
                        table=tnode,
                    )
                )
                node_idx += 1
                i = j
                continue

        para_buf.append(line)
        i += 1

    _flush_para()
    return _finalize_adapter_graph(source_path, backend, nodes, tables, edges, {1: (612.0, 792.0)})


def from_extraction_result(
    result: ExtractionResult,
    source_path: str = "",
) -> DocumentGraph:
    """Convert a legacy backend ``ExtractionResult`` into a typed ``DocumentGraph``."""
    if result.graph is not None:
        return result.graph

    src = source_path or str(result.metadata.get("source_path", ""))
    page_heights: dict[int, float] = dict(result.metadata.get("page_heights", {}))
    page_widths: dict[int, float] = dict(result.metadata.get("page_widths", {}))

    raw_blocks = list(result.blocks)
    if not raw_blocks and result.pages:
        for pe in result.pages:
            raw_blocks.extend(pe.blocks)

    raw_tables = list(result.table_blocks)
    if not raw_tables and result.pages:
        for pe in result.pages:
            raw_tables.extend(pe.tables)

    if not raw_blocks:
        md_graph = from_markdown(result.markdown, source_path=src, backend=result.backend)
        if raw_tables and not md_graph.tables:
            for idx, tb in enumerate(raw_tables):
                hdr_rows = int(getattr(tb, "header_rows", 1) or 1)
                col_hdrs = list(getattr(tb, "col_headers", []) or (tb.rows[0] if tb.rows else []))
                tn = TableNode(
                    node_id=f"er_tbl_{tb.page}_{idx}",
                    page=tb.page,
                    rows=tb.rows,
                    bbox=tb.bbox,
                    source_backend=tb.source_backend or result.backend,
                    confidence=max(0.05, float(tb.score or table_quality_score(tb.rows))),
                    header_rows=hdr_rows,
                    col_headers=col_hdrs,
                )
                md_graph.tables.append(tn)
        md_graph.warnings = list(result.warnings)
        md_graph.metadata.update(result.metadata)
        return md_graph

    tables: list[TableNode] = []
    tables_by_page: dict[int, list[TableNode]] = defaultdict(list)
    for idx, tb in enumerate(raw_tables):
        hdr_rows = int(getattr(tb, "header_rows", 1) or 1)
        col_hdrs = list(getattr(tb, "col_headers", []) or (tb.rows[0] if tb.rows else []))
        conf = max(0.05, float(tb.score or table_quality_score(tb.rows)))
        tnode = TableNode(
            node_id=f"er_tbl_{tb.page}_{idx}",
            page=tb.page,
            rows=tb.rows,
            bbox=tb.bbox,
            source_backend=tb.source_backend or result.backend,
            confidence=conf,
            header_rows=hdr_rows,
            col_headers=col_hdrs,
        )
        tables.append(tnode)
        tables_by_page[tb.page].append(tnode)

    nodes: list[GraphNode] = []
    used_table_ids: set[str] = set()
    for idx, blk in enumerate(raw_blocks):
        if blk.kind == "table":
            matched_tbl: TableNode | None = None
            parsed_blk_rows = parse_markdown_tables(blk.text)
            for cand in tables_by_page.get(blk.page, []):
                if cand.node_id in used_table_ids:
                    continue
                if blk.bbox is not None and (cand.bbox == blk.bbox or bbox_iou(blk.bbox, cand.bbox) >= 0.45):
                    matched_tbl = cand
                    break
                if parsed_blk_rows and table_cell_jaccard(parsed_blk_rows[0], cand.rows) >= 0.55:
                    matched_tbl = cand
                    break
            if matched_tbl is None:
                for cand in tables_by_page.get(blk.page, []):
                    if cand.node_id not in used_table_ids:
                        matched_tbl = cand
                        break
            if matched_tbl is not None:
                used_table_ids.add(matched_tbl.node_id)
                nodes.append(
                    GraphNode(
                        node_id=matched_tbl.node_id,
                        kind="table",
                        page=blk.page,
                        text=matched_tbl.to_markdown(),
                        bbox=matched_tbl.bbox or blk.bbox,
                        column=blk.column,
                        confidence=matched_tbl.confidence,
                        source_backend=matched_tbl.source_backend,
                        table=matched_tbl,
                        metadata=dict(blk.metadata),
                    )
                )
            continue

        txt = blk.text.lstrip("#").strip() if blk.kind == "heading" else blk.text
        nodes.append(
            GraphNode(
                node_id=str(blk.metadata.get("node_id") or f"er_b_{blk.page}_{idx}"),
                kind=blk.kind,
                page=blk.page,
                text=txt,
                bbox=blk.bbox,
                level=blk.level,
                column=blk.column,
                confidence=float(blk.metadata.get("confidence", 1.0)),
                source_backend=str(blk.metadata.get("source_backend") or result.backend),
                metadata=dict(blk.metadata),
            )
        )

    for tn in tables:
        if tn.node_id not in used_table_ids:
            nodes.append(
                GraphNode(
                    node_id=tn.node_id,
                    kind="table",
                    page=tn.page,
                    text=tn.to_markdown(),
                    bbox=tn.bbox,
                    confidence=tn.confidence,
                    source_backend=tn.source_backend,
                    table=tn,
                )
            )

    page_dims: dict[int, tuple[float, float]] = {}
    for ps in result.page_stats:
        page_dims[ps.page] = (page_widths.get(ps.page, 612.0), page_heights.get(ps.page, 792.0))
    for pno, h in page_heights.items():
        page_dims.setdefault(pno, (page_widths.get(pno, 612.0), h))

    graph = _finalize_adapter_graph(
        src,
        result.backend,
        nodes,
        tables,
        [],
        page_dims,
        metadata=result.metadata,
    )
    graph.warnings = list(result.warnings)
    return graph
