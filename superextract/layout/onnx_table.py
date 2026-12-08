"""Conservation-gated micro-ONNX table structure escalation (RapidTable SLANet_plus).

100% lazy-loaded (zero numpy/PIL/pymupdf/onnxruntime at module import time) and
pure-CPU via ``onnxruntime`` with ``ORT_ENABLE_ALL`` and a process-cached session.
Only triggered on tables/pages flagged by ``conservation_audit``
(``SILENT_MEASUREMENT_DROP``, ``UNRESOLVED_TABLE_CAPTION``, ``GUTTER_PROSE_BLEED``)
or low structural confidence (< 0.72). Predicted cells are populated by snapping
native PyMuPDF words (``page.get_text("words")``) for zero OCR digit noise and
100% native PDF bounding boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
import re
from typing import Any, Protocol, Sequence, runtime_checkable
import urllib.request

from ..graph.model import (
    BBox,
    DocumentGraph,
    GraphNode,
    TableCellNode,
    TableNode,
    bbox_containment,
    bbox_iou,
    union_bboxes,
)

_SLANET_DEFAULT_URL = (
    "https://huggingface.co/xberg-io/paddleocr-onnx-models/resolve/main/v2/table/SLANet_plus.onnx"
)
_ALARM_CODES = frozenset(
    {
        "SILENT_MEASUREMENT_DROP",
        "UNRESOLVED_TABLE_CAPTION",
        "GUTTER_PROSE_BLEED",
        "COLLAPSED_COLUMNS",
        "TRUNCATED_HEADER_TABLE",
        "STACKED_TWIN_HEADER",
    }
)
_LOW_CONFIDENCE_THRESHOLD = 0.72
_SESSION_CACHE: dict[str, Any] = {}

# Exact 50-token RapidTable / PaddleOCR SLANet_plus structure vocabulary (merge_no_span_structure=True)
_DEFAULT_SLANET_VOCAB: tuple[str, ...] = (
    "sos",
    "<thead>",
    "</thead>",
    "<tbody>",
    "</tbody>",
    "<tr>",
    "</tr>",
    "<td",
    ">",
    "</td>",
    *[f' colspan="{k}"' for k in range(2, 21)],
    *[f' rowspan="{k}"' for k in range(2, 21)],
    "<td></td>",
    "eos",
)


@dataclass
class OnnxTablePrediction:
    """Decoded table structure prediction from SLANet_plus ONNX or a test provider."""

    html: str = ""
    html_tokens: list[str] | None = None
    cell_bboxes: list[Sequence[float]] | None = None
    confidence: float = 0.85


@runtime_checkable
class OnnxTableProvider(Protocol):
    """Pluggable provider protocol for deterministic testing or custom ONNX models."""

    def predict_table(
        self,
        image_rgb: Any,
        *,
        page: int,
        bbox: BBox,
        caption: str = "",
    ) -> OnnxTablePrediction | dict[str, Any] | None:
        ...


def default_slanet_model_path() -> Path:
    """Return the default local cache path for RapidTable ``SLANet_plus`` ONNX weights."""
    return Path.home() / ".cache" / "superextract" / "models" / "slanet_plus.onnx"


def download_slanet_plus_model(
    dest: str | Path | None = None,
    *,
    url: str | None = None,
    timeout: float = 60.0,
) -> Path:
    """Download RapidTable ``slanet_plus.onnx`` (~6.9 MB) to ``dest`` atomically."""
    target = Path(dest) if dest is not None else default_slanet_model_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 0:
        return target

    src_url = url or _SLANET_DEFAULT_URL
    tmp_path = target.with_suffix(".onnx.tmp")
    req = urllib.request.Request(
        src_url,
        headers={"User-Agent": "superextract-onnx-table/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    tmp_path.write_bytes(data)
    tmp_path.replace(target)
    return target


def _get_ort_session(model_path: Path) -> Any:
    """Return a process-cached ``onnxruntime.InferenceSession`` (CPU, ORT_ENABLE_ALL)."""
    key = str(model_path.resolve())
    cached = _SESSION_CACHE.get(key)
    if cached is not None:
        return cached

    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    session = ort.InferenceSession(
        key,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    _SESSION_CACHE[key] = session
    return session


def _tokens_to_html(tokens: Sequence[str]) -> str:
    """Join SLANet_plus structure tokens into valid HTML ``<table>...</table>``."""
    parts: list[str] = []
    for tok in tokens:
        t = str(tok)
        if t in {"<pad>", "<sos>", "<eos>", "sos", "eos"}:
            continue
        parts.append(t)
    joined = "".join(parts)
    if "<table" not in joined.lower():
        joined = f"<table>{joined}</table>"
    return joined


@dataclass
class _DecodedCell:
    row: int
    col: int
    colspan: int
    rowspan: int
    is_header: bool
    bbox: BBox | None


class _StructureHTMLParser(HTMLParser):
    """Parse ``<tr>``/``<td>``/``<th>`` with ``colspan``/``rowspan`` into grid cells."""

    def __init__(self) -> None:
        super().__init__()
        self.cells: list[_DecodedCell] = []
        self._in_thead = False
        self._in_row = False
        self._row_idx = -1
        self._col_idx = 0
        self._occupied: set[tuple[int, int]] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "thead":
            self._in_thead = True
        elif t == "tr":
            self._in_row = True
            self._row_idx += 1
            self._col_idx = 0
        elif t in {"td", "th"} and self._in_row:
            while (self._row_idx, self._col_idx) in self._occupied:
                self._col_idx += 1
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            try:
                colspan = max(1, int(attr_map.get("colspan") or 1))
            except ValueError:
                colspan = 1
            try:
                rowspan = max(1, int(attr_map.get("rowspan") or 1))
            except ValueError:
                rowspan = 1

            for dr in range(rowspan):
                for dc in range(colspan):
                    self._occupied.add((self._row_idx + dr, self._col_idx + dc))

            self.cells.append(
                _DecodedCell(
                    row=self._row_idx,
                    col=self._col_idx,
                    colspan=colspan,
                    rowspan=rowspan,
                    is_header=self._in_thead or (t == "th") or (self._row_idx == 0),
                    bbox=None,
                )
            )
            self._col_idx += colspan

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "thead":
            self._in_thead = False
        elif t == "tr":
            self._in_row = False


def _normalize_bbox_to_pdf(raw_box: Sequence[float] | None, crop_bbox: BBox) -> BBox | None:
    """Convert a 4-point or 8-point (normalized or PDF-space) box into PDF ``BBox``."""
    if raw_box is None or len(raw_box) < 4:
        return None
    vals = [float(v) for v in raw_box]
    if len(vals) >= 8:
        xs = vals[0:8:2]
        ys = vals[1:8:2]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    else:
        x0, y0, x1, y1 = vals[0], vals[1], vals[2], vals[3]
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0

    cx0, cy0, cx1, cy1 = crop_bbox
    cw = max(1e-3, cx1 - cx0)
    ch = max(1e-3, cy1 - cy0)
    # Normalized [0, 1] coordinates relative to crop
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.05:
        return (
            cx0 + max(0.0, min(1.0, x0)) * cw,
            cy0 + max(0.0, min(1.0, y0)) * ch,
            cx0 + max(0.0, min(1.0, x1)) * cw,
            cy0 + max(0.0, min(1.0, y1)) * ch,
        )
    return (x0, y0, x1, y1)


def decode_slanet_structure(
    html_or_tokens: str | Sequence[str],
    cell_bboxes: Sequence[Sequence[float]] | None,
    crop_bbox: BBox,
) -> list[_DecodedCell]:
    """Decode HTML ``<tr>``/``<td>``/``colspan``/``rowspan`` and map cell bboxes to PDF space."""
    if isinstance(html_or_tokens, str):
        html = html_or_tokens
        if "<table" not in html.lower():
            html = f"<table>{html}</table>"
    else:
        html = _tokens_to_html(html_or_tokens)

    parser = _StructureHTMLParser()
    parser.feed(html)
    boxes = list(cell_bboxes or [])
    for idx, cell in enumerate(parser.cells):
        if idx < len(boxes):
            cell.bbox = _normalize_bbox_to_pdf(boxes[idx], crop_bbox)
    return parser.cells


def snap_native_words_to_cells(
    words: Sequence[tuple[Any, ...]],
    decoded_cells: Sequence[_DecodedCell],
    crop_bbox: BBox,
    *,
    page: int,
) -> tuple[list[list[str]], list[TableCellNode], int, list[str]]:
    """Snap native PyMuPDF words into predicted cells (zero OCR digit noise).

    Returns ``(rows, table_cells, header_rows, col_headers)``.
    """
    if not decoded_cells:
        return [], [], 1, []

    n_rows = max(c.row + c.rowspan for c in decoded_cells)
    n_cols = max(c.col + c.colspan for c in decoded_cells)
    if n_rows <= 0 or n_cols <= 0:
        return [], [], 1, []

    cx0, cy0, cx1, cy1 = crop_bbox
    crop_words: list[tuple[float, float, float, float, str]] = []
    for w in words:
        if len(w) < 5:
            continue
        wx0, wy0, wx1, wy1, wtxt = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip()
        if not wtxt:
            continue
        wcx = 0.5 * (wx0 + wx1)
        wcy = 0.5 * (wy0 + wy1)
        if cx0 - 3.0 <= wcx <= cx1 + 3.0 and cy0 - 3.0 <= wcy <= cy1 + 3.0:
            crop_words.append((wx0, wy0, wx1, wy1, wtxt))

    cell_words: dict[int, list[tuple[float, float, float, float, str]]] = {
        i: [] for i in range(len(decoded_cells))
    }

    for wx0, wy0, wx1, wy1, wtxt in crop_words:
        wcx = 0.5 * (wx0 + wx1)
        wcy = 0.5 * (wy0 + wy1)
        w_area = max(1.0, (wx1 - wx0) * (wy1 - wy0))
        best_idx = -1
        best_score = -1.0

        for idx, cell in enumerate(decoded_cells):
            if cell.bbox is None:
                continue
            bx0, by0, bx1, by1 = cell.bbox
            if bx0 - 1.5 <= wcx <= bx1 + 1.5 and by0 - 1.5 <= wcy <= by1 + 1.5:
                ix0 = max(wx0, bx0)
                iy0 = max(wy0, by0)
                ix1 = min(wx1, bx1)
                iy1 = min(wy1, by1)
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                iow = inter / w_area
                score = 1000.0 + iow + 0.001 * inter
                if score > best_score:
                    best_score = score
                    best_idx = idx
            else:
                ix0 = max(wx0, bx0)
                iy0 = max(wy0, by0)
                ix1 = min(wx1, bx1)
                iy1 = min(wy1, by1)
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                if inter >= 0.50 * w_area:
                    score = 500.0 + (inter / w_area)
                    if score > best_score:
                        best_score = score
                        best_idx = idx

        if best_idx < 0:
            # Nearest cell within 6pt tolerance
            best_dist = 6.0
            for idx, cell in enumerate(decoded_cells):
                if cell.bbox is None:
                    continue
                bx0, by0, bx1, by1 = cell.bbox
                dx = max(bx0 - wcx, 0.0, wcx - bx1)
                dy = max(by0 - wcy, 0.0, wcy - by1)
                dist = (dx * dx + dy * dy) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

        if best_idx >= 0:
            cell_words[best_idx].append((wx0, wy0, wx1, wy1, wtxt))

    rows: list[list[str]] = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    cell_nodes: list[TableCellNode] = []

    import statistics
    from .tables import _cluster_words_into_rows

    for idx, cell in enumerate(decoded_cells):
        wlist = cell_words[idx]
        if wlist:
            med_wh = statistics.median(max(1.0, item[3] - item[1]) for item in wlist)
            clustered = _cluster_words_into_rows(wlist, max(3.5, 0.55 * med_wh))
            ordered_words = [
                w
                for rw in clustered
                for w in sorted(rw, key=lambda item: item[0])
            ]
        else:
            ordered_words = []
        text = " ".join(item[4] for item in ordered_words).strip()
        native_bbox = (
            union_bboxes([(item[0], item[1], item[2], item[3]) for item in wlist])
            if wlist
            else cell.bbox
        )
        rows[cell.row][cell.col] = text
        cell_nodes.append(
            TableCellNode(
                row=cell.row,
                col=cell.col,
                text=text,
                bbox=native_bbox,
                is_header=cell.is_header,
                colspan=cell.colspan,
                rowspan=cell.rowspan,
                confidence=0.90 if wlist else 0.75,
                page=page,
            )
        )

    header_row_indices = {c.row for c in decoded_cells if c.is_header}
    header_rows = 1
    if header_row_indices:
        r_cursor = 0
        while r_cursor in header_row_indices and r_cursor < n_rows:
            r_cursor += 1
        header_rows = max(1, r_cursor)
    header_rows = min(header_rows, n_rows)

    col_headers: list[str] = []
    for c_idx in range(n_cols):
        parts = [rows[r_idx][c_idx].strip() for r_idx in range(header_rows) if rows[r_idx][c_idx].strip()]
        col_headers.append(" ".join(parts))

    return rows, cell_nodes, header_rows, col_headers


def run_slanet_onnx_inference(
    image_rgb: Any,
    model_path: Path,
    *,
    vocab: Sequence[str] | None = None,
) -> OnnxTablePrediction:
    """Run ``SLANet_plus`` ONNX inference on an RGB numpy array using ``onnxruntime`` CPU."""
    import numpy as np
    from PIL import Image

    session = _get_ort_session(model_path)
    inp_meta = session.get_inputs()[0]
    inp_shape = list(inp_meta.shape or [])

    target_h = 488
    target_w = 488
    if len(inp_shape) == 4:
        if isinstance(inp_shape[2], int) and inp_shape[2] > 0:
            target_h = inp_shape[2]
        if isinstance(inp_shape[3], int) and inp_shape[3] > 0:
            target_w = inp_shape[3]

    pil_img = Image.fromarray(image_rgb).convert("RGB")
    orig_w, orig_h = pil_img.size
    ratio = min(target_w / max(1, orig_w), target_h / max(1, orig_h))
    rw = max(1, min(target_w, int(round(orig_w * ratio))))
    rh = max(1, min(target_h, int(round(orig_h * ratio))))
    resized = pil_img.resize((rw, rh), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (arr - mean) / std
    padded = np.zeros((target_h, target_w, 3), dtype=np.float32)
    padded[:rh, :rw, :] = norm
    nchw = np.transpose(padded, (2, 0, 1))[None, ...]

    outputs = session.run(None, {inp_meta.name: nchw})
    meta_map = {}
    try:
        meta_map = session.get_modelmeta().custom_metadata_map or {}
    except Exception:
        meta_map = {}
    if vocab is not None:
        tok_vocab = list(vocab)
    elif any(k in meta_map for k in ("character", "dict", "vocab")):
        raw_v = meta_map.get("character") or meta_map.get("dict") or meta_map.get("vocab") or ""
        tok_vocab = [ln.rstrip("\r\n") for ln in str(raw_v).splitlines() if ln.rstrip("\r\n")]
    else:
        tok_vocab = list(_DEFAULT_SLANET_VOCAB)

    raw_locs: list[Sequence[float]] = []
    raw_token_indices: list[tuple[int, str]] = []

    for out in outputs:
        out_arr = np.asarray(out)
        if out_arr.ndim == 3 and out_arr.shape[-1] in (4, 8):
            raw_locs = [row.tolist() for row in out_arr[0]]
        elif out_arr.ndim == 3 and out_arr.shape[-1] > 8:
            ids = np.argmax(out_arr[0], axis=-1).tolist()
            for step_idx, tid in enumerate(ids):
                tok = tok_vocab[tid] if 0 <= tid < len(tok_vocab) else ""
                if tok in {"<eos>", "eos"}:
                    break
                if tok and tok not in {"<pad>", "<sos>", "sos"}:
                    raw_token_indices.append((step_idx, tok))
        elif out_arr.ndim == 2 and np.issubdtype(out_arr.dtype, np.integer):
            for step_idx, tid in enumerate(out_arr[0].tolist()):
                tok = tok_vocab[tid] if 0 <= tid < len(tok_vocab) else ""
                if tok in {"<eos>", "eos"}:
                    break
                if tok and tok not in {"<pad>", "<sos>", "sos"}:
                    raw_token_indices.append((step_idx, tok))

    html_tokens = [tok for _, tok in raw_token_indices]
    # Keep only cell-opening bounding boxes and unpad from (target_w, target_h) back to (rw, rh)
    scale_x = target_w / max(1, rw)
    scale_y = target_h / max(1, rh)
    cell_bboxes: list[Sequence[float]] = []
    for step_idx, tok in raw_token_indices:
        if tok in {"<td>", "<td", "<td></td>"}:
            if step_idx < len(raw_locs):
                box = list(raw_locs[step_idx])
                unpadded: list[float] = []
                for k_i, coord in enumerate(box):
                    sc = scale_x if (k_i % 2 == 0) else scale_y
                    unpadded.append(max(0.0, min(1.0, float(coord) * sc)))
                cell_bboxes.append(unpadded)

    return OnnxTablePrediction(
        html=_tokens_to_html(html_tokens) if html_tokens else "",
        html_tokens=html_tokens,
        cell_bboxes=cell_bboxes,
        confidence=0.86,
    )


def _find_candidate_caption_crop(
    page: Any,
    graph: DocumentGraph,
    page_num: int,
) -> tuple[BBox, str]:
    """Choose a tight crop bbox on ``page_num`` for ``UNRESOLVED_TABLE_CAPTION``."""
    pw = float(page.rect.width)
    ph = float(page.rect.height)
    cap_nodes = [
        n
        for n in graph.nodes
        if n.page == page_num
        and n.kind == "caption"
        and re.match(r"^\s*(?:Table|Tab\.)\s*(?:[SA]?\d+|[IVXLC]+)\b", str(n.text or ""), re.IGNORECASE)
    ]
    if cap_nodes and cap_nodes[0].bbox is not None:
        cb = cap_nodes[0].bbox
        y0 = max(18.0, float(cb[3]) - 4.0)
        y1 = min(ph - 18.0, y0 + 360.0)
        if y1 - y0 < 60.0:
            y0 = max(18.0, float(cb[1]) - 360.0)
            y1 = min(ph - 18.0, float(cb[1]) + 4.0)
        return (24.0, y0, pw - 24.0, y1), str(cap_nodes[0].text or "")
    return (24.0, 36.0, pw - 24.0, ph - 36.0), ""


def _render_crop_rgb(page: Any, crop_bbox: BBox, dpi: int = 150) -> Any:
    """Render ``crop_bbox`` on ``page`` to an RGB numpy array using ``pymupdf``."""
    import numpy as np
    import pymupdf

    clip = pymupdf.Rect(
        max(0.0, float(crop_bbox[0]) - 4.0),
        max(0.0, float(crop_bbox[1]) - 4.0),
        min(float(page.rect.width), float(crop_bbox[2]) + 4.0),
        min(float(page.rect.height), float(crop_bbox[3]) + 4.0),
    )
    pix = page.get_pixmap(clip=clip, dpi=dpi, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8)
    return arr.reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()


def _decode_words_with_pua(
    words: Sequence[tuple[Any, ...]],
    graph: DocumentGraph,
) -> list[tuple[Any, ...]]:
    pua_entries = graph.metadata.get("pua_decoded") or []
    if not pua_entries:
        return list(words)
    from ..ingest.pua_decoder import decode_pua_and_math_text

    char_map = {("", str(ch)): str(repl) for _, ch, repl in pua_entries if ch and repl}
    if not char_map:
        return list(words)
    out: list[tuple[Any, ...]] = []
    for w in words:
        if len(w) >= 5:
            out.append((w[0], w[1], w[2], w[3], decode_pua_and_math_text(str(w[4]), "", char_map), *w[5:]))
        else:
            out.append(w)
    return out


def _native_word_conservation(
    rows: Sequence[Sequence[str]],
    words: Sequence[tuple[Any, ...]],
    bbox: BBox,
) -> float:
    """Fraction of native PDF words inside ``bbox`` that appear in ``rows``."""
    bx0, by0, bx1, by1 = bbox
    inside_tokens: list[str] = []
    for w in words:
        if len(w) < 5:
            continue
        wx0, wy0, wx1, wy1, wtxt = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip()
        if not wtxt:
            continue
        wcx = 0.5 * (wx0 + wx1)
        wcy = 0.5 * (wy0 + wy1)
        if bx0 - 2.0 <= wcx <= bx1 + 2.0 and by0 - 2.0 <= wcy <= by1 + 2.0:
            for tok in wtxt.lower().split():
                t = tok.strip(".,;:!?()[]{}")
                if t:
                    inside_tokens.append(t)
    if not inside_tokens:
        return 1.0
    row_text = " ".join(str(c or "").lower() for r in rows for c in r)
    hits = sum(1 for t in inside_tokens if t in row_text)
    return hits / len(inside_tokens)


def score_table_hypothesis(
    rows: list[list[str]],
    cells: Sequence[TableCellNode],
    words: Sequence[tuple[Any, ...]],
    table_bbox: BBox,
    *,
    header_rows: int = 1,
) -> float:
    """Objective PDF-grounded Table Jury score in ``[0.0, 1.0]``."""
    if not rows or len(rows) < 2:
        return 0.0
    max_cols = max((len(r) for r in rows), default=0)
    if max_cols < 2:
        return 0.0

    from .tables import table_quality_score

    word_cons = _native_word_conservation(rows, words, table_bbox)
    q = table_quality_score(rows)

    # Penalize fused multi-unit headers or >=3-number packed rightmost cells
    hdr_n = max(1, min(int(header_rows or 1), len(rows)))
    hdr_cells = [str(c or "") for r in rows[:hdr_n] for c in r]
    multi_unit_hdr = sum(
        1
        for h in hdr_cells
        if len(re.findall(r"[\(\[][A-Za-z0-9°Ωµ/%·.\-\s]{1,18}[\)\]]", h)) >= 2
    )
    body = rows[hdr_n:]
    packed_right = sum(
        1 for r in body if r and len(re.findall(r"[-+−]?\d+(?:\.\d+)?", str(r[-1] or ""))) >= 3
    )
    collapse_pen = min(0.20, 0.10 * multi_unit_hdr + (0.12 if body and packed_right / len(body) >= 0.35 else 0.0))
    grid_score = max(0.0, q - collapse_pen)

    # Row regularity: penalize spurious 1-cell orphan/over-split rows
    orphan_rows = sum(1 for r in body if sum(1 for c in r if str(c or "").strip()) <= 1)
    row_reg = 1.0 - (orphan_rows / max(1, len(body))) if body else 0.5

    # Header-body separation & valid span richness
    has_span = any(c.colspan > 1 or c.rowspan > 1 for c in cells)
    hdr_non_empty = sum(1 for c in rows[0] if str(c or "").strip()) / max(1, max_cols)
    empty_hdr_cols = sum(
        1
        for c_i in range(max_cols)
        if all(not (c_i < len(r) and str(r[c_i] or "").strip()) for r in rows[:hdr_n])
    )
    span_bonus = 0.06 if has_span else 0.0
    struct_score = max(0.0, min(1.0, 0.70 * hdr_non_empty + 0.30 + span_bonus - 0.08 * empty_hdr_cols))

    return round(0.35 * word_cons + 0.25 * grid_score + 0.20 * row_reg + 0.20 * struct_score, 4)


def _is_better_table(
    new_rows: list[list[str]],
    old_tbl: TableNode | None,
    alarm_codes: set[str],
    *,
    new_cells: Sequence[TableCellNode] = (),
    words: Sequence[tuple[Any, ...]] = (),
    crop_bbox: BBox | None = None,
    new_header_rows: int = 1,
) -> bool:
    """Table Jury: accept SLANet_plus structure only when valid and superior on objective score."""
    if len(new_rows) < 2:
        return False
    width = max((len(r) for r in new_rows), default=0)
    if width < 2:
        return False
    non_empty = sum(1 for r in new_rows for c in r if str(c or "").strip())
    if non_empty < 4:
        return False
    from .tables import is_plausible_table

    if not is_plausible_table(new_rows, source_backend="slanet_plus_onnx"):
        return False
    from .vector_grid_solver import audit_table_geometric_defects

    cand_tbl = TableNode(
        node_id="cand",
        page=old_tbl.page if old_tbl else 1,
        rows=new_rows,
        bbox=crop_bbox or (old_tbl.bbox if old_tbl else None),
        header_rows=new_header_rows,
    )
    audit = audit_table_geometric_defects(cand_tbl, words)
    if audit["reject"]:
        return False
    if old_tbl is None:
        return True

    old_cols = max((len(r) for r in (old_tbl.rows or [])), default=0)
    if "GUTTER_PROSE_BLEED" not in alarm_codes and width < old_cols:
        return False
    if len(new_rows) < max(2, int(0.7 * len(old_tbl.rows or []))):
        return False

    new_hdr_n = max(1, min(int(new_header_rows or 1), len(new_rows)))
    new_empty_hdr_cols = sum(
        1
        for c_i in range(width)
        if all(not (c_i < len(r) and str(r[c_i] or "").strip()) for r in new_rows[:new_hdr_n])
    )
    old_hdr_n = max(1, min(int(old_tbl.header_rows or 1), len(old_tbl.rows or [])))
    old_empty_hdr_cols = sum(
        1
        for c_i in range(old_cols)
        if all(not (c_i < len(r) and str(r[c_i] or "").strip()) for r in (old_tbl.rows or [])[:old_hdr_n])
    )
    if new_empty_hdr_cols > old_empty_hdr_cols:
        return False

    if words and crop_bbox is not None:
        union_box = union_bboxes([b for b in (old_tbl.bbox, crop_bbox) if b is not None]) or crop_bbox
        new_score = score_table_hypothesis(
            new_rows, new_cells, words, union_box, header_rows=new_header_rows
        )
        old_score = score_table_hypothesis(
            old_tbl.rows, old_tbl.cells, words, union_box, header_rows=old_tbl.header_rows
        )
        old_cons = _native_word_conservation(old_tbl.rows, words, union_box)
        hard_alarm = bool(
            alarm_codes
            & {"GUTTER_PROSE_BLEED", "COLLAPSED_COLUMNS", "TRUNCATED_HEADER_TABLE"}
        ) or old_cons < 0.80
        is_clean_native = (
            old_tbl.source_backend in {"pdfplumber-booktabs", "pdfplumber"}
            and len(old_tbl.rows or []) >= 4
            and old_cons >= 0.85
            and not hard_alarm
        )
        margin = -0.01 if hard_alarm else (0.05 if is_clean_native else 0.02)
        return new_score >= old_score + margin

    if alarm_codes & {"GUTTER_PROSE_BLEED", "SILENT_MEASUREMENT_DROP", "COLLAPSED_COLUMNS", "TRUNCATED_HEADER_TABLE"}:
        return True
    if float(old_tbl.confidence) < _LOW_CONFIDENCE_THRESHOLD:
        return True
    return False


def escalate_alarmed_tables_with_onnx(
    graph: DocumentGraph,
    pdf_path: str | Path,
    *,
    model_path: str | Path | None = None,
    provider: OnnxTableProvider | Any | None = None,
    dpi: int = 150,
    low_memory: bool = False,
    source_tag: str = "slanet_plus_onnx",
) -> dict[str, Any]:
    """Escalate conservation-alarmed or low-confidence tables via SLANet_plus ONNX.

    Runs ONLY on tables/pages flagged by ``conservation_audit``
    (``SILENT_MEASUREMENT_DROP``, ``UNRESOLVED_TABLE_CAPTION``, ``GUTTER_PROSE_BLEED``,
    ``COLLAPSED_COLUMNS``, ``TRUNCATED_HEADER_TABLE``, ``STACKED_TWIN_HEADER``)
    or tables with ``confidence < 0.72``. Gracefully no-ops when offline without
    cached ``.onnx`` weights. ``source_tag`` names the escalation backend in
    ``TableNode.source_backend`` (e.g. ``"tiny_vlm"`` for a VLM provider).
    """
    audit = graph.metadata.get("conservation_audit") or {}
    alarms = list(audit.get("alarms") or [])

    alarms_by_table: dict[str, set[str]] = {}
    unresolved_pages: set[int] = set()
    for al in alarms:
        code = str(al.get("code") or "")
        if code not in _ALARM_CODES:
            continue
        tid = al.get("table_id")
        if tid:
            alarms_by_table.setdefault(str(tid), set()).add(code)
        elif code == "UNRESOLVED_TABLE_CAPTION" and al.get("page"):
            unresolved_pages.add(int(al["page"]))

    vis_targets_raw = graph.metadata.get("visual_table_targets") or {}
    vis_targets_by_page: dict[int, list[BBox]] = {}
    for pk, box_list in vis_targets_raw.items():
        try:
            pn = int(pk)
        except (TypeError, ValueError):
            continue
        vis_targets_by_page[pn] = [tuple(float(v) for v in b[:4]) for b in (box_list or []) if len(b) >= 4]

    def _has_structural_uncertainty(tbl: TableNode) -> bool:
        if tbl.node_id in alarms_by_table or float(tbl.confidence) < _LOW_CONFIDENCE_THRESHOLD:
            return True
        if low_memory:
            # In ultra low-memory mode, escalate only tables with explicit alarms/low confidence
            # or shattered parentheses / empty header columns.
            shattered = any(
                (str(r[c] or "").count("(") > str(r[c] or "").count(")") and ")" in str(r[c + 1] or ""))
                for r in (tbl.rows or [])
                for c in range(len(r) - 1)
            )
            if shattered:
                return True
            hdr_n = max(1, min(int(tbl.header_rows or 1), len(tbl.rows or [])))
            n_cols_t = max((len(r) for r in (tbl.rows or [])), default=0)
            if n_cols_t >= 2 and any(
                all(not (c_i < len(r) and str(r[c_i] or "").strip()) for r in (tbl.rows or [])[:hdr_n])
                for c_i in range(n_cols_t)
            ):
                return True
            return False
        if int(tbl.header_rows or 1) >= 2:
            return True
        if tbl.rows and any(not str(c or "").strip() for c in tbl.rows[0]):
            return True
        for vb in vis_targets_by_page.get(tbl.page, []):
            if tbl.bbox is not None and (bbox_iou(tbl.bbox, vb) >= 0.15 or bbox_containment(tbl.bbox, vb) >= 0.45):
                return True
        return False

    target_tables: list[TableNode] = [
        tbl
        for tbl in graph.tables
        if tbl.bbox is not None and _has_structural_uncertainty(tbl)
    ][:20]

    # Visual table targets that don't overlap any existing table on that page
    unmatched_vis_targets: list[tuple[int, BBox]] = []
    for pn, vboxes in sorted(vis_targets_by_page.items()):
        pg_tbls = [t for t in graph.tables if t.page == pn and t.bbox is not None]
        for vb in vboxes:
            if not any(bbox_iou(t.bbox, vb) >= 0.15 or bbox_containment(t.bbox, vb) >= 0.45 for t in pg_tbls if t.bbox is not None):
                unmatched_vis_targets.append((pn, vb))

    if not target_tables and not unresolved_pages and not unmatched_vis_targets:
        summary = {
            "ran": False,
            "reason": "no_alarms",
            "attempted_tables": 0,
            "improved_tables": 0,
        }
        graph.metadata["onnx_table_escalation"] = summary
        return summary

    resolved_model = Path(model_path) if model_path is not None else default_slanet_model_path()
    if provider is None and not resolved_model.is_file():
        summary = {
            "ran": False,
            "reason": "model_not_cached",
            "model_path": str(resolved_model),
            "attempted_tables": 0,
            "improved_tables": 0,
        }
        graph.metadata["onnx_table_escalation"] = summary
        return summary

    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        summary = {
            "ran": False,
            "reason": "pdf_not_found",
            "attempted_tables": 0,
            "improved_tables": 0,
        }
        graph.metadata["onnx_table_escalation"] = summary
        return summary

    import pymupdf

    node_map = {n.node_id: n for n in graph.nodes}
    attempted = 0
    improved = 0
    improved_ids: list[str] = []

    def _predict(image_rgb: Any, *, page_num: int, bbox: BBox, caption: str) -> OnnxTablePrediction | None:
        if provider is not None:
            raw_pred = (
                provider.predict_table(image_rgb, page=page_num, bbox=bbox, caption=caption)
                if hasattr(provider, "predict_table")
                else provider(image_rgb, page=page_num, bbox=bbox, caption=caption)
            )
            if raw_pred is None:
                return None
            if isinstance(raw_pred, OnnxTablePrediction):
                return raw_pred
            if isinstance(raw_pred, dict):
                return OnnxTablePrediction(
                    html=str(raw_pred.get("html") or ""),
                    html_tokens=raw_pred.get("html_tokens"),
                    cell_bboxes=raw_pred.get("cell_bboxes"),
                    confidence=float(raw_pred.get("confidence", 0.85)),
                )
            return None
        return run_slanet_onnx_inference(image_rgb, resolved_model)

    with pymupdf.open(str(pdf_file)) as doc:
        n_pages = len(doc)

        # 1. Re-structure alarmed or low-confidence existing tables
        for tbl in target_tables:
            if tbl.page < 1 or tbl.page > n_pages or tbl.bbox is None:
                continue
            attempted += 1
            page = doc[tbl.page - 1]
            codes = alarms_by_table.get(tbl.node_id, set())
            crop_bbox = tbl.bbox
            for vb in vis_targets_by_page.get(tbl.page, []):
                if bbox_iou(tbl.bbox, vb) >= 0.15 or bbox_containment(tbl.bbox, vb) >= 0.45:
                    crop_bbox = union_bboxes([tbl.bbox, vb]) or vb
                    break
            if "TRUNCATED_HEADER_TABLE" in codes:
                ph = float(page.rect.height or 792.0)
                crop_bbox = (
                    float(tbl.bbox[0]),
                    float(tbl.bbox[1]),
                    float(tbl.bbox[2]),
                    min(ph - 18.0, float(tbl.bbox[1]) + 420.0),
                )
            img_rgb = _render_crop_rgb(page, crop_bbox, dpi=dpi)
            pred = _predict(img_rgb, page_num=tbl.page, bbox=crop_bbox, caption=tbl.caption or "")
            if pred is None:
                continue

            html_or_toks: str | Sequence[str] = pred.html if pred.html else (pred.html_tokens or [])
            decoded = decode_slanet_structure(html_or_toks, pred.cell_bboxes, crop_bbox)
            words = _decode_words_with_pua(page.get_text("words") or [], graph)
            new_rows, new_cells, hdr_rows, col_hdrs = snap_native_words_to_cells(
                words,
                decoded,
                crop_bbox,
                page=tbl.page,
            )
            if not _is_better_table(
                new_rows,
                tbl,
                codes,
                new_cells=new_cells,
                words=words,
                crop_bbox=crop_bbox,
                new_header_rows=hdr_rows,
            ):
                continue

            tbl.rows = new_rows
            tbl.cells = new_cells
            tbl.bbox = crop_bbox
            tbl.header_rows = hdr_rows
            tbl.col_headers = col_hdrs
            tbl.confidence = round(max(float(tbl.confidence), float(pred.confidence), 0.82), 4)
            if source_tag not in (tbl.source_backend or ""):
                tbl.source_backend = f"{tbl.source_backend}+{source_tag}" if tbl.source_backend else source_tag
            tbl.metadata["onnx_table_tier2"] = True
            from .tables import apply_row_role_structure

            apply_row_role_structure(tbl)

            gnode = node_map.get(tbl.node_id)
            if gnode is not None:
                gnode.table = tbl
                gnode.text = tbl.to_markdown()
                gnode.confidence = tbl.confidence
                gnode.source_backend = tbl.source_backend

            improved += 1
            improved_ids.append(tbl.node_id)

        # 2. Rescue UNRESOLVED_TABLE_CAPTION pages
        for p_num in sorted(unresolved_pages):
            if p_num < 1 or p_num > n_pages:
                continue
            attempted += 1
            page = doc[p_num - 1]
            crop_bbox, cap_txt = _find_candidate_caption_crop(page, graph, p_num)
            img_rgb = _render_crop_rgb(page, crop_bbox, dpi=dpi)
            pred = _predict(img_rgb, page_num=p_num, bbox=crop_bbox, caption=cap_txt)
            if pred is None:
                continue

            html_or_toks = pred.html if pred.html else (pred.html_tokens or [])
            decoded = decode_slanet_structure(html_or_toks, pred.cell_bboxes, crop_bbox)
            words = _decode_words_with_pua(page.get_text("words") or [], graph)
            new_rows, new_cells, hdr_rows, col_hdrs = snap_native_words_to_cells(
                words,
                decoded,
                crop_bbox,
                page=p_num,
            )
            if not _is_better_table(new_rows, None, {"UNRESOLVED_TABLE_CAPTION"}):
                continue

            cell_boxes = [c.bbox for c in new_cells if c.bbox is not None]
            tbl_bbox = union_bboxes(cell_boxes) if cell_boxes else crop_bbox
            new_id = f"p{p_num}_onnx_tbl_{len(graph.tables)}"
            new_tbl = TableNode(
                node_id=new_id,
                page=p_num,
                rows=new_rows,
                bbox=tbl_bbox,
                cells=new_cells,
                caption=cap_txt or None,
                source_backend=source_tag,
                confidence=round(max(float(pred.confidence), 0.82), 4),
                header_rows=hdr_rows,
                col_headers=col_hdrs,
                metadata={"onnx_table_tier2": True, "rescued_caption": True},
            )
            graph.tables.append(new_tbl)
            graph.nodes.append(
                GraphNode(
                    node_id=new_id,
                    kind="table",
                    page=p_num,
                    text=new_tbl.to_markdown(),
                    bbox=tbl_bbox,
                    reading_order=max((n.reading_order for n in graph.nodes if n.page == p_num), default=-1) + 1,
                    confidence=new_tbl.confidence,
                    source_backend=source_tag,
                    table=new_tbl,
                )
            )
            improved += 1
            improved_ids.append(new_id)

        # 3. Rescue unmatched visual_table_targets
        for p_num, vis_bbox in unmatched_vis_targets:
            if p_num < 1 or p_num > n_pages:
                continue
            attempted += 1
            page = doc[p_num - 1]
            img_rgb = _render_crop_rgb(page, vis_bbox, dpi=dpi)
            pred = _predict(img_rgb, page_num=p_num, bbox=vis_bbox, caption="")
            if pred is None:
                continue

            html_or_toks = pred.html if pred.html else (pred.html_tokens or [])
            decoded = decode_slanet_structure(html_or_toks, pred.cell_bboxes, vis_bbox)
            words = _decode_words_with_pua(page.get_text("words") or [], graph)
            new_rows, new_cells, hdr_rows, col_hdrs = snap_native_words_to_cells(
                words,
                decoded,
                vis_bbox,
                page=p_num,
            )
            if not _is_better_table(new_rows, None, {"VISUAL_TABLE_RESCUE"}):
                continue

            cell_boxes = [c.bbox for c in new_cells if c.bbox is not None]
            tbl_bbox = union_bboxes(cell_boxes) if cell_boxes else vis_bbox
            new_id = f"p{p_num}_vis_onnx_tbl_{len(graph.tables)}"
            new_tbl = TableNode(
                node_id=new_id,
                page=p_num,
                rows=new_rows,
                bbox=tbl_bbox,
                cells=new_cells,
                caption=None,
                source_backend=source_tag,
                confidence=round(max(float(pred.confidence), 0.82), 4),
                header_rows=hdr_rows,
                col_headers=col_hdrs,
                metadata={"onnx_table_tier2": True, "visual_table_rescue": True},
            )
            from .tables import apply_row_role_structure

            apply_row_role_structure(new_tbl)
            graph.tables.append(new_tbl)
            graph.nodes.append(
                GraphNode(
                    node_id=new_id,
                    kind="table",
                    page=p_num,
                    text=new_tbl.to_markdown(),
                    bbox=tbl_bbox,
                    reading_order=max((n.reading_order for n in graph.nodes if n.page == p_num), default=-1) + 1,
                    confidence=new_tbl.confidence,
                    source_backend=source_tag,
                    table=new_tbl,
                )
            )
            improved += 1
            improved_ids.append(new_id)

    if low_memory:
        import gc

        _SESSION_CACHE.clear()
        gc.collect()

    summary = {
        "ran": True,
        "model_path": str(resolved_model) if provider is None else "injected_provider",
        "attempted_tables": attempted,
        "improved_tables": improved,
        "improved_table_ids": improved_ids,
    }
    graph.metadata["onnx_table_escalation"] = summary
    return summary


__all__ = [
    "OnnxTablePrediction",
    "OnnxTableProvider",
    "decode_slanet_structure",
    "default_slanet_model_path",
    "download_slanet_plus_model",
    "escalate_alarmed_tables_with_onnx",
    "run_slanet_onnx_inference",
    "snap_native_words_to_cells",
]
